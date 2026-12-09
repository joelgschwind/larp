//! What loading an image takes ([`ImageInfo`]), and what only a report on one
//! asks for ([`exports`], [`codeview`]), read apart so that a fault there
//! keeps no image from loading.

use object::LittleEndian as LE;
use object::Object;
use object::pe::{self, ImageNtHeaders64};
use object::read::pe::{ImageNtHeaders, ImageOptionalHeader, Import, ImportThunkList, PeFile64};

use crate::layout::{self, dir};
use crate::{MACHINE_AMD64, PeError};

/// What the loader needs of a PE32+ x86-64 image.
///
/// The loader writes and calls at these addresses, so [`ImageInfo::parse`]
/// checks them against the image: the sections, the entry point, the TLS
/// directory and its callbacks, and every IAT slot lie inside it, and the
/// slots are aligned.
#[derive(Debug, Clone)]
pub struct ImageInfo {
    /// `IMAGE_FILE_HEADER::Characteristics`.
    pub characteristics: u16,
    pub subsystem: u16,
    /// `IMAGE_OPTIONAL_HEADER64::DllCharacteristics`.
    pub dll_characteristics: u16,
    pub image_base: u64,
    pub size_of_image: u32,
    /// 0 if the image has no entry point.
    pub entry_rva: u32,
    pub stack_reserve: u64,
    pub stack_commit: u64,
    pub sections: Vec<SectionInfo>,
    pub imports: Vec<ImportModule>,
    pub delay_imports: Vec<ImportModule>,
    pub tls: Option<TlsInfo>,
    pub has_relocations: bool,
    pub has_exception_table: bool,
    pub has_load_config: bool,
}

#[derive(Debug, Clone)]
pub struct SectionInfo {
    pub name: String,
    pub rva: u32,
    pub virtual_size: u32,
    pub file_offset: u32,
    pub file_size: u32,
    pub characteristics: u32,
}

/// One imported DLL and the functions taken from it.
#[derive(Debug, Clone)]
pub struct ImportModule {
    /// DLL name exactly as written in the image (case preserved).
    pub dll: String,
    pub entries: Vec<ImportEntry>,
}

#[derive(Debug, Clone)]
pub struct ImportEntry {
    pub symbol: ImportSymbol,
    /// RVA of the 8-byte IAT slot the loader must fill in.
    pub iat_slot_rva: u32,
}

/// What an import asks a DLL for. The hint beside a name (where the DLL's own
/// name table may have it) is no part of it: images that import the same
/// function carry different ones.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ImportSymbol {
    Name { name: String },
    Ordinal(u16),
}

impl std::fmt::Display for ImportSymbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ImportSymbol::Name { name, .. } => f.write_str(name),
            ImportSymbol::Ordinal(o) => write!(f, "#{o}"),
        }
    }
}

impl From<Import<'_>> for ImportSymbol {
    fn from(import: Import<'_>) -> Self {
        match import {
            Import::Ordinal(ordinal) => ImportSymbol::Ordinal(ordinal),
            Import::Name(_, name) => ImportSymbol::Name { name: utf8(name) },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportInfo {
    pub name: Option<String>,
    pub ordinal: u16,
    pub target: ExportTarget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportTarget {
    Rva(u32),
    /// Another DLL's export: `"dll.name"` or `"dll.#ordinal"`.
    Forward(String),
}

#[derive(Debug, Clone)]
pub struct TlsInfo {
    /// RVA of `IMAGE_TLS_DIRECTORY64`.
    pub directory_rva: u32,
    /// VA (at the preferred base) of the callback array, 0 if none.
    pub callbacks_va: u64,
    /// Callback RVAs, in call order.
    pub callback_rvas: Vec<u32>,
}

/// CodeView (RSDS) record: identifies the exact build that produced an image.
#[derive(Debug, Clone)]
pub struct CodeViewInfo {
    pub pdb_path: String,
    pub guid: [u8; 16],
    pub age: u32,
}

impl CodeViewInfo {
    /// The key symbol servers use: GUID (Windows byte order) + age.
    pub fn symbol_key(&self) -> String {
        // The first three fields are little-endian numbers, the last eight
        // bytes are in order: one number each way.
        let [a, b, c, d, e, f, g, h, rest @ ..] = self.guid;
        let fields = u64::from_be_bytes([d, c, b, a, f, e, h, g]);
        format!("{fields:016X}{:016X}{:X}", u64::from_be_bytes(rest), self.age)
    }
}

/// Size of a pointer in the image: an IAT slot, an entry of the TLS callbacks.
const SLOT: u32 = 8;

/// Parses the headers of a PE32+ x86-64 image.
fn open(data: &[u8]) -> Result<PeFile64<'_>, PeError> {
    let kind = object::FileKind::parse(data)?;
    if kind != object::FileKind::Pe64 {
        return Err(PeError::Unsupported(format!("expected PE32+, found {kind:?}")));
    }
    let file = PeFile64::parse(data)?;
    let machine = file.nt_headers().file_header().machine.get(LE).0;
    if machine != MACHINE_AMD64 {
        return Err(PeError::Unsupported(format!("machine 0x{machine:04x} is not AMD64")));
    }
    Ok(file)
}

impl ImageInfo {
    /// Parses a complete PE32+ x86-64 image from its file bytes.
    pub fn parse(data: &[u8]) -> Result<Self, PeError> {
        let file = open(data)?;
        let opt = file.nt_headers().optional_header();
        let characteristics = file.nt_headers().file_header().characteristics.get(LE).0;

        let size_of_image = opt.size_of_image();
        let entry_rva = opt.address_of_entry_point();
        if entry_rva >= size_of_image {
            return Err(malformed(format!(
                "entry point {entry_rva:#x} is outside the image (size {size_of_image:#x})"
            )));
        }
        let sections: Vec<SectionInfo> = file
            .section_table()
            .iter()
            .map(|s| SectionInfo {
                name: utf8(s.raw_name()),
                rva: s.virtual_address.get(LE),
                virtual_size: s.virtual_size.get(LE),
                file_offset: s.pointer_to_raw_data.get(LE),
                file_size: s.size_of_raw_data.get(LE),
                characteristics: s.characteristics.get(LE).0,
            })
            .collect();
        for section in &sections {
            section.check(size_of_image)?;
        }

        let tls = parse_tls(&file, data, &sections, opt.image_base(), size_of_image)?;

        let dir_present = |index: usize| {
            file.data_directory(index)
                .is_some_and(|d| d.virtual_address.get(LE) != 0 && d.size.get(LE) != 0)
        };
        Ok(ImageInfo {
            characteristics,
            subsystem: opt.subsystem().0,
            dll_characteristics: opt.dll_characteristics().0,
            image_base: opt.image_base(),
            size_of_image,
            entry_rva,
            stack_reserve: opt.size_of_stack_reserve(),
            stack_commit: opt.size_of_stack_commit(),
            sections,
            imports: parse_imports(&file, size_of_image)?,
            delay_imports: parse_delay_imports(&file, size_of_image)?,
            tls,
            has_relocations: dir_present(dir::BASERELOC)
                && characteristics & layout::file_flags::RELOCS_STRIPPED == 0,
            has_exception_table: dir_present(dir::EXCEPTION),
            has_load_config: dir_present(dir::LOAD_CONFIG),
        })
    }

    pub fn is_dll(&self) -> bool {
        self.characteristics & layout::file_flags::DLL != 0
    }

    /// Maps an RVA to an offset in the file, if it is backed by file data.
    pub fn rva_to_file_offset(&self, rva: u32) -> Option<u32> {
        self.sections.iter().find_map(|s| {
            let delta = rva.checked_sub(s.rva)?;
            // Raw data may be padded past the mapped size; that padding is
            // not part of the section in memory.
            let backed = s.mapped_size().min(s.file_size);
            // Header values are untrusted: an offset near 4 GiB overflows.
            (delta < backed).then(|| s.file_offset.checked_add(delta))?
        })
    }

    /// The functions imported, without the delay-loaded ones.
    pub fn import_count(&self) -> usize {
        self.imports.iter().map(|m| m.entries.len()).sum()
    }

    pub fn subsystem_name(&self) -> &'static str {
        use layout::subsystem::*;
        match self.subsystem {
            WINDOWS_GUI => "windows-gui",
            WINDOWS_CUI => "windows-cui",
            XBOX => "xbox",
            XBOX_CODE_CATALOG => "xbox-code-catalog",
            _ => "other",
        }
    }
}

impl SectionInfo {
    /// The bytes the section takes in memory, before rounding to pages.
    fn mapped_size(&self) -> u32 {
        if self.virtual_size == 0 { self.file_size } else { self.virtual_size }
    }

    /// Whether the section has the `len` bytes at `rva` in memory.
    fn holds(&self, rva: u32, len: u32) -> bool {
        rva.checked_sub(self.rva)
            .and_then(|offset| self.mapped_size().checked_sub(offset))
            .is_some_and(|left| left >= len)
    }

    /// Checks that the section lies inside an image of `size_of_image` bytes.
    fn check(&self, size_of_image: u32) -> Result<(), PeError> {
        let size = self.mapped_size();
        match self.rva.checked_add(size) {
            Some(end) if end <= size_of_image => Ok(()),
            _ => Err(malformed(format!(
                "section {} at {:#x} with size {size:#x} runs outside the image (size {size_of_image:#x})",
                self.name, self.rva
            ))),
        }
    }
}

fn malformed(what: impl Into<String>) -> PeError {
    PeError::Malformed(what.into())
}

pub(crate) fn utf8(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn parse_imports(file: &PeFile64<'_>, size_of_image: u32) -> Result<Vec<ImportModule>, PeError> {
    let Some(table) = file.import_table()? else {
        return Ok(Vec::new());
    };
    let mut modules = Vec::new();
    for desc in table.descriptors()? {
        let desc = desc?;
        let iat_rva = desc.first_thunk.get(LE);
        // Prefer the unbound name table; fall back to the IAT for old linkers.
        let int_rva = match desc.original_first_thunk.get(LE) {
            0 => iat_rva,
            rva => rva,
        };
        modules.push(ImportModule {
            dll: utf8(table.name(desc.name.get(LE))?),
            entries: entries(table.thunks(int_rva)?, iat_rva, size_of_image, |t| {
                table.import::<ImageNtHeaders64>(t)
            })?,
        });
    }
    Ok(modules)
}

fn parse_delay_imports(file: &PeFile64<'_>, size_of_image: u32) -> Result<Vec<ImportModule>, PeError> {
    let Some(table) = file.delay_load_import_table()? else {
        return Ok(Vec::new());
    };
    let mut modules = Vec::new();
    for desc in table.descriptors()? {
        let desc = desc?;
        let iat_rva = desc.import_address_table_rva.get(LE);
        modules.push(ImportModule {
            dll: utf8(table.name(desc.dll_name_rva.get(LE))?),
            entries: entries(table.thunks(desc.import_name_table_rva.get(LE))?, iat_rva, size_of_image, |t| {
                table.import::<ImageNtHeaders64>(t)
            })?,
        });
    }
    Ok(modules)
}

/// Pairs each name-table entry with its IAT slot. `object` does not look at
/// the IAT's address; the loader writes a pointer to every slot.
fn entries<'data>(
    mut thunks: ImportThunkList<'data>,
    iat_rva: u32,
    size_of_image: u32,
    import: impl Fn(pe::ImageThunkData64) -> object::read::Result<Import<'data>>,
) -> Result<Vec<ImportEntry>, PeError> {
    if !iat_rva.is_multiple_of(SLOT) {
        return Err(malformed(format!("IAT at {iat_rva:#x} is not aligned")));
    }
    let mut entries = Vec::new();
    let mut slots = (iat_rva..size_of_image).step_by(SLOT as usize);
    while let Some(thunk) = thunks.next::<ImageNtHeaders64>()? {
        let iat_slot_rva = slots
            .next()
            .filter(|rva| size_of_image - rva >= SLOT)
            .ok_or_else(|| malformed(format!("IAT at {iat_rva:#x} runs outside the image")))?;
        entries.push(ImportEntry { symbol: import(thunk)?.into(), iat_slot_rva });
    }
    Ok(entries)
}

/// The exports of the PE32+ x86-64 image `data`, by ordinal.
pub fn exports(data: &[u8]) -> Result<Vec<ExportInfo>, PeError> {
    use object::read::pe::ExportTarget as Target;

    let Some(table) = open(data)?.export_table()? else {
        return Ok(Vec::new());
    };
    let exports = table.exports()?.into_iter().filter_map(|e| {
        let target = match e.target {
            // An unused slot of the address table (a gap in the ordinals),
            // not an export at the image base.
            Target::Address(0) => return None,
            Target::Address(rva) => ExportTarget::Rva(rva),
            Target::ForwardByName(dll, name) => {
                ExportTarget::Forward(format!("{}.{}", utf8(dll), utf8(name)))
            }
            Target::ForwardByOrdinal(dll, ordinal) => {
                ExportTarget::Forward(format!("{}.#{}", utf8(dll), ordinal.0))
            }
        };
        Some(ExportInfo { name: e.name.map(utf8), ordinal: e.ordinal.0, target })
    });
    Ok(exports.collect())
}

/// The CodeView record of the PE32+ x86-64 image `data`, if it has one.
pub fn codeview(data: &[u8]) -> Result<Option<CodeViewInfo>, PeError> {
    Ok(open(data)?.pdb_info()?.map(|cv| CodeViewInfo {
        pdb_path: utf8(cv.path()),
        guid: cv.guid(),
        age: cv.age(),
    }))
}

fn parse_tls(
    file: &PeFile64<'_>,
    data: &[u8],
    sections: &[SectionInfo],
    image_base: u64,
    size_of_image: u32,
) -> Result<Option<TlsInfo>, PeError> {
    let Some(dd) = file.data_directory(pe::IMAGE_DIRECTORY_ENTRY_TLS) else {
        return Ok(None);
    };
    let directory_rva = dd.virtual_address.get(LE);
    if directory_rva == 0 {
        return Ok(None);
    }
    let bytes_at = |rva| file.section_table().pe_data_at(data, rva);
    let callbacks_va = bytes_at(directory_rva)
        .and_then(|tls| layout::read_u64(tls, layout::TLS64_ADDRESS_OF_CALLBACKS))
        .ok_or_else(|| malformed("TLS directory outside of sections"))?;

    // The RVA of an address in the image, as it is at the preferred base.
    let rva = |va: u64| {
        va.checked_sub(image_base)
            .and_then(|rva| u32::try_from(rva).ok())
            .filter(|&rva| rva < size_of_image)
            .ok_or_else(|| malformed(format!("TLS callback address {va:#x} is outside the image")))
    };
    let mut callback_rvas = Vec::new();
    if callbacks_va != 0 {
        let mut at = rva(callbacks_va)?;
        loop {
            if !sections.iter().any(|s| s.holds(at, SLOT)) {
                return Err(malformed("TLS callback array outside of sections, or without an end"));
            }
            // What a section has in memory past its file data is zeros, which
            // may be where the array's null is.
            let mut slot = [0; SLOT as usize];
            let bytes = bytes_at(at).unwrap_or_default();
            let len = bytes.len().min(slot.len());
            slot[..len].copy_from_slice(&bytes[..len]);
            match u64::from_le_bytes(slot) {
                0 => break,
                va => callback_rvas.push(rva(va)?),
            }
            at += SLOT;
        }
    }
    Ok(Some(TlsInfo {
        directory_rva,
        callbacks_va,
        callback_rvas,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE_BASE: u64 = 0x140_000_000;
    const SIZE_OF_IMAGE: u32 = 0x2000;
    /// File offsets of the headers.
    const FILE_HEADER: usize = 0x84;
    const OPT: usize = FILE_HEADER + layout::FILE_HEADER_SIZE;
    const ENTRY: usize = OPT + layout::OPT_ADDRESS_OF_ENTRY_POINT;
    const SECTION: usize = OPT + 240;
    /// The one section: where it is in memory and in the file.
    const RVA: u32 = 0x1000;
    const RAW: usize = 0x200;
    const RAW_SIZE: usize = 0x400;

    /// A PE32+ image of one section, written to by RVA.
    struct Image(Vec<u8>);

    impl Image {
        fn new() -> Self {
            let mut image = Image(vec![0; RAW + RAW_SIZE]);
            image.at(0, b"MZ");
            image.at(layout::DOS_E_LFANEW, &0x80u32.to_le_bytes());
            image.at(0x80, b"PE\0\0");
            image.at(FILE_HEADER, &MACHINE_AMD64.to_le_bytes());
            image.at(FILE_HEADER + 2, &1u16.to_le_bytes()); // NumberOfSections
            image.at(FILE_HEADER + layout::FILE_HEADER_SIZE_OF_OPTIONAL_HEADER, &240u16.to_le_bytes());
            image.at(OPT, &0x20Bu16.to_le_bytes()); // Magic (PE32+)
            image.at(ENTRY, &RVA.to_le_bytes());
            image.at(OPT + 24, &IMAGE_BASE.to_le_bytes());
            image.at(OPT + 32, &0x1000u32.to_le_bytes()); // SectionAlignment
            image.at(OPT + 36, &0x200u32.to_le_bytes()); // FileAlignment
            image.at(OPT + 56, &SIZE_OF_IMAGE.to_le_bytes());
            image.at(OPT + 60, &0x200u32.to_le_bytes()); // SizeOfHeaders
            image.at(OPT + layout::OPT_NUMBER_OF_RVA_AND_SIZES, &16u32.to_le_bytes());
            image.at(SECTION, b".all");
            image.section(0x1000, RVA);
            image.at(SECTION + 16, &(RAW_SIZE as u32).to_le_bytes());
            image.at(SECTION + 20, &(RAW as u32).to_le_bytes());
            image
        }

        fn at(&mut self, offset: usize, bytes: &[u8]) {
            self.0[offset..offset + bytes.len()].copy_from_slice(bytes);
        }

        fn section(&mut self, virtual_size: u32, rva: u32) {
            self.at(SECTION + 8, &virtual_size.to_le_bytes());
            self.at(SECTION + 12, &rva.to_le_bytes());
        }

        fn put(&mut self, rva: u32, bytes: &[u8]) {
            self.at(RAW + (rva - RVA) as usize, bytes);
        }

        fn put_u32s(&mut self, rva: u32, values: &[u32]) {
            for (i, value) in (0..).zip(values) {
                self.put(rva + 4 * i, &value.to_le_bytes());
            }
        }

        fn put_u64s(&mut self, rva: u32, values: &[u64]) {
            for (i, value) in (0..).zip(values) {
                self.put(rva + 8 * i, &value.to_le_bytes());
            }
        }

        fn directory(&mut self, index: usize, rva: u32, size: u32) {
            let at = layout::data_directory_offset(&self.0, index).expect("16 directories");
            self.at(at, &rva.to_le_bytes());
            self.at(at + 4, &size.to_le_bytes());
        }

        /// A TLS directory whose callback array at `array` holds `callbacks`.
        fn with_tls(array: u32, callbacks: &[u64]) -> Self {
            let mut image = Image::new();
            image.directory(pe::IMAGE_DIRECTORY_ENTRY_TLS, RVA, 0x28);
            image.put_u64s(RVA + layout::TLS64_ADDRESS_OF_CALLBACKS as u32, &[IMAGE_BASE + u64::from(array)]);
            image.put_u64s(array, callbacks);
            image
        }

        /// `a.dll!f` (with `hint`) and `a.dll!#7`, with the IAT at `iat`.
        fn with_imports(iat: u32, hint: u16) -> Self {
            let mut image = Image::new();
            image.directory(dir::IMPORT, RVA, 40);
            image.put_u32s(RVA, &[0x1080, 0, 0, 0x1100, iat]);
            image.put_u64s(0x1080, &[0x1120, pe::IMAGE_ORDINAL_FLAG64 | 7, 0]);
            image.put(0x1100, b"a.dll");
            image.put(0x1120, &hint.to_le_bytes());
            image.put(0x1122, b"f");
            image
        }

        fn parse(&self) -> Result<ImageInfo, PeError> {
            ImageInfo::parse(&self.0)
        }

        /// The parse fails, saying `what`.
        fn refused(&self, what: &str) {
            let error = self.parse().expect_err(what).to_string();
            assert!(error.starts_with("malformed image") && error.contains(what), "{error}");
        }
    }

    #[test]
    fn a_plain_image_parses() {
        let info = Image::new().parse().expect("a valid image");
        assert_eq!((info.image_base, info.size_of_image, info.entry_rva), (IMAGE_BASE, SIZE_OF_IMAGE, RVA));
        assert_eq!(info.sections[0].name, ".all");
        assert!(!info.is_dll() && info.tls.is_none() && info.imports.is_empty() && info.delay_imports.is_empty());
    }

    #[test]
    fn every_cut_of_an_image_is_an_error_or_an_image_but_no_panic() {
        for image in [Image::with_tls(0x1100, &[IMAGE_BASE + 0x1200]), Image::with_imports(0x1180, 0)] {
            for len in 0..image.0.len() {
                let cut = &image.0[..len];
                let _ = (ImageInfo::parse(cut), exports(cut), codeview(cut));
            }
        }
    }

    #[test]
    fn another_kind_of_image_is_unsupported() {
        let mut image = Image::new();
        image.at(FILE_HEADER, &0xAA64u16.to_le_bytes());
        assert!(matches!(image.parse(), Err(PeError::Unsupported(_))));
    }

    #[test]
    fn an_entry_point_outside_the_image_is_refused_and_none_is_not() {
        let mut image = Image::new();
        image.at(ENTRY, &SIZE_OF_IMAGE.to_le_bytes());
        image.refused("entry point");
        image.at(ENTRY, &0u32.to_le_bytes());
        assert_eq!(image.parse().expect("a DLL may have none").entry_rva, 0);
    }

    #[test]
    fn tls_callbacks_are_read_up_to_the_null() {
        let image = Image::with_tls(0x1100, &[IMAGE_BASE + 0x1200, IMAGE_BASE + 0x1300, 0, 1]);
        let tls = image.parse().expect("valid callbacks").tls.expect("a TLS directory");
        assert_eq!((tls.directory_rva, tls.callback_rvas), (RVA, vec![0x1200, 0x1300]));
    }

    #[test]
    fn a_tls_callback_outside_the_image_is_refused() {
        for va in [IMAGE_BASE + u64::from(SIZE_OF_IMAGE), IMAGE_BASE - 1, u64::MAX] {
            Image::with_tls(0x1100, &[va]).refused("TLS callback address");
        }
    }

    #[test]
    fn a_tls_callback_array_may_end_past_the_file_data_but_not_past_the_section() {
        // Its one callback is the last of the file's data for the section.
        let mut image = Image::with_tls(RVA + RAW_SIZE as u32 - 8, &[IMAGE_BASE + 0x1200]);
        let tls = image.parse().expect("the null is in the zeros behind it").tls;
        assert_eq!(tls.expect("a TLS directory").callback_rvas, [0x1200]);
        image.section(RAW_SIZE as u32, RVA);
        image.refused("without an end");
    }

    #[test]
    fn a_section_outside_the_image_is_refused() {
        let mut image = Image::new();
        // Past the image; by its raw size where it has no virtual one; past 4 GiB.
        for (virtual_size, rva) in [(0x1001, RVA), (0, 0x1FFF), (0x20, u32::MAX - 0xF)] {
            image.section(virtual_size, rva);
            image.refused("section .all");
        }
    }

    #[test]
    fn an_rva_maps_to_the_file_only_where_the_file_backs_it() {
        let info = Image::new().parse().expect("a valid image");
        assert_eq!(info.rva_to_file_offset(RVA), Some(RAW as u32));
        assert_eq!(info.rva_to_file_offset(RVA + RAW_SIZE as u32 - 1), Some((RAW + RAW_SIZE) as u32 - 1));
        for outside in [0, RVA - 1, RVA + RAW_SIZE as u32, u32::MAX] {
            assert_eq!(info.rva_to_file_offset(outside), None, "{outside:#x}");
        }
    }

    #[test]
    fn each_import_gets_its_slot() {
        let info = Image::with_imports(0x1180, 3).parse().expect("valid imports");
        assert_eq!(info.imports[0].dll, "a.dll");
        let entries: Vec<_> = info.imports[0].entries.iter().map(|e| (e.symbol.to_string(), e.iat_slot_rva)).collect();
        assert_eq!(entries, [("f".to_owned(), 0x1180), ("#7".to_owned(), 0x1188)]);
    }

    #[test]
    fn the_same_import_is_equal_whatever_its_hint() {
        let symbol = |hint| Image::with_imports(0x1180, hint).parse().expect("valid").imports[0].entries[0].symbol.clone();
        assert_eq!(symbol(1), symbol(2));
    }

    #[test]
    fn an_iat_that_leaves_the_image_or_is_not_aligned_is_refused() {
        assert!(Image::with_imports(SIZE_OF_IMAGE - 16, 0).parse().is_ok(), "two slots fit");
        for iat in [SIZE_OF_IMAGE - 8, SIZE_OF_IMAGE, 0xFFFF_FFF8] {
            Image::with_imports(iat, 0).refused("runs outside the image");
        }
        Image::with_imports(0x1184, 0).refused("is not aligned");
    }

    /// Ordinals 5 to 7: `f`, a gap, and one forwarded to `b.g`.
    #[test]
    fn exports_have_a_place_or_a_forward_and_gaps_are_none() {
        let mut image = Image::new();
        image.directory(pe::IMAGE_DIRECTORY_ENTRY_EXPORT, RVA, 0x100);
        // Base, the counts of addresses and names, then the three tables.
        image.put_u32s(RVA + 16, &[5, 3, 1, 0x1040, 0x1050, 0x1060]);
        image.put_u32s(0x1040, &[0x1234, 0, 0x1080]);
        image.put_u32s(0x1050, &[0x1070]);
        image.put(0x1070, b"f");
        image.put(0x1080, b"b.g");
        let export = |name: Option<&str>, ordinal, target| ExportInfo { name: name.map(str::to_owned), ordinal, target };
        assert_eq!(
            exports(&image.0).expect("valid exports"),
            [
                export(Some("f"), 5, ExportTarget::Rva(0x1234)),
                export(None, 7, ExportTarget::Forward("b.g".to_owned())),
            ]
        );
        // A broken table is this function's error, not the image's.
        image.put_u32s(RVA + 28, &[u32::MAX]);
        assert!(exports(&image.0).is_err());
        assert!(image.parse().is_ok());
    }

    #[test]
    fn the_symbol_key_has_the_guid_in_windows_order_and_the_age() {
        let cv = CodeViewInfo { pdb_path: String::new(), guid: std::array::from_fn(|i| i as u8 + 1), age: 0x1A };
        assert_eq!(cv.symbol_key(), "0403020106050807090A0B0C0D0E0F101A");
    }
}
