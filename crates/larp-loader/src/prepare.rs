//! Turns a title's image into something the Windows loader maps but does
//! not run. Pure byte manipulation, so it is testable on any host.

use larp_pe::layout::{self, dir, dll_flags, file_flags};
use larp_pe::{ImageInfo, PeError};

#[derive(Debug, thiserror::Error)]
pub enum PrepareError {
    #[error(transparent)]
    Pe(#[from] PeError),
    #[error("cannot patch image: {0}")]
    Patch(&'static str),
}

/// A patched image plus everything we need from the original.
#[derive(Debug)]
pub struct PreparedImage {
    /// Parsed from the *original* bytes: imports, TLS callbacks and entry
    /// point as the title expects them.
    pub info: ImageInfo,
    /// The patched bytes to hand to the Windows loader.
    pub bytes: Vec<u8>,
    /// BLAKE3 of the original bytes: identifies the exact build.
    pub original_hash: blake3::Hash,
}

impl PreparedImage {
    /// File name for the patched copy, unique per original build.
    pub fn file_name(&self) -> String {
        format!("larp-image-{}.dll", &self.original_hash.to_hex()[..16])
    }
}

/// Patches an image (the whole file's bytes, in place: the title's are over
/// a hundred megabytes). The changes are:
///
/// * `IMAGE_FILE_DLL` set, entry point cleared: the OS maps it like a DLL
///   and calls nothing;
/// * import directory points to its empty terminator and the bound-import
///   directory is cleared: we bind the original slots using `info.imports`;
/// * TLS callback pointer cleared: the OS still allocates static TLS for
///   the image, but callbacks only run when we call them (after binding);
///   its base relocation is made a no-op so the 0 survives a rebase;
/// * `FORCE_INTEGRITY` cleared, checksum zeroed: the copy is unsigned.
pub fn prepare(mut bytes: Vec<u8>) -> Result<PreparedImage, PrepareError> {
    let info = ImageInfo::parse(&bytes)?;
    let original_hash = blake3::hash(&bytes);

    let fh = layout::file_header_offset(&bytes).ok_or(PrepareError::Patch("no file header"))?;
    let opt =
        layout::optional_header_offset(&bytes).ok_or(PrepareError::Patch("no optional header"))?;

    let characteristics = info.characteristics | file_flags::DLL;
    write_u16(
        &mut bytes,
        fh + layout::FILE_HEADER_CHARACTERISTICS,
        characteristics,
    )?;
    write_u32(&mut bytes, opt + layout::OPT_ADDRESS_OF_ENTRY_POINT, 0)?;
    write_u32(&mut bytes, opt + layout::OPT_CHECKSUM, 0)?;
    let dll_characteristics = info.dll_characteristics & !dll_flags::FORCE_INTEGRITY;
    write_u16(
        &mut bytes,
        opt + layout::OPT_DLL_CHARACTERISTICS,
        dll_characteristics,
    )?;

    // Windows 10 assigns static TLS to the prepared DLL when its empty
    // import table is present. The parser has already walked one descriptor
    // per module up to the null terminator, regardless of the recorded Size.
    if let Some(at) = layout::data_directory_offset(&bytes, dir::IMPORT) {
        let rva = layout::read_u32(&bytes, at).ok_or(PrepareError::Patch("no import RVA"))?;
        if rva != 0 {
            let terminator = u32::try_from(info.imports.len())
                .ok()
                .and_then(|count| count.checked_mul(IMPORT_DESCRIPTOR_SIZE))
                .and_then(|offset| rva.checked_add(offset))
                .ok_or(PrepareError::Patch("import terminator RVA overflow"))?;
            write_u32(&mut bytes, at, terminator)?;
            write_u32(&mut bytes, at + 4, IMPORT_DESCRIPTOR_SIZE)?;
        }
    }
    if let Some(at) = layout::data_directory_offset(&bytes, dir::BOUND_IMPORT) {
        write(&mut bytes, at, &[0; layout::DATA_DIRECTORY_SIZE])?;
    }

    if let Some(tls) = &info.tls
        && tls.callbacks_va != 0
    {
        let at = info
            .rva_to_file_offset(tls.directory_rva)
            .ok_or(PrepareError::Patch("TLS directory is not file-backed"))?;
        write_u64(
            &mut bytes,
            at as usize + layout::TLS64_ADDRESS_OF_CALLBACKS,
            0,
        )?;
        // The field's base relocation would turn the 0 into `delta` whenever
        // the loader maps the copy away from its preferred base (Wine always
        // does for DYNAMIC_BASE images), and the loader then reads callbacks
        // from there. Make that entry a no-op.
        let field = tls.directory_rva + layout::TLS64_ADDRESS_OF_CALLBACKS as u32;
        if let Some((at, table)) = relocation_table(&bytes, &info) {
            let entries: Vec<usize> = dir64(table)
                .filter(|&(_, target)| target == field)
                .map(|(entry, _)| at + entry)
                .collect();
            for entry in entries {
                write_u16(&mut bytes, entry, 0)?; // IMAGE_REL_BASED_ABSOLUTE
            }
        }
    }

    Ok(PreparedImage {
        info,
        bytes,
        original_hash,
    })
}

/// Size of an IMAGE_IMPORT_DESCRIPTOR in the PE file.
const IMPORT_DESCRIPTOR_SIZE: u32 = 20;

/// The file's base relocations: their offset and bytes. `None` if the image
/// has no readable relocation table.
fn relocation_table<'a>(bytes: &'a [u8], info: &ImageInfo) -> Option<(usize, &'a [u8])> {
    let d = layout::data_directory_offset(bytes, dir::BASERELOC)?;
    let (rva, size) = (layout::read_u32(bytes, d)?, layout::read_u32(bytes, d + 4)?);
    let start = info.rva_to_file_offset(rva)? as usize;
    let table = bytes.get(start..)?;
    Some((start, &table[..table.len().min(size as usize)]))
}

/// Every `IMAGE_REL_BASED_DIR64` entry of a base relocation table: its
/// offset in the table, and the RVA of the pointer it names. Ends at a
/// block that does not fit in the table.
pub(crate) fn dir64(table: &[u8]) -> impl Iterator<Item = (usize, u32)> + '_ {
    const DIR64: u16 = 10;
    const HEADER: usize = 8;
    let mut at = 0;
    std::iter::from_fn(move || {
        let page = layout::read_u32(table, at)?;
        let len = layout::read_u32(table, at + 4)? as usize;
        let entries = table.get(at + HEADER..at.checked_add(len)?)?;
        let first = at + HEADER;
        at += len;
        Some((page, first, entries))
    })
    .flat_map(|(page, first, entries)| {
        entries
            .chunks_exact(2)
            .zip((first..).step_by(2))
            .filter_map(move |(e, at)| {
                let e = u16::from_le_bytes([e[0], e[1]]);
                (e >> 12 == DIR64).then(|| (at, page.wrapping_add(u32::from(e & 0xFFF))))
            })
    })
}

fn write_u16(bytes: &mut [u8], at: usize, v: u16) -> Result<(), PrepareError> {
    write(bytes, at, &v.to_le_bytes())
}
fn write_u32(bytes: &mut [u8], at: usize, v: u32) -> Result<(), PrepareError> {
    write(bytes, at, &v.to_le_bytes())
}
fn write_u64(bytes: &mut [u8], at: usize, v: u64) -> Result<(), PrepareError> {
    write(bytes, at, &v.to_le_bytes())
}
fn write(bytes: &mut [u8], at: usize, v: &[u8]) -> Result<(), PrepareError> {
    bytes
        .get_mut(at..at + v.len())
        .ok_or(PrepareError::Patch("header field outside of file"))?
        .copy_from_slice(v);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1_4000_0000;
    const OPT: usize = 0x98;
    /// The TLS directory, its callback list and the relocation table, each
    /// at the same offset in the file and the image.
    const TLS: usize = 0x1000;
    const CALLBACKS: usize = 0x1100;
    const RELOCATIONS: usize = 0x1200;
    const CALLBACKS_FIELD: usize = TLS + layout::TLS64_ADDRESS_OF_CALLBACKS;

    /// An executable with one section, a TLS callback, and relocations for
    /// the TLS directory's pointers in the second of two blocks.
    fn image() -> Vec<u8> {
        let mut b = vec![0u8; 0x2000];
        let mut put = |at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
        put(0, b"MZ");
        put(0x3C, &0x80u32.to_le_bytes());
        put(0x80, b"PE\0\0");
        put(0x84, &0x8664u16.to_le_bytes()); // machine
        put(0x86, &1u16.to_le_bytes()); // sections
        put(0x94, &240u16.to_le_bytes()); // optional header's size
        put(0x96, &0x22u16.to_le_bytes()); // characteristics: an exe
        put(OPT, &0x20Bu16.to_le_bytes());
        put(
            OPT + layout::OPT_ADDRESS_OF_ENTRY_POINT,
            &0x1800u32.to_le_bytes(),
        );
        put(OPT + 24, &BASE.to_le_bytes());
        put(OPT + 32, &0x1000u32.to_le_bytes()); // section alignment
        put(OPT + 36, &0x200u32.to_le_bytes()); // file alignment
        put(OPT + 56, &0x2000u32.to_le_bytes()); // image size
        put(OPT + 60, &0x1000u32.to_le_bytes()); // headers' size
        put(OPT + layout::OPT_CHECKSUM, &0x1234u32.to_le_bytes());
        put(
            OPT + layout::OPT_DLL_CHARACTERISTICS,
            &0x81E0u16.to_le_bytes(),
        );
        put(OPT + 108, &16u32.to_le_bytes()); // directories
        let mut directory = |i: usize, rva: usize, size: u32| {
            put(OPT + 112 + 8 * i, &(rva as u32).to_le_bytes());
            put(OPT + 116 + 8 * i, &size.to_le_bytes());
        };
        directory(dir::BASERELOC, RELOCATIONS, 28);
        directory(9, TLS, 40);
        let section = OPT + 240;
        put(section, b".data");
        for (at, v) in [
            (8, 0x1000u32),
            (12, 0x1000),
            (16, 0x1000),
            (20, 0x1000),
            (36, 0xE000_0060),
        ] {
            put(section + at, &v.to_le_bytes());
        }
        for (i, rva) in [0x1300u64, 0x1310, 0x1320, CALLBACKS as u64]
            .iter()
            .enumerate()
        {
            put(TLS + 8 * i, &(BASE + rva).to_le_bytes());
        }
        put(CALLBACKS, &(BASE + 0x1800).to_le_bytes());
        // A block for another page that names the same offset, then ours.
        for (at, page) in [(0, 0x3000u32), (12, 0x1000)] {
            put(RELOCATIONS + at, &page.to_le_bytes());
            put(
                RELOCATIONS + at + 4,
                &(if page == 0x1000 { 16u32 } else { 12 }).to_le_bytes(),
            );
        }
        let entry = |at: usize| (0xA000 | (at & 0xFFF) as u16).to_le_bytes();
        put(RELOCATIONS + 8, &entry(CALLBACKS_FIELD));
        for (i, at) in [TLS, TLS + 8, CALLBACKS_FIELD, CALLBACKS]
            .iter()
            .enumerate()
        {
            put(RELOCATIONS + 20 + 2 * i, &entry(*at));
        }
        b
    }

    #[test]
    fn only_what_would_run_code_is_changed() {
        let original = image();
        let prepared = prepare(original.clone()).unwrap();
        assert_eq!(prepared.original_hash, blake3::hash(&original));
        // The title's view is the original's.
        assert_eq!(prepared.info.entry_rva, 0x1800);
        assert_eq!(prepared.info.tls.as_ref().unwrap().callback_rvas, [0x1800]);
        // Windows's is a DLL without entry point and callbacks, and the one
        // relocation that would bring the callbacks' pointer back is gone.
        let mut expected = original;
        expected[0x97] |= 0x20; // IMAGE_FILE_DLL
        expected[OPT + layout::OPT_ADDRESS_OF_ENTRY_POINT..][..4].fill(0);
        expected[OPT + layout::OPT_CHECKSUM..][..4].fill(0);
        expected[OPT + layout::OPT_DLL_CHARACTERISTICS] &= !0x80; // FORCE_INTEGRITY
        expected[CALLBACKS_FIELD..][..8].fill(0);
        expected[RELOCATIONS + 24..][..2].fill(0);
        let differ: Vec<usize> = (0..expected.len())
            .filter(|&i| expected[i] != prepared.bytes[i])
            .collect();
        assert!(differ.is_empty(), "{differ:x?}");
    }

    #[test]
    fn a_relocation_table_that_lies_ends_the_walk() {
        let walk = |table: &[u8]| dir64(table).collect::<Vec<_>>();
        let block = |page: u32, len: u32, entries: &[u16]| {
            let mut b = [page.to_le_bytes(), len.to_le_bytes()].concat();
            b.extend(entries.iter().flat_map(|e| e.to_le_bytes()));
            b
        };
        let good = block(0x1000, 12, &[0xA010, 0x3020]);
        assert_eq!(walk(&good), [(8, 0x1010)]);
        // Too short for its header (which would never end), longer than the
        // table, and a page whose entries wrap.
        for bad in [
            block(0, 0, &[0xA000]),
            block(0, 7, &[0xA000]),
            block(0, 4096, &[0xA000]),
            vec![1, 2, 3],
        ] {
            assert_eq!(walk(&[good.clone(), bad].concat()), [(8, 0x1010)]);
        }
        assert_eq!(walk(&block(u32::MAX, 10, &[0xA001])), [(8, 0)]);
    }
}
