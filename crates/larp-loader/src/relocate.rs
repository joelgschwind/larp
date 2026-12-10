//! Static data of the title's moved out of its image, with room behind it.
//!
//! A table the title's code indexes has the size its build gave it, and its
//! neighbours in `.data` begin where it ends. To give it more elements it
//! is moved: a block of ours near the image takes its bytes, zeroes follow
//! them, and every instruction that addresses the table is aimed at the
//! block. The elements the title knows keep their places relative to each
//! other, so code that names one of them by its own address (an unrolled
//! loop over all of them) is as right as it was.
//!
//! What addresses a table is found in the code itself, not listed by the
//! caller: x86-64 code reaches static data through a RIP-relative operand,
//! so every 32-bit field of the code that, read as such a displacement,
//! lands in a moved range is a candidate, and the instruction around it
//! (decoded from the start of its function, which the image's function
//! table gives) says whether it is one. The caller says how many
//! references each range has in the build it was written for; with another
//! count nothing is moved. The same holds if anything else could reach a
//! range: an absolute pointer the image's relocations name, or an operand
//! that carries the range's offset from the image base as a displacement.
//!
//! What this cannot see is a range reached from an address outside it (a
//! member of a larger object, addressed from the object's start), and
//! pointers the title computes at run time and keeps: the caller answers
//! for those ([`Moved::extra`] takes the first kind, site by site).

use std::ops::Range;

use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind, Register};

use crate::code::{Writable, Writing, data_near};
use crate::windows::SCN_MEM_EXECUTE;

/// A range of the image's data to move.
#[derive(Debug, Clone, Copy)]
pub struct Moved {
    /// Where it is in the image, and its length there.
    pub rva: u32,
    pub len: u32,
    /// The bytes it gets in the block of ours, `len` or more: the rest is
    /// zeroes behind it.
    pub room: u32,
    /// How many instructions of the build address it.
    pub sites: u32,
    /// Instructions that reach it from an address outside it: the offset in
    /// the image of each one's RIP-relative operand's instruction. Each
    /// must use the address it forms for this range and nothing else.
    pub extra: &'static [u32],
    /// Displacements that reach it from a register holding an address
    /// outside it (`[object + index * n + disp]`, the object staying where
    /// it is): the offset in the image of each 32-bit field, and its value.
    pub fields: &'static [(u32, i32)],
}

#[derive(Debug, thiserror::Error)]
pub enum MoveError {
    #[error("the image's headers cannot be read")]
    Headers,
    #[error("range {0} (title+{1:#x}) has {2} references in this image, not {3}")]
    Sites(usize, u32, u32, u32),
    #[error("an absolute pointer at title+{0:#x} points into range {1}")]
    Pointer(u32, usize),
    #[error("the operand at title+{0:#x} may address range {1} from the image base")]
    ImageRelative(u32, usize),
    #[error("the instruction at title+{0:#x} named for range {1} has no RIP-relative operand")]
    Extra(u32, usize),
    #[error("no room near the image for {0:#x} bytes")]
    NoRoom(usize),
    #[error("the block of ours is out of reach of the reference at title+{0:#x}")]
    Reach(u32),
    #[error("the code at title+{0:#x} cannot be made writable")]
    Protect(u32),
}

/// What the image's headers say that the search needs. The tables are the
/// image's own, where they are mapped: the title's have hundreds of
/// thousands of entries.
pub(crate) struct Layout<'a> {
    /// Executable sections, as offsets in the image.
    pub(crate) code: Vec<Range<u32>>,
    functions: Functions<'a>,
    /// The base relocation table, which names the absolute pointers.
    relocations: &'a [u8],
}

impl Layout<'_> {
    /// The function that holds `at`, or the code between two functions of
    /// the table around it (leaf functions have no entry). `None` outside
    /// the executable sections.
    pub(crate) fn around(&self, at: u32) -> Option<Range<u32>> {
        let section = self.code.iter().find(|s| s.contains(&at))?;
        let i = self.functions.up_to(at);
        Some(match i.checked_sub(1).and_then(|i| self.functions.get(i)) {
            Some((begin, end)) if at < end => begin..end,
            before => {
                let begin = before.map_or(section.start, |(_, end)| end.max(section.start));
                begin..self.functions.get(i).map_or(section.end, |(begin, _)| begin.min(section.end))
            }
        })
    }
}

/// A `RUNTIME_FUNCTION`: begin, end and unwind data.
type Function = [u8; 12];

/// The image's function table, sorted as Windows requires it.
struct Functions<'a>(&'a [Function]);

impl Functions<'_> {
    /// The (begin, end) of entry `i`.
    fn get(&self, i: usize) -> Option<(u32, u32)> {
        let [b0, b1, b2, b3, e0, e1, e2, e3, ..] = *self.0.get(i)?;
        Some((u32::from_le_bytes([b0, b1, b2, b3]), u32::from_le_bytes([e0, e1, e2, e3])))
    }

    /// How many functions begin at `rva` or below it.
    fn up_to(&self, rva: u32) -> usize {
        self.0.partition_point(|&[a, b, c, d, ..]| u32::from_le_bytes([a, b, c, d]) <= rva)
    }
}

/// # Safety
/// `base` is a mapped PE32+ image that stays mapped for `'a`, with nothing
/// written to its function and relocation tables.
pub(crate) unsafe fn layout<'a>(base: usize) -> Option<Layout<'a>> {
    // SAFETY: the headers of a mapped image, each read inside its first
    // page or where the headers say a directory lies.
    unsafe {
        let u16_at = |at: usize| ((base + at) as *const u16).read_unaligned();
        let u32_at = |at: usize| ((base + at) as *const u32).read_unaligned();
        if u16_at(0) != 0x5A4D {
            return None;
        }
        let pe = u32_at(0x3C) as usize;
        if u32_at(pe) != 0x4550 || u16_at(pe + 24) != 0x20B {
            return None;
        }
        let sections = u16_at(pe + 6) as usize;
        let optional = pe + 24;
        let first = optional + u16_at(pe + 20) as usize;
        let directory = |i: usize| {
            let at = optional + 112 + 8 * i;
            (base + u32_at(at) as usize, u32_at(at + 4) as usize)
        };
        let code = (0..sections)
            .map(|s| first + 40 * s)
            .filter(|&at| u32_at(at + 36) & SCN_MEM_EXECUTE != 0)
            .map(|at| u32_at(at + 12)..u32_at(at + 12) + u32_at(at + 8))
            .collect();
        let (table, size) = directory(3);
        let mut functions = std::slice::from_raw_parts(table as *const Function, size / size_of::<Function>());
        // Room the linker left at the end.
        while let [rest @ .., [0, 0, 0, 0, ..]] = functions {
            functions = rest;
        }
        let (table, size) = directory(5);
        let relocations = std::slice::from_raw_parts(table as *const u8, size);
        Some(Layout { code, functions: Functions(functions), relocations })
    }
}

/// The range of `ranges` (sorted by offset) that holds `rva`.
fn holder(ranges: &[(u32, u32, usize)], rva: u32) -> Option<usize> {
    let i = ranges.partition_point(|&(begin, ..)| begin <= rva);
    let (begin, len, index) = *ranges.get(i.checked_sub(1)?)?;
    (rva - begin < len).then_some(index)
}

/// Calls `each` with the offset and value of every 32-bit field of `code`
/// (at offset `at` in the image, the fields at every byte) that lands in
/// `span` or up to four bytes before it, read as a displacement from the
/// field's end or as an offset from the image base.
fn fields_near(code: &[u8], at: u32, span: Range<u32>, mut each: impl FnMut(u32, u32)) {
    /// Fields looked at together. Next to none of a stretch's land near, so
    /// most stretches end with one answer for all, which the compiler gets
    /// with vector instructions from the four walks in steps of four.
    const STRETCH: usize = 128;
    let low = span.start.wrapping_sub(4);
    let len = span.end.wrapping_sub(low);
    let near = |field: u32, value: u32| {
        (field.wrapping_add(4).wrapping_add(value).wrapping_sub(low) < len) | (value.wrapping_sub(low) < len)
    };
    let value = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let count = code.len().saturating_sub(3);
    for start in (0..count).step_by(STRETCH) {
        let first = at.wrapping_add(start as u32);
        if let Some(stretch) = code.get(start..start + STRETCH + 3) {
            let any = (0..4).fold(false, |any, phase| {
                let fields = stretch[phase..phase + STRETCH].chunks_exact(4);
                (0u32..).zip(fields).fold(any, |any, (i, b)| any | near(first.wrapping_add(phase as u32 + 4 * i), value(b)))
            });
            if !any {
                continue;
            }
        }
        for i in start..count.min(start + STRETCH) {
            let (field, value) = (at.wrapping_add(i as u32), value(&code[i..i + 4]));
            if near(field, value) {
                each(field, value);
            }
        }
    }
}

/// A reference found in the code: the displacement field (its offset in
/// the image), and the range it lands in.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub field: u32,
    pub range: usize,
}

/// Decodes `[begin, end)` of the image and calls `each` with every
/// instruction. Padding between functions is skipped, and after bytes that
/// are no instruction the decoding goes on one byte further (code outside
/// the function table lies between its functions with nothing to say where
/// it starts).
///
/// # Safety
/// The range is mapped code of the image at `base`.
pub(crate) unsafe fn decode(base: usize, begin: u32, end: u32, mut each: impl FnMut(&Instruction, &Decoder<'_>)) {
    // SAFETY: by contract.
    let bytes = unsafe { std::slice::from_raw_parts((base + begin as usize) as *const u8, (end - begin) as usize) };
    let mut at = 0;
    let mut ins = Instruction::default();
    while at < bytes.len() {
        if bytes[at] == 0xCC {
            at += 1;
            continue;
        }
        let mut decoder = Decoder::with_ip(64, &bytes[at..], (base + begin as usize + at) as u64, DecoderOptions::NONE);
        let mut good = 0;
        while decoder.can_decode() {
            decoder.decode_out(&mut ins);
            if ins.is_invalid() {
                break;
            }
            each(&ins, &decoder);
            good = decoder.position();
        }
        at += good.max(1);
    }
}

/// Every reference of the image's code to the ranges of `moved`, checked
/// against the counts `moved` gives, with the lowest and highest offset the
/// ranges span and the image's executable sections.
///
/// # Safety
/// `base` is a PE32+ image laid out as mapped.
pub unsafe fn search(base: usize, moved: &[Moved]) -> Result<(Vec<Site>, u32, u32, Vec<Range<u32>>), MoveError> {
    // SAFETY: a mapped image, by contract.
    let layout = unsafe { layout(base) }.ok_or(MoveError::Headers)?;
    let mut ranges: Vec<(u32, u32, usize)> = moved.iter().enumerate().map(|(i, m)| (m.rva, m.len, i)).collect();
    ranges.sort_unstable();
    let (lowest, highest) = match (ranges.first(), ranges.last()) {
        (Some(first), Some(last)) => (first.0, last.0 + last.1),
        _ => return Ok((Vec::new(), 0, 0, layout.code)),
    };

    for (_, at) in crate::prepare::dir64(layout.relocations) {
        // SAFETY: a relocated pointer of the image.
        let to = unsafe { ((base + at as usize) as *const u64).read_unaligned() };
        if let Some(range) = to.checked_sub(base as u64).and_then(|rva| holder(&ranges, u32::try_from(rva).ok()?)) {
            return Err(MoveError::Pointer(at, range));
        }
    }

    // Candidates: fields that as a RIP-relative displacement (with the
    // 0, 1, 2 or 4 bytes of an immediate behind them) or as an offset from
    // the image base land in a range.
    let mut candidates: Vec<u32> = Vec::new();
    for section in &layout.code {
        // SAFETY: a section of the mapped image.
        let code = unsafe { std::slice::from_raw_parts((base + section.start as usize) as *const u8, section.len()) };
        fields_near(code, section.start, lowest..highest, |field, value| {
            let next = field.wrapping_add(4).wrapping_add(value);
            if [0u32, 1, 2, 4].iter().any(|&tail| holder(&ranges, next.wrapping_add(tail)).is_some())
                || holder(&ranges, value).is_some()
            {
                candidates.push(field);
            }
        });
    }

    // The instructions around them, function by function.
    let mut sites: Vec<Site> = Vec::new();
    let mut counts = vec![0u32; moved.len()];
    let mut done_until = 0u32;
    let mut c = 0;
    while c < candidates.len() {
        let at = candidates[c];
        if at < done_until {
            c += 1;
            continue;
        }
        let Some(Range { start: begin, end }) = layout.around(at) else {
            c += 1;
            continue;
        };
        let mut image_relative = None;
        // SAFETY: code of the mapped image.
        unsafe {
            decode(base, begin, end, |ins, decoder| {
                let rva = (ins.ip() - base as u64) as u32;
                if (0..ins.op_count()).all(|op| ins.op_kind(op) != OpKind::Memory) {
                    return;
                }
                let offsets = decoder.get_constant_offsets(ins);
                if ins.is_ip_rel_memory_operand() {
                    let to = ins.ip_rel_memory_address().wrapping_sub(base as u64);
                    if let Some(range) = u32::try_from(to).ok().and_then(|to| holder(&ranges, to)) {
                        if offsets.displacement_size() == 4 {
                            sites.push(Site { field: rva + offsets.displacement_offset() as u32, range });
                            counts[range] += 1;
                        }
                    }
                } else if ins.memory_base() != Register::None || ins.memory_index() != Register::None {
                    let displacement = ins.memory_displacement64();
                    if offsets.displacement_size() == 4 {
                        if let Some(range) = holder(&ranges, displacement as u32) {
                            image_relative.get_or_insert((rva, range));
                        }
                    }
                }
            });
        }
        if let Some((rva, range)) = image_relative {
            return Err(MoveError::ImageRelative(rva, range));
        }
        done_until = end;
        c += 1;
    }

    for (i, m) in moved.iter().enumerate() {
        if counts[i] != m.sites {
            return Err(MoveError::Sites(i, m.rva, counts[i], m.sites));
        }
    }

    // The instructions that reach a range from outside it, as the caller
    // names them.
    let mut outside: Vec<Site> = Vec::new();
    for (range, m) in moved.iter().enumerate() {
        for &at in m.extra {
            let mut field = None;
            // SAFETY: an instruction of the mapped image, by the table.
            unsafe {
                let bytes = std::slice::from_raw_parts((base + at as usize) as *const u8, 15);
                let mut decoder = Decoder::with_ip(64, bytes, (base + at as usize) as u64, DecoderOptions::NONE);
                let ins = decoder.decode();
                let offsets = decoder.get_constant_offsets(&ins);
                if !ins.is_invalid() && ins.is_ip_rel_memory_operand() && offsets.displacement_size() == 4 {
                    field = Some(at + offsets.displacement_offset() as u32);
                }
            }
            outside.push(Site { field: field.ok_or(MoveError::Extra(at, range))?, range });
        }
        for &(field, value) in m.fields {
            // SAFETY: four bytes of the mapped image, by the table.
            if unsafe { ((base + field as usize) as *const i32).read_unaligned() } != value {
                return Err(MoveError::Extra(field, range));
            }
            outside.push(Site { field, range });
        }
    }
    sites.append(&mut outside);
    Ok((sites, lowest, highest, layout.code))
}

/// Moves each range of `moved` to memory of ours near the image and aims
/// the code that addresses it there. Returns where each range now is. On an
/// error nothing was changed, but for `Protect`: a code section that cannot
/// be made writable after others were, which leaves those aimed.
///
/// # Safety
/// `base` is the title's image, mapped, of the build `moved` was written
/// for; no title code runs yet, and none has run that could have kept an
/// address inside a range.
pub unsafe fn move_data(base: usize, moved: &[Moved]) -> Result<Vec<usize>, MoveError> {
    // SAFETY: by contract.
    let (sites, lowest, highest, code) = unsafe { search(base, moved) }?;
    if moved.is_empty() {
        return Ok(Vec::new());
    }

    // The block: each range's bytes, zeroes behind them.
    // A range keeps its address modulo 64: the code stores to some of them
    // with instructions that fault on an address not aligned.
    let span = |m: &Moved| ((m.rva & 63) as usize + m.room.max(m.len) as usize).next_multiple_of(64);
    let total: usize = moved.iter().map(span).sum();
    let block = data_near(base + lowest as usize, (highest - lowest) as usize, total).map_err(|_| MoveError::NoRoom(total))?;
    let mut homes = Vec::with_capacity(moved.len());
    let mut next = block;
    for m in moved {
        homes.push(next + (m.rva & 63) as usize);
        next += span(m);
    }
    let aimed: Vec<(u32, i32)> = sites
        .iter()
        .map(|s| {
            let delta = homes[s.range] as i64 - (base + moved[s.range].rva as usize) as i64;
            // SAFETY: a displacement field of the image's code, found above.
            let old = unsafe { ((base + s.field as usize) as *const i32).read_unaligned() };
            i32::try_from(old as i64 + delta).map(|new| (s.field, new)).map_err(|_| MoveError::Reach(s.field))
        })
        .collect::<Result<_, _>>()?;

    // SAFETY: the image's code, made writable section by section for the
    // fields found in it and given its protection back; the ranges' bytes
    // copied before any instruction can address the block; no title code
    // runs, by contract.
    unsafe {
        for (m, &home) in moved.iter().zip(&homes) {
            std::ptr::copy_nonoverlapping((base + m.rva as usize) as *const u8, home as *mut u8, m.len as usize);
        }
        let writing = Writing::begin();
        for section in &code {
            let mut fields = aimed.iter().filter(|(field, _)| section.contains(field)).peekable();
            if fields.peek().is_none() {
                continue;
            }
            let _writable = Writable::new(&writing, base + section.start as usize, section.len()).map_err(|_| MoveError::Protect(section.start))?;
            for &(field, new) in fields {
                ((base + field as usize) as *mut i32).write_unaligned(new);
            }
        }
    }
    tracing::debug!(ranges = moved.len(), references = aimed.len(), block = format_args!("{block:#x}"), bytes = total, "title data: moved");
    Ok(homes)
}

/// The end of each function of `starts` (offsets in the image), from the
/// image's function table, or for a leaf function (which the table does
/// not have) from its first `ret`; `None` where neither gives one.
///
/// # Safety
/// `base` is a mapped PE32+ image.
pub unsafe fn function_ends(base: usize, starts: &[u32]) -> Vec<Option<u32>> {
    // SAFETY: by contract.
    let Some(layout) = (unsafe { layout(base) }) else { return vec![None; starts.len()] };
    starts
        .iter()
        .map(|&start| {
            let i = layout.functions.up_to(start);
            let before = i.checked_sub(1).and_then(|i| layout.functions.get(i));
            before.filter(|&(begin, _)| begin == start).map(|(_, end)| end).or_else(|| {
                // A leaf function has no entry: it ends with its first
                // `ret`, if no function of the table lies in between.
                before.is_none_or(|(_, end)| end <= start).then_some(())?;
                let section = layout.code.iter().find(|s| s.contains(&start))?;
                let limit = layout.functions.get(i).map_or(section.end, |(begin, _)| begin.min(section.end)).min(start.saturating_add(256));
                // SAFETY: mapped code of the image, up to its section's end.
                let bytes = unsafe { std::slice::from_raw_parts((base + start as usize) as *const u8, (limit - start) as usize) };
                let mut decoder = Decoder::with_ip(64, bytes, start as u64, DecoderOptions::NONE);
                while decoder.can_decode() {
                    let ins = decoder.decode();
                    if ins.is_invalid() {
                        return None;
                    }
                    if ins.mnemonic() == iced_x86::Mnemonic::Ret {
                        return Some(ins.next_ip() as u32);
                    }
                }
                None
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal PE32+ image whose base relocation directory sits at the
    /// very end of the buffer: one block header `{PageAddress: 0, Size:
    /// 4096}` followed by bytes that decode as `IMAGE_REL_BASED_DIR64`
    /// entries. The block's declared size runs far past the end of the
    /// directory (and of the buffer); only the block-size bound keeps the
    /// walk from reading those bytes as relocation entries.
    fn overrun_image() -> Vec<u8> {
        let reloc_rva = 0x1000u32;
        let dir_rva = reloc_rva + 8;
        let size = dir_rva + 8;
        let mut bytes = vec![0u8; size as usize];
        // DOS header: MZ, and the PE offset at 0x3C.
        bytes[0] = b'M';
        bytes[1] = b'Z';
        let pe = 0x80usize;
        bytes[0x3C..0x40].copy_from_slice(&(pe as u32).to_le_bytes());
        // PE signature and file header: PE32+ magic, one section, optional
        // header of 112 bytes (no data directories past the 16).
        bytes[pe..pe + 4].copy_from_slice(b"PE\0\0");
        bytes[pe + 4..pe + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // machine
        bytes[pe + 6..pe + 8].copy_from_slice(&1u16.to_le_bytes()); // sections
        bytes[pe + 20..pe + 22].copy_from_slice(&112u16.to_le_bytes()); // optional size
        let optional = pe + 24;
        bytes[optional..optional + 2].copy_from_slice(&0x20Bu16.to_le_bytes()); // magic
        // Data directory 5 (base relocations): RVA and size, at the end.
        let d = optional + 112 + 8 * 5;
        bytes[d..d + 4].copy_from_slice(&reloc_rva.to_le_bytes());
        bytes[d + 4..d + 8].copy_from_slice(&8u32.to_le_bytes());
        // The relocation block: page 0, size 4096 — past the directory.
        bytes[reloc_rva as usize..reloc_rva as usize + 4].copy_from_slice(&0u32.to_le_bytes());
        bytes[reloc_rva as usize + 4..reloc_rva as usize + 8].copy_from_slice(&4096u32.to_le_bytes());
        // Trailing bytes the walk must not read: entry>>12 == 10 (DIR64).
        for i in 0..(size as usize - reloc_rva as usize - 8) / 2 {
            let at = reloc_rva as usize + 8 + 2 * i;
            bytes[at..at + 2].copy_from_slice(&0xA000u16.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn layout_stops_at_the_relocation_directory_end() {
        let bytes = overrun_image();
        let base = bytes.as_ptr() as usize;
        // SAFETY: the buffer holds the minimal PE32+ image above; the walk
        // reads only inside it once the block-size bound holds.
        let layout = unsafe { layout(base) }.expect("headers");
        let pointers: Vec<_> = crate::prepare::dir64(layout.relocations).collect();
        assert!(
            pointers.is_empty(),
            "walked past the relocation directory: {pointers:?}"
        );
    }

    #[test]
    fn search_accepts_an_image_with_an_overlong_relocation_block() {
        // A larger image whose moved range at 0x2000 is mapped: the block
        // names page 0x2000, so the phantom entry the unbounded walk
        // collects at the directory's end points into the moved range.
        let mut bytes = vec![0u8; 0x3000];
        bytes[0] = b'M';
        bytes[1] = b'Z';
        let pe = 0x80usize;
        bytes[0x3C..0x40].copy_from_slice(&(pe as u32).to_le_bytes());
        bytes[pe..pe + 4].copy_from_slice(b"PE\0\0");
        bytes[pe + 6..pe + 8].copy_from_slice(&1u16.to_le_bytes()); // sections
        bytes[pe + 20..pe + 22].copy_from_slice(&112u16.to_le_bytes()); // optional size
        let optional = pe + 24;
        bytes[optional..optional + 2].copy_from_slice(&0x20Bu16.to_le_bytes()); // magic
        let d = optional + 112 + 8 * 5;
        bytes[d..d + 4].copy_from_slice(&0x1000u32.to_le_bytes()); // reloc RVA
        bytes[d + 4..d + 8].copy_from_slice(&8u32.to_le_bytes()); // directory size
        bytes[0x1000..0x1004].copy_from_slice(&0x2000u32.to_le_bytes()); // block page
        bytes[0x1004..0x1008].copy_from_slice(&4096u32.to_le_bytes()); // block size
        bytes[0x1008..0x100A].copy_from_slice(&0xA000u16.to_le_bytes()); // DIR64 entry
        let base = bytes.as_ptr() as usize;
        // The absolute pointer the image would hold at 0x2000: it names the
        // moved range itself, so a phantom relocation entry at 0x2000 makes
        // the search reject the move with a spurious `MoveError::Pointer`.
        bytes[0x2000..0x2008].copy_from_slice(&((base + 0x2000) as u64).to_le_bytes());
        let moved = [Moved {
            rva: 0x2000,
            len: 0x100,
            room: 0x100,
            sites: 0,
            extra: &[],
            fields: &[],
        }];
        // SAFETY: the buffer holds the minimal PE32+ image above, and the
        // walk reads only inside it once the block-size bound holds.
        let result = unsafe { search(base, &moved) };
        // Pre-fix the walk reads the entry past the directory and collects
        // the phantom pointer at 0x2000, whose value lands in the moved
        // range: a spurious `MoveError::Pointer` rejection.
        assert!(result.is_ok(), "spurious rejection: {result:?}");
    }
}
