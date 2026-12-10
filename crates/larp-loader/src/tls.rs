//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code reaches its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed by
//! `[r64]`, without reading `_tls_index`. Mapped as a DLL, the image gets
//! another index. Every such load is turned into a call to a thunk that
//! yields `&array[index]` instead, and the image's `_tls_index` (which CRT
//! code does read, and adds to the array pointer) is set to 0.

use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Result, bail};
use larp_pe::ImageInfo;
use memchr::memmem;

use crate::code::{POOL, Writable, Writing, rel32};
use crate::windows::SCN_MEM_EXECUTE;

const TLS64_ADDRESS_OF_INDEX: usize = 16;
/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
const LOAD_LEN: usize = 9;
/// The part of it that is the same for every register, and where it starts.
const LOAD_TAIL: [u8; 5] = [0x25, 0x58, 0, 0, 0];
const TAIL_AT: usize = LOAD_LEN - LOAD_TAIL.len();
const THUNK_SIZE: usize = 32;

/// The TLS index the OS gave the title's image (`u32::MAX`: none yet).
static TITLE_INDEX: AtomicU32 = AtomicU32::new(u32::MAX);

/// The slot of the thread's TLS array that holds the title's static TLS
/// block (`gs:[0x58]` then `[index]`): what the title's `[gs:58h][0]`
/// reads once its loads are redirected. `None` before the image is mapped,
/// or if it has no static TLS.
pub fn title_tls_index() -> Option<u32> {
    let index = TITLE_INDEX.load(Ordering::Relaxed);
    (index != u32::MAX).then_some(index)
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0. Returns the number of loads patched.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    TITLE_INDEX.store(index, Ordering::Relaxed);
    if index == 0 {
        return Ok(0);
    }
    // Placed from the image's start, so in reach of all of an image that
    // is not larger than a gigabyte; `patch` checks each call.
    let thunks = POOL.place(base, &thunks(index))?;
    let writing = Writing::begin();
    let mut patched = 0;
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        // SAFETY: a section of the mapped image, of which no code runs yet.
        patched += unsafe {
            let mut code = Writable::new(&writing, start, section.virtual_size as usize)?;
            patch(code.bytes(), start, thunks)?
        };
    }
    // SAFETY: see `index_at`; `.data` is writable.
    unsafe { index_at.write(0) };
    tracing::debug!(index, patched, "static TLS: redirected");
    Ok(patched)
}

/// Rewrites each `mov r64, gs:[0x58]` in `code` (at address `at`) as
/// `call thunks[r]; nop4`. `thunks` must be within 2 GiB of `code`; if a
/// thunk is out of `rel32` reach, bails before writing that site's bytes
/// (sites patched earlier in `code` stay patched).
fn patch(code: &mut [u8], at: usize, thunks: usize) -> Result<usize> {
    let tail = memmem::Finder::new(&LOAD_TAIL);
    let mut count = 0;
    let mut from = TAIL_AT;
    while let Some(found) = code.get(from..).and_then(|rest| tail.find(rest)) {
        let i = from + found - TAIL_AT;
        from = i + LOAD_LEN;
        let &[prefix, rex, opcode, modrm] = &code[i..i + TAIL_AT] else {
            unreachable!()
        };
        let reg = usize::from((modrm >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        // shortcut: a byte match, not a decode. In the title all
        // 53,246 hits are instruction starts and none is missed (checked
        // against a full disassembly); decode .text if a title shows one.
        if prefix != 0x65
            || !matches!(rex, 0x48 | 0x4C)
            || opcode != 0x8B
            || modrm & 0xC7 != 0x04
            || reg == 4
        {
            continue;
        }
        let Some(rel) = rel32(at + i + 5, thunks + reg * THUNK_SIZE) else {
            bail!("TLS thunk out of rel32 reach");
        };
        code[i] = 0xE8;
        code[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
        code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
        count += 1;
    }
    Ok(count)
}

/// One thunk per register, [`THUNK_SIZE`] apart: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
fn thunks(index: u32) -> Vec<u8> {
    let mut block = vec![0xCC; 16 * THUNK_SIZE];
    for (thunk, reg) in block.chunks_exact_mut(THUNK_SIZE).zip(0u8..) {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = vec![0x65, 0x48 | r << 2, 0x8B, low << 3 | 4];
        code.extend(LOAD_TAIL);
        code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24); // SIB: [r12 + disp32]
        }
        code.extend((index * 8).to_le_bytes());
        code.push(0xC3);
        thunk[..code.len()].copy_from_slice(&code);
    }
    block
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mov rax, gs:[0x58]` (REX.W), the load `patch` rewrites.
    const LOAD: [u8; LOAD_LEN] = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0];

    fn buffer() -> Vec<u8> {
        let mut code = vec![0xCC; 16];
        code[..LOAD_LEN].copy_from_slice(&LOAD);
        code
    }

    #[test]
    fn patch_rewrites_load_within_reach() {
        let at = 0x0000_7FF6_8000_0000;
        let thunks = 0x0000_7FF6_9000_0000;
        let mut code = buffer();
        let count = patch(&mut code, at, thunks).unwrap();
        assert_eq!(count, 1);
        assert_eq!(code[0], 0xE8);
        let rel = thunks as i64 - (at + 5) as i64;
        assert_eq!(code[1..5], i32::try_from(rel).unwrap().to_le_bytes());
        assert_eq!(code[5..9], [0x0F, 0x1F, 0x40, 0x00]);
    }

    /// Each register's load, among bytes that only look like one: another
    /// opcode, another segment, a 32-bit load, the stack pointer, a tail at
    /// the very start, a load cut off at the end.
    #[test]
    fn patch_rewrites_every_load_and_nothing_else() {
        let (at, thunks) = (0x1_4000_0000usize, 0x1_5000_0000usize);
        let load = |reg: u8| {
            [
                0x65,
                0x48 | (reg & 8) >> 1,
                0x8B,
                (reg & 7) << 3 | 4,
                0x25,
                0x58,
                0,
                0,
                0,
            ]
        };
        let mut code = LOAD_TAIL.to_vec();
        for (byte, value) in [(0, 0x64), (1, 0x40), (2, 0x89), (3, 0x05)] {
            let mut other = load(0);
            other[byte] = value;
            code.extend(other);
        }
        code.extend(load(4));
        let first = code.len();
        let registers: Vec<u8> = (0..16).filter(|&reg| reg != 4).collect();
        for &reg in &registers {
            code.extend(load(reg));
        }
        let end = code.len();
        code.extend(&load(0)[..LOAD_LEN - 1]);
        let before = code.clone();
        assert_eq!(patch(&mut code, at, thunks).unwrap(), registers.len());
        assert_eq!(
            (&code[..first], &code[end..]),
            (&before[..first], &before[end..])
        );
        for (call, &reg) in code[first..end].chunks_exact(LOAD_LEN).zip(&registers) {
            let site = at + call.as_ptr() as usize - code.as_ptr() as usize;
            let rel = i32::from_le_bytes(call[1..5].try_into().unwrap());
            assert_eq!(call[0], 0xE8);
            assert_eq!(
                (site + 5).wrapping_add_signed(rel as isize),
                thunks + usize::from(reg) * THUNK_SIZE
            );
            assert_eq!(call[5..], [0x0F, 0x1F, 0x40, 0x00]);
        }
    }

    #[test]
    fn patch_bails_without_writing_when_thunk_out_of_reach() {
        let at = 0x0000_7FF6_8000_0000;
        let thunks = 0x0000_01A0_0000_0000; // |rel| > 2^31
        let mut code = buffer();
        let before = code.clone();
        let err = patch(&mut code, at, thunks).unwrap_err();
        assert!(err.to_string().contains("rel32"), "{err}");
        assert_eq!(code, before, "code must be untouched on bail");
    }
}
