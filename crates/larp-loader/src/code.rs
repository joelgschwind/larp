//! Writing machine code: over the title's, and into memory of ours near it.
//!
//! Title code reaches what we add through 32-bit displacements (a jump, a
//! call, a RIP-relative operand), so generated code and moved data lie
//! within [`REACH`] of what uses them. All of it stays for the life of the
//! process: title code may hold its address.
//!
//! Generated code shares blocks of [`BLOCK`] bytes, the unit Windows hands
//! out addresses in. A block is executable at all times, and writable too
//! only while a piece is added ([`Writable`]), because other pieces of it
//! may be running. One thread writes at a time ([`Writing`]).

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, TryLockError};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_PROTECTION_FLAGS,
    PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::detour::DetourError;

/// How far our memory may lie from the address it serves. Half of what a
/// 32-bit displacement reaches: the rest is for what displaced instructions
/// address elsewhere in their image, and for an image's other end.
const REACH: usize = 1 << 30;
/// The granularity of `VirtualAlloc`'s addresses.
const BLOCK: usize = 0x1_0000;
/// Where pieces of generated code start: the processor's fetch blocks.
const ALIGN: usize = 16;

/// Blocks of generated code: each one's address and the bytes used.
pub(crate) struct Pool(Mutex<Vec<(usize, usize)>>);

/// The process's generated code.
pub(crate) static POOL: Pool = Pool::new();

impl Pool {
    pub(crate) const fn new() -> Pool {
        Pool(Mutex::new(Vec::new()))
    }

    /// Puts `code` (position-independent) within reach of `near` and
    /// returns its address.
    pub(crate) fn place(&self, near: usize, code: &[u8]) -> Result<usize, DetourError> {
        self.place_with(&Writing::begin(), near, code.len(), |_| Ok(code.to_vec()))
    }

    /// [`Self::place`] for code that depends on its own address: `build`
    /// gets the address and returns the code, `len` bytes at most. Nothing
    /// is used up on an error.
    pub(crate) fn place_with(
        &self,
        writing: &Writing,
        near: usize,
        len: usize,
        build: impl FnOnce(usize) -> Result<Vec<u8>, DetourError>,
    ) -> Result<usize, DetourError> {
        if len > BLOCK {
            return Err(DetourError::Length(len));
        }
        let mut blocks = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let serves =
            |&(at, used): &(usize, usize)| at.abs_diff(near) <= REACH && used + len <= BLOCK;
        let index = match blocks.iter().position(serves) {
            Some(index) => index,
            None => {
                blocks.push((allocate_near(near, 0, BLOCK, PAGE_EXECUTE_READ)?, 0));
                blocks.len() - 1
            }
        };
        let (block, used) = blocks[index];
        let at = block + used;
        let code = build(at)?;
        if code.len() > len {
            return Err(DetourError::Length(code.len()));
        }
        // SAFETY: a part of our block that no one has the address of yet.
        unsafe { Writable::new(writing, at, len)?.write(&code) };
        blocks[index].1 = (used + len).next_multiple_of(ALIGN);
        Ok(at)
    }

    #[cfg(test)]
    pub(crate) fn blocks(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// `len` zeroed, writable bytes within reach of all of `[base, base + size)`.
pub(crate) fn data_near(base: usize, size: usize, len: usize) -> Result<usize, DetourError> {
    allocate_near(base, size, len, PAGE_READWRITE)
}

/// The free address nearest to `[base, base + size)` on either side, up to
/// [`REACH`] away.
fn allocate_near(
    base: usize,
    size: usize,
    len: usize,
    protection: PAGE_PROTECTION_FLAGS,
) -> Result<usize, DetourError> {
    if size >= REACH {
        return Err(DetourError::NoRoom(base));
    }
    let below = len.next_multiple_of(BLOCK);
    let above = (base + size).next_multiple_of(BLOCK);
    for step in (0..REACH).step_by(BLOCK) {
        for hint in [base.checked_sub(below + step), above.checked_add(step)] {
            // Windows takes the hint 0 for "anywhere".
            let Some(hint) = hint.filter(|&hint| hint >= BLOCK) else {
                continue;
            };
            // SAFETY: a fresh allocation at a free address, or null.
            let at = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    protection,
                )
            };
            if !at.is_null() {
                return Ok(at as usize);
            }
        }
    }
    Err(DetourError::NoRoom(base))
}

/// The right to change code, which one thread has at a time. Protection
/// belongs to whole pages: of two threads writing to one page, the first
/// to finish would take the other's access away in the middle of its write,
/// and the other would leave the page writable.
pub(crate) struct Writing(#[allow(dead_code)] MutexGuard<'static, ()>);

static WRITING: Mutex<()> = Mutex::new(());

impl Writing {
    /// Waits for the thread that has it. A thread that has it passes it on
    /// and does not ask again.
    pub(crate) fn begin() -> Writing {
        Writing(WRITING.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// `None` while another thread has it: for an exception handler, which
    /// must not wait.
    pub(crate) fn try_begin() -> Option<Writing> {
        match WRITING.try_lock() {
            Ok(guard) => Some(Writing(guard)),
            Err(TryLockError::Poisoned(e)) => Some(Writing(e.into_inner())),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

/// Code made writable (and left executable) until this is dropped, which
/// gives it its protection back and flushes it.
pub(crate) struct Writable<'a> {
    _writing: &'a Writing,
    at: usize,
    len: usize,
    protection: PAGE_PROTECTION_FLAGS,
}

impl<'a> Writable<'a> {
    /// # Safety
    /// `[at, at + len)` is mapped in pages of one protection, and stays
    /// mapped while this lives.
    pub(crate) unsafe fn new(
        writing: &'a Writing,
        at: usize,
        len: usize,
    ) -> Result<Self, DetourError> {
        let mut protection = 0;
        // SAFETY: changes the protection of mapped memory, by contract.
        let changed = unsafe {
            VirtualProtect(
                at as *const c_void,
                len,
                PAGE_EXECUTE_READWRITE,
                &mut protection,
            )
        };
        if changed == 0 {
            return Err(DetourError::Protect(at));
        }
        Ok(Writable {
            _writing: writing,
            at,
            len,
            protection,
        })
    }

    /// Writes `code` at the start, at most the bytes made writable.
    ///
    /// # Safety
    /// No thread runs or reads the bytes meanwhile, and `code` may stand
    /// there.
    pub(crate) unsafe fn write(&mut self, code: &[u8]) {
        assert!(code.len() <= self.len);
        // SAFETY: writable, long enough, and not in use, by contract.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), self.at as *mut u8, code.len()) };
    }

    /// The bytes themselves.
    ///
    /// # Safety
    /// As [`Self::write`], for as long as the slice is held.
    pub(crate) unsafe fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: mapped and writable while `self` lives; not in use, by
        // contract.
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

impl Drop for Writable<'_> {
    fn drop(&mut self) {
        let mut ignored = 0;
        // SAFETY: the memory `new` changed, given back what it had.
        unsafe {
            VirtualProtect(
                self.at as *const c_void,
                self.len,
                self.protection,
                &mut ignored,
            );
            FlushInstructionCache(GetCurrentProcess(), self.at as *const c_void, self.len);
        }
    }
}

/// `jmp [rip+0]`, followed by the address: reaches any address and touches
/// no register.
pub(crate) const JUMP_LEN: usize = 14;

pub(crate) fn jump(to: usize) -> [u8; JUMP_LEN] {
    let mut code = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    code[6..].copy_from_slice(&(to as u64).to_le_bytes());
    code
}

/// The register a [`jump_with`] loads, as the `mov r64, imm64` that does.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Load {
    Rcx,
    R11,
}

/// `mov <load>, value; jmp [rip+0]; <to>`: a jump to a routine that says
/// where it came from. No other register is touched.
pub(crate) fn jump_with(load: Load, value: usize, to: usize) -> [u8; 10 + JUMP_LEN] {
    let mut code = [0; 10 + JUMP_LEN];
    code[..2].copy_from_slice(match load {
        Load::Rcx => &[0x48, 0xB9],
        Load::R11 => &[0x49, 0xBB],
    });
    code[2..10].copy_from_slice(&(value as u64).to_le_bytes());
    code[10..].copy_from_slice(&jump(to));
    code
}

/// The 32-bit displacement to `to` from the end of an instruction at `end`;
/// `None` out of its reach.
pub(crate) fn rel32(end: usize, to: usize) -> Option<i32> {
    i32::try_from(to as i64 - end as i64).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mov eax, n; ret`.
    fn returns(n: u32) -> Vec<u8> {
        let mut code = vec![0xB8];
        code.extend(n.to_le_bytes());
        code.push(0xC3);
        code
    }

    #[test]
    fn pieces_share_a_block_and_earlier_ones_keep_running() {
        let pool = Pool::new();
        let near = returns as *const () as usize;
        let at: Vec<usize> = (0..200)
            .map(|n| pool.place(near, &returns(n)).unwrap())
            .collect();
        assert_eq!(pool.blocks(), 1);
        for (n, &at) in at.iter().enumerate() {
            assert!(at.is_multiple_of(ALIGN) && at.abs_diff(near) <= REACH + BLOCK);
            // SAFETY: the function placed there.
            let f: extern "system" fn() -> u32 = unsafe { std::mem::transmute(at) };
            assert_eq!(f(), n as u32);
        }
    }

    #[test]
    fn a_full_block_gets_a_neighbour_and_a_failed_build_takes_nothing() {
        let pool = Pool::new();
        let near = returns as *const () as usize;
        let first = pool.place(near, &[0xC3]).unwrap();
        assert!(
            pool.place_with(&Writing::begin(), near, 64, |_| Err(DetourError::Reach(0)))
                .is_err()
        );
        assert_eq!(pool.place(near, &[0xC3]).unwrap(), first + ALIGN);
        pool.place(near, &vec![0xC3; BLOCK - 2 * ALIGN]).unwrap();
        assert_eq!(pool.blocks(), 1);
        pool.place(near, &[0xC3]).unwrap();
        assert_eq!(pool.blocks(), 2);
        assert!(pool.place(near, &vec![0xC3; BLOCK + 1]).is_err());
    }

    #[test]
    fn data_is_zeroed_writable_and_in_reach_of_both_ends() {
        let base = returns as *const () as usize;
        let size = 0x10_0000;
        let at = data_near(base, size, 0x2_0000).unwrap();
        assert!(rel32(base, at).is_some() && rel32(base + size, at).is_some());
        // SAFETY: our fresh allocation.
        let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, 0x2_0000) };
        assert!(bytes.iter().all(|&b| b == 0));
        bytes.fill(1);
        assert!(data_near(base, REACH, 16).is_err());
    }

    /// Neighbours in one page, written over by many threads at once while
    /// they run: every write must find the page writable, and every call
    /// find whole code.
    #[test]
    fn threads_patch_neighbours_in_one_page() {
        let near = returns as *const () as usize;
        let at: Vec<usize> = (0..8)
            .map(|_| POOL.place(near, &returns(0)).unwrap())
            .collect();
        std::thread::scope(|threads| {
            for &at in &at {
                threads.spawn(move || {
                    // SAFETY: the function placed there, this thread's own.
                    let f: extern "system" fn() -> u32 = unsafe { std::mem::transmute(at) };
                    for n in 0..500u32 {
                        // SAFETY: as above, and not running now.
                        unsafe { crate::detour::patch(at, &returns(n), &returns(n + 1)) }.unwrap();
                        assert_eq!(f(), n + 1);
                        POOL.place(near, &[0xC3]).unwrap();
                    }
                });
            }
        });
    }

    /// What the test above can only catch by chance.
    #[test]
    fn a_second_writer_waits_for_the_first() {
        let at = POOL
            .place(returns as *const () as usize, &returns(1))
            .unwrap();
        // SAFETY: the function placed there.
        let f: extern "system" fn() -> u32 = unsafe { std::mem::transmute(at) };
        let writing = Writing::begin();
        std::thread::scope(|threads| {
            assert!(
                threads
                    .spawn(|| Writing::try_begin().is_none())
                    .join()
                    .unwrap()
            );
            // SAFETY: as above; it runs meanwhile, but only if this fails.
            let second = threads
                .spawn(move || unsafe { crate::detour::patch(at, &returns(1), &returns(2)) });
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert_eq!((f(), second.is_finished()), (1, false));
            drop(writing);
            second.join().unwrap().unwrap();
        });
        assert_eq!(f(), 2);
    }
}
