//! Detours: our code in place of a title function, which stays callable.
//!
//! ```text
//! function:  jmp hook               ; E9 rel32, over its first instructions
//!                                   ; (jmp relay if the hook is out of reach)
//! relay:     jmp [rip+0]; <hook>    ; FF 25 00000000, imm64
//! original:  <the instructions the jump displaced>
//!            jmp [rip+0]; <function + their length>
//! ```
//!
//! The relay and the copy lie in memory of ours within reach of a 32-bit
//! jump of the function (`crate::code`); the hook may lie anywhere. Calling `original` runs the function as it was: no
//! register is touched on either way, and from the end of the displaced
//! instructions on the function's frame and unwind data are its own (a
//! stack walk from inside it passes through the hook's frame to the
//! title's caller). The copy itself has no unwind data: a walk of a thread
//! caught in those few instructions reads it as a leaf.
//!
//! shortcut: there is no instruction decoder here. The caller names the
//! displaced bytes (whole instructions, five bytes or more, from the
//! disassembly of the one build the hook is for), and they are compared
//! with the image before anything is written, so another build is refused
//! and not broken. A moved instruction needs one thing changed, a
//! RIP-relative displacement, and the caller says where those lie.
//! Relative branches and calls cannot be displaced, nor can instructions
//! another branch of the function jumps to.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::code::{self, JUMP_LEN, POOL, Pool, Writable, Writing, rel32};

/// The most bytes a detour displaces: a five-byte jump can end inside an
/// instruction of up to fifteen.
const MAX_DISPLACED: usize = 19;

#[derive(Debug, thiserror::Error)]
pub enum DetourError {
    #[error(
        "a detour displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {0}"
    )]
    Length(usize),
    #[error("a displacement at {0} is not inside the displaced bytes")]
    Displacement(usize),
    #[error("the code at {0:#x} is not the code the hook was written for")]
    OtherCode(usize),
    #[error("no free memory near {0:#x}")]
    NoRoom(usize),
    #[error("{0:#x} is out of reach of a 32-bit displacement")]
    Reach(usize),
    #[error("the code at {0:#x} cannot be made writable")]
    Protect(usize),
}

/// Refuses code at `target` that is not `expected`.
///
/// # Safety
/// `target` is mapped, for `expected.len()` bytes.
pub(crate) unsafe fn check(target: usize, expected: &[u8]) -> Result<(), DetourError> {
    // SAFETY: mapped, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, expected.len()) } != expected {
        return Err(DetourError::OtherCode(target));
    }
    Ok(())
}

/// [`check`] for code a five-byte jump or call goes over: whole instructions,
/// [`MAX_DISPLACED`] bytes at most.
///
/// # Safety
/// As [`check`].
unsafe fn check_displaced(target: usize, expected: &[u8]) -> Result<(), DetourError> {
    if !(5..=MAX_DISPLACED).contains(&expected.len()) {
        return Err(DetourError::Length(expected.len()));
    }
    // SAFETY: by contract.
    unsafe { check(target, expected) }
}

/// `opcode` (`E8`, a call, or `E9`, a jump) at `target` to `to`, followed by
/// `rest` up to `len` bytes: what stands over `len` bytes of instructions.
fn branch(
    opcode: u8,
    target: usize,
    to: usize,
    len: usize,
    rest: u8,
) -> Result<Vec<u8>, DetourError> {
    let displacement = rel32(target + 5, to).ok_or(DetourError::Reach(to))?;
    let mut code = vec![rest; len];
    code[0] = opcode;
    code[1..5].copy_from_slice(&displacement.to_le_bytes());
    Ok(code)
}

/// Where a branch at `target` goes to get to `hook`: the hook itself if it
/// is in reach, else a relay of ours.
pub(crate) fn reachable(
    writing: &Writing,
    target: usize,
    hook: usize,
) -> Result<usize, DetourError> {
    match rel32(target + 5, hook) {
        Some(_) => Ok(hook),
        None => POOL.place_with(writing, target, JUMP_LEN, |_| Ok(code::jump(hook).to_vec())),
    }
}

/// Puts `hook` in place of the function at `target`, whose first bytes are
/// `displaced`, and stores in `original` what to call for the function as
/// it was (same signature), before the first call can reach the hook.
/// `rip_relative` holds the offsets in `displaced` of the 32-bit
/// displacements of RIP-relative operands. On an error the function is as
/// it was.
///
/// # Safety
/// `target` is the start of a function in mapped code whose first
/// `displaced.len()` bytes are whole instructions that no branch targets and
/// that hold no relative branch; `hook` has the function's signature and
/// lives as long as the process; no thread is executing those bytes (the
/// write over them is not atomic: detours go in before the title runs).
pub unsafe fn detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    // SAFETY: forwarded from the caller.
    unsafe { detour_in(&POOL, target, displaced, rip_relative, hook, original) }
}

/// [`detour`] with its relay and copy in `pool`.
///
/// # Safety
/// As [`detour`].
unsafe fn detour_in(
    pool: &Pool,
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    let len = displaced.len();
    // SAFETY: mapped code, by contract.
    unsafe { check_displaced(target, displaced) }?;
    if let Some(&at) = rip_relative.iter().find(|&&at| at + 4 > len) {
        return Err(DetourError::Displacement(at));
    }
    let writing = Writing::begin();
    // First, so that a refusal leaves nothing behind.
    // SAFETY: mapped code, by contract.
    let mut entry = unsafe { Writable::new(&writing, target, len) }?;
    let mut patched = Vec::new();
    let relay = pool.place_with(&writing, target, JUMP_LEN + len + JUMP_LEN, |relay| {
        let copy = relay + JUMP_LEN;
        let mut code = code::jump(hook).to_vec();
        code.extend(displaced);
        for &at in rip_relative {
            // The operand is where it was; the instruction is not.
            let field = JUMP_LEN + at;
            let old = i32::from_le_bytes(code[field..field + 4].try_into().expect("four bytes"));
            let aimed = (target + at + 4).wrapping_add_signed(old as isize);
            let new = rel32(copy + at + 4, aimed).ok_or(DetourError::Reach(aimed))?;
            code[field..field + 4].copy_from_slice(&new.to_le_bytes());
        }
        code.extend(code::jump(target + len));
        let to = rel32(target + 5, hook).map_or(relay, |_| hook);
        // The jump, and traps over what is left of the last instruction.
        patched = branch(0xE9, target, to, len, 0xCC)?;
        Ok(code)
    })?;
    // Before the jump that lets the first call reach the hook.
    original.store(relay + JUMP_LEN, Ordering::Release);
    // SAFETY: no thread runs these bytes, by contract.
    unsafe { entry.write(&patched) };
    tracing::trace!(
        target = format_args!("{target:#x}"),
        relay = format_args!("{relay:#x}"),
        hook = format_args!("{hook:#x}"),
        "detour: placed"
    );
    Ok(())
}

/// Puts `hook` in place of the function at `target` for good: the
/// function's entry jumps to the hook (directly, or through a relay of
/// ours when the hook is out of a 32-bit jump's reach) and nothing
/// that can run the function as it was is kept. `entry` names the
/// function's first bytes, compared with the image before anything is
/// written, so another build is refused and not broken. On an error the
/// function is as it was.
///
/// The bytes the jump covers are never run again, so unlike [`detour`]'s
/// they may hold a relative call or branch, or a RIP-relative operand. What
/// is still required: `entry` is whole instructions of five bytes or more
/// (the jump's five, with traps over the rest of the last), no thread is
/// inside them while they are written, and the function is at least as long
/// as the jump.
///
/// # Safety
/// `target` is the start of a function in mapped code, at least five bytes
/// long, whose first bytes are `entry`; `hook` has the function's signature
/// and does all the function did that its callers rely on, and lives as long
/// as the process; no thread is executing those bytes (replacements go in
/// before the title runs).
pub unsafe fn replace(target: usize, entry: &[u8], hook: usize) -> Result<(), DetourError> {
    // SAFETY: mapped code whose first instructions are never run again, by
    // contract.
    unsafe {
        check_displaced(target, entry)?;
        let writing = Writing::begin();
        let jump = branch(
            0xE9,
            target,
            reachable(&writing, target, hook)?,
            entry.len(),
            0xCC,
        )?;
        Writable::new(&writing, target, entry.len())?.write(&jump);
    }
    tracing::trace!(
        target = format_args!("{target:#x}"),
        hook = format_args!("{hook:#x}"),
        "replacement: placed"
    );
    Ok(())
}

/// Makes the call at `target` (the five bytes `old`: `E8` and a 32-bit
/// displacement) call `hook` in place of the function it named; the
/// arguments and the return are the instruction's own, so `hook` has the
/// signature of the function it stands in for at this one site. On an error
/// the code is as it was.
///
/// # Safety
/// `target` is a direct call in mapped code whose bytes are `old`; `hook`
/// may be called there and lives as long as the process; no thread is
/// executing those bytes (they go in before the title runs).
pub unsafe fn call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    if old[0] != 0xE8 {
        return Err(DetourError::OtherCode(target));
    }
    // SAFETY: a call of mapped code that no thread runs, by contract.
    unsafe {
        check(target, old)?;
        let writing = Writing::begin();
        let call = branch(
            0xE8,
            target,
            reachable(&writing, target, hook)?,
            old.len(),
            0x90,
        )?;
        Writable::new(&writing, target, old.len())?.write(&call);
    }
    Ok(())
}

/// `len` zeroed, writable bytes of ours that a 32-bit displacement in code
/// near `target` reaches, for a table of the title's moved out of its
/// image ([`patch`] then aims the instructions that address it). Never
/// freed.
pub fn near_data(target: usize, len: usize) -> Result<usize, DetourError> {
    code::data_near(target, 0, len)
}

/// Writes `new` over the bytes `old` of title code at `target` (whole
/// instructions of the same length). On an error the code is as it was.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions, and
/// `new` is code that may stand there; no thread is executing those bytes
/// (patches go in before the title runs).
pub unsafe fn patch(target: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
    if old.is_empty() || new.len() != old.len() {
        return Err(DetourError::Length(new.len()));
    }
    // SAFETY: mapped code that no thread runs, by contract.
    unsafe {
        check(target, old)?;
        Writable::new(&Writing::begin(), target, old.len())?.write(new);
    }
    Ok(())
}

/// Puts `stub` (position-independent code that ends in `ret` and leaves
/// every register the title's code at `target` still needs) in memory
/// of ours near `target` and writes a call to it over the instructions `old`
/// there (whole instructions, five bytes or more; what is left of them
/// becomes no-ops). The stub does what `old` did, and more. On an error the
/// code is as it was.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions that no
/// branch enters but at their first; `stub` may run in their place; no
/// thread is executing those bytes (stubs go in before the title runs).
pub unsafe fn call_stub(target: usize, old: &[u8], stub: &[u8]) -> Result<(), DetourError> {
    // SAFETY: mapped code that no thread runs, by contract.
    unsafe {
        check_displaced(target, old)?;
        let call = branch(0xE8, target, POOL.place(target, stub)?, old.len(), 0x90)?;
        Writable::new(&Writing::begin(), target, old.len())?.write(&call);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE,
        UnmapViewOfFile,
    };

    const PAGE: usize = 0x1000;

    #[test]
    fn detour_failed_target_protect_leaves_original_and_pool_unchanged() {
        extern "system" fn dummy_hook() {}

        // Create a pagefile-backed section, write a 5-byte stub via a writable
        // view, then map a read-only view so reading `displaced` succeeds while
        // `VirtualProtect(..., PAGE_EXECUTE_READWRITE)` fails deterministically.
        let stub = [0x90u8; 5];
        // SAFETY: Win32 section creation, view mapping, and cleanup.
        unsafe {
            let mapping = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!mapping.is_null());

            let rw = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!rw.Value.is_null());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), rw.Value.cast::<u8>(), stub.len());
            assert_ne!(UnmapViewOfFile(rw), 0);

            let ro = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, PAGE);
            assert!(!ro.Value.is_null());

            let target = ro.Value as usize;
            let original = AtomicUsize::new(0);
            // A pool of the test's own: other tests use the global one.
            let pool = Pool::new();

            let err = detour_in(
                &pool,
                target,
                &stub,
                &[],
                dummy_hook as *const () as usize,
                &original,
            )
            .expect_err("VirtualProtect(PAGE_EXECUTE_READWRITE) must fail on FILE_MAP_READ view");
            assert!(
                matches!(err, DetourError::Protect(addr) if addr == target),
                "unexpected error: {err:?}"
            );
            assert_eq!(
                original.load(Ordering::Acquire),
                0,
                "original must not be mutated when VirtualProtect(target) fails"
            );
            assert_eq!(
                pool.blocks(),
                0,
                "nothing must be placed when VirtualProtect(target) fails"
            );

            assert_ne!(UnmapViewOfFile(ro), 0);
            assert_ne!(CloseHandle(mapping), 0);
        }
    }

    #[test]
    fn detour_relocates_rip_relative_instruction_and_runs_original_trampoline() {
        static ORIG: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn hook(x: u32) -> u32 {
            // SAFETY: `ORIG` holds the trampoline matching `extern "system" fn(u32) -> u32`.
            let orig: extern "system" fn(u32) -> u32 =
                unsafe { std::mem::transmute(ORIG.load(Ordering::Acquire)) };
            orig(x) + 100
        }

        // Code layout:
        //   0x00: 8b 05 0a 00 00 00   mov eax, dword ptr [rip + 10]  (targets 0x10)
        //   0x06: 01 c8               add eax, ecx
        //   0x08: c3                  ret
        //   0x10: 2a 00 00 00         u32 = 42
        let displaced = [0x8b, 0x05, 0x0a, 0x00, 0x00, 0x00];
        let mut code = [0u8; 20];
        code[0..6].copy_from_slice(&displaced);
        code[6..9].copy_from_slice(&[0x01, 0xc8, 0xc3]);
        code[16..20].copy_from_slice(&42u32.to_le_bytes());

        let at = POOL.place(hook as *const () as usize, &code).unwrap();
        // SAFETY: the function above.
        let func: extern "system" fn(u32) -> u32 = unsafe { std::mem::transmute(at) };
        assert_eq!(func(5), 47);
        // SAFETY: our code, not running; whole instructions, as listed.
        unsafe { detour(at, &displaced, &[2], hook as *const () as usize, &ORIG) }
            .expect("detour must succeed on executable code");
        assert_ne!(ORIG.load(Ordering::Acquire), 0);
        assert_eq!(func(5), 147);
    }

    extern "system" fn doubled(x: u32) -> u32 {
        x * 2
    }

    #[test]
    fn a_hook_out_of_reach_is_reached_through_a_relay() {
        // An address no 32-bit displacement reaches, on either side.
        let far = (doubled as *const () as usize) ^ (1 << 40);
        // lea eax, [rcx + 1]; nop; nop; ret
        let code = [0x8d, 0x41, 0x01, 0x90, 0x90, 0xc3];
        for (hook, direct) in [(doubled as *const () as usize, true), (far, false)] {
            let at = POOL.place(doubled as *const () as usize, &code).unwrap();
            // SAFETY: our code, never run with the far hook.
            unsafe { replace(at, &code[..5], hook) }.unwrap();
            // SAFETY: the jump just written.
            let to = unsafe { ((at + 1) as *const i32).read_unaligned() };
            let to = (at + 5).wrapping_add_signed(to as isize);
            if direct {
                assert_eq!(to, hook);
                // SAFETY: replaced by a function of this signature.
                let func: extern "system" fn(u32) -> u32 = unsafe { std::mem::transmute(at) };
                assert_eq!(func(21), 42);
            } else {
                // SAFETY: a relay of ours.
                assert_eq!(
                    unsafe { (to as *const [u8; JUMP_LEN]).read() },
                    code::jump(hook)
                );
            }
        }
    }

    #[test]
    fn a_stub_and_a_patch_stand_in_only_for_the_code_they_name() {
        // mov eax, ecx; add eax, 1; nop; ret
        let code = [0x89, 0xc8, 0x83, 0xc0, 0x01, 0x90, 0xc3];
        let at = POOL.place(doubled as *const () as usize, &code).unwrap();
        // SAFETY: the function above, as it is patched below.
        let func: extern "system" fn(u32) -> u32 = unsafe { std::mem::transmute(at) };
        // SAFETY: our code, not running; whole instructions.
        unsafe {
            assert!(matches!(
                patch(at, &[0x89, 0xc9], &[0x89, 0xc8]),
                Err(DetourError::OtherCode(_))
            ));
            assert!(matches!(
                patch(at, &code[..2], &[0x90]),
                Err(DetourError::Length(1))
            ));
            assert!(matches!(
                call_stub(at, &code[..4], &[0xc3]),
                Err(DetourError::Length(4))
            ));
            assert_eq!(func(1), 2);
            patch(at + 4, &[0x01], &[0x02]).unwrap();
            assert_eq!(func(1), 3);
            // lea eax, [rcx + 9]; ret
            let now = [0x89, 0xc8, 0x83, 0xc0, 0x02, 0x90];
            call_stub(at, &now, &[0x8d, 0x41, 0x09, 0xc3]).unwrap();
        }
        assert_eq!(func(1), 10);
    }
}
