//! Ported from Darner (crates/darner-loader/src/callhook.rs, GPL-3.0, TrustNo1,
//! git.gtahub.st/trustno1/Darner, release v2026.12.04.01) for the native mouse camera
//! (`larp_hle::mousehook`). Changed here: the thunks share blocks with the
//! loader's other generated code (`crate::code`), and the title's bytes are
//! checked and written by `crate::detour`.
//!
//! Small hooks in the title's code: a `call rel32` redirected to a thunk
//! (call-site redirect), or a function entry turned into a jump to one
//! (entry hook). The title's bytes are rewritten while no title code runs,
//! after checking them.
//!
//! The thunk saves every volatile register, the flags and xmm0-5, calls a
//! routine of ours with a pointer to the saved general registers
//! ([`Regs`]), restores everything, runs the bytes it replaced (an entry
//! hook's prologue; nothing for a call site) and jumps on to the original
//! code: the title sees the same registers, flags and stack as without it.
//! The routine runs on a 16-byte aligned stack with its shadow space.
//!
//! A routine may replace [`Regs::ret`] (the return address of the call
//! being made) with an [`after_stub`]: the function then returns there,
//! the stub calls a second routine with the function's `rax` and a slot to
//! put the real return address in, and returns there with `rax` and xmm0
//! as the function left them.

use std::sync::Mutex;

use anyhow::{Result, bail};

use crate::code::{self, POOL};
use crate::detour::{call_site, replace};

/// The general registers as the thunk saved them, lowest address first;
/// `ret` is the return address on the stack (writable: see the module).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

/// Called before the hooked code, with the saved registers.
pub type Before = unsafe extern "C" fn(*mut Regs);
/// Called when a function whose return an [`after_stub`] took returns:
/// its `rax`, and the slot to write the real return address into.
pub type After = unsafe extern "C" fn(u64, *mut u64);

/// Whether `code`, at address `site`, is `call target`.
fn is_call_to(code: &[u8; 5], site: usize, target: usize) -> bool {
    code[0] == 0xE8
        && code::rel32(site + 5, target).is_some_and(|to| code[1..] == to.to_le_bytes())
}

/// The thunk: saves, calls `before`, restores, runs `replaced`, jumps to
/// `resume`. Position independent.
fn before_thunk(before: usize, replaced: &[u8], resume: usize) -> Vec<u8> {
    let mut c = vec![0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53];
    c.extend([0x48, 0x81, 0xEC, 0x88, 0, 0, 0]); // sub rsp, 0x88
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x7F, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu [rsp+..], xmmN
    }
    c.extend([0x48, 0x8D, 0x8C, 0x24, 0x88, 0, 0, 0]); // lea rcx, [rsp+0x88]: the saved registers
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes()); // mov rax, before
    c.extend([0xFF, 0xD0]); // call rax
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x6F, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu xmmN, [rsp+..]
    }
    c.extend([0x48, 0x81, 0xC4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D]);
    c.extend(replaced);
    c.extend(code::jump(resume));
    c
}

/// The stub a function returns to when a [`Before`] routine took its
/// return ([`after_stub`]).
fn after_code(after: usize) -> Vec<u8> {
    let mut c = vec![0x48, 0x83, 0xEC, 0x08, 0x50, 0x48, 0x83, 0xEC, 0x30]; // sub rsp,8; push rax; sub rsp,0x30
    c.extend([0xF3, 0x0F, 0x7F, 0x44, 0x24, 0x20]); // movdqu [rsp+0x20], xmm0
    c.extend([0x48, 0x89, 0xC1, 0x48, 0x8D, 0x54, 0x24, 0x38]); // mov rcx, rax; lea rdx, [rsp+0x38]
    c.extend([0x48, 0xB8]);
    c.extend((after as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x20]); // movdqu xmm0, [rsp+0x20]
    c.extend([0x48, 0x83, 0xC4, 0x30, 0x58, 0xC3]); // add rsp,0x30; pop rax; ret
    c
}

/// Redirects the `call target` at `site` to a thunk that runs `before`,
/// then `target`. Refuses (and changes nothing) unless the 5 bytes there
/// are that call.
///
/// # Safety
/// `site` is mapped title code that no thread runs yet.
pub unsafe fn redirect_call(site: usize, target: usize, before: Before) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { (site as *const [u8; 5]).read() };
    if !is_call_to(&found, site, target) {
        bail!("bytes at {site:#x} are {found:02x?}, not a call to {target:#x}");
    }
    let thunk = POOL.place(site, &before_thunk(before as usize, &[], target))?;
    // SAFETY: the caller's promise.
    Ok(unsafe { call_site(site, &found, thunk) }?)
}

/// Turns the function entry at `entry`, whose first bytes must be
/// `prologue` (whole instructions, position independent, 5 to 19
/// bytes), into a jump to a thunk that runs `before`, then the prologue,
/// then the function from `entry + prologue.len()`. Refuses (and changes
/// nothing) if the bytes differ.
///
/// # Safety
/// `entry` is mapped title code that no thread runs yet, and no code jumps
/// into the middle of the prologue.
pub unsafe fn hook_entry(entry: usize, prologue: &[u8], before: Before) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
    if found != prologue {
        bail!("bytes at {entry:#x} are {found:02x?}, expected {prologue:02x?}");
    }
    let thunk = POOL.place(entry, &before_thunk(before as usize, prologue, entry + prologue.len()))?;
    // SAFETY: the caller's promise; the thunk runs the prologue and goes on
    // behind it.
    Ok(unsafe { replace(entry, prologue, thunk) }?)
}

/// The address of a stub that calls `after` (see the module); one per
/// routine, made once.
pub fn after_stub(after: After) -> Result<usize> {
    static MADE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, stub)) = made.iter().find(|m| m.0 == after as usize) {
        return Ok(stub);
    }
    // Anywhere does: the stub is reached by a return, not a rel32.
    let stub = POOL.place(after as usize, &after_code(after as usize))?;
    made.push((after as usize, stub));
    Ok(stub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static ENTRY_SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static RETURNED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    static STUB: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn target(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a * 1000 + b * 100 + c * 10 + d
    }

    unsafe extern "C" fn record(regs: *mut Regs) {
        // SAFETY: the thunk's saved registers.
        let r = unsafe { *regs };
        SEEN.lock().unwrap().push(r);
    }

    thread_local! {
        static RETURNS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn take_return(regs: *mut Regs) {
        // SAFETY: the thunk's saved registers.
        let r = unsafe { &mut *regs };
        ENTRY_SEEN.lock().unwrap().push(*r);
        RETURNS.with(|s| s.borrow_mut().push(r.ret));
        r.ret = STUB.load(Ordering::Relaxed) as u64;
    }

    unsafe extern "C" fn returned(rax: u64, slot: *mut u64) {
        let ret = RETURNS.with(|s| s.borrow_mut().pop()).expect("a taken return");
        RETURNED.lock().unwrap().push((rax, ret));
        // SAFETY: the stub's slot.
        unsafe { *slot = ret };
    }

    #[test]
    fn a_call_is_recognised_by_its_bytes() {
        let site = 0x1_4000_1000usize;
        let target = 0x1_4000_1040usize;
        let mut code = [0xE8, 0, 0, 0, 0];
        code[1..].copy_from_slice(&((target - site - 5) as i32).to_le_bytes());
        assert!(is_call_to(&code, site, target));
        assert!(!is_call_to(&code, site, target + 1));
        code[0] = 0xE9;
        assert!(!is_call_to(&code, site, target));
    }

    #[test]
    fn a_redirected_call_runs_the_routine_then_the_target_with_the_same_registers() {
        let t = target as *const () as usize;
        // sub rsp,0x28; call target; add rsp,0x28; ret
        let mut code = vec![0x48, 0x83, 0xEC, 0x28, 0xE8, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3];
        let probe = POOL
            .place_with(&code::Writing::begin(), t, code.len(), |at| {
                code[5..9].copy_from_slice(&code::rel32(at + 9, t).unwrap().to_le_bytes());
                Ok(code)
            })
            .unwrap();
        let site = probe + 4;
        // SAFETY: our executable code with that four-argument Win64 routine.
        let f: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(probe) };
        // Wrong target: refused, nothing changed.
        // SAFETY: our code, not running.
        assert!(unsafe { redirect_call(site, t + 1, record) }.is_err());
        // SAFETY: our code, not running.
        unsafe { redirect_call(site, t, record) }.unwrap();
        SEEN.lock().unwrap().clear();
        assert_eq!(f(1, 2, 3, 4), 1234);
        assert_eq!(f(5, 6, 7, 8), 5678);
        let seen = SEEN.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert_eq!((seen[0].rcx, seen[0].rdx, seen[0].r8, seen[0].r9), (1, 2, 3, 4));
        assert_eq!(seen[0].ret as usize, site + 5);
        assert_eq!((seen[1].rcx, seen[1].r9), (5, 8));
    }

    #[test]
    fn an_entry_hook_sees_the_arguments_and_the_return() {
        // push rsi; push rdi; push rbx; sub rsp,0x20 | lea rax,[rcx+rdx] |
        // add rsp,0x20; pop rbx; pop rdi; pop rsi; ret
        let prologue = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
        let mut code = prologue.to_vec();
        code.extend([0x48, 0x8D, 0x04, 0x11, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3]);
        let entry = POOL.place(record as *const () as usize, &code).unwrap();
        STUB.store(after_stub(returned).unwrap(), Ordering::Relaxed);
        // SAFETY: our code, not running.
        assert!(unsafe { hook_entry(entry, &[0x55, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20], take_return) }.is_err());
        // SAFETY: as above: refused, so the bytes are as they were.
        assert_eq!(unsafe { std::slice::from_raw_parts(entry as *const u8, 7) }, &prologue);
        // SAFETY: our code, not running.
        unsafe { hook_entry(entry, &prologue, take_return) }.unwrap();
        // SAFETY: our executable code with that two-argument Win64 routine.
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        ENTRY_SEEN.lock().unwrap().clear();
        RETURNED.lock().unwrap().clear();
        assert_eq!(f(40, 2), 42);
        assert_eq!(f(7, 8), 15);
        let seen = ENTRY_SEEN.lock().unwrap().clone();
        assert_eq!((seen[0].rcx, seen[0].rdx), (40, 2));
        let back = RETURNED.lock().unwrap().clone();
        assert_eq!(back.iter().map(|b| b.0).collect::<Vec<_>>(), [42, 15]);
        assert_eq!(back[0].1, seen[0].ret);
    }
}
