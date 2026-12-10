//! Something of ours done right after one call in the title's code returns,
//! whatever the function called takes and returns.
//!
//! The call (`E8 rel32`) is aimed at a stub that names the site and jumps
//! to a thunk. The thunk keeps the return address aside, puts its own
//! second half in its place and jumps to the function the title called,
//! which so runs with the argument registers (rcx, rdx, r8, r9, r10, xmm0
//! to xmm3) and the stack exactly as the title set them. When it returns,
//! the thunk calls what was asked for, with the first argument (rcx) the
//! function was called with, and returns to the title with the function's
//! rax and xmm0. While the function runs, a walk of the thread's stack is
//! wrong above it: the address it returns to is no function's.

use std::cell::RefCell;

use crate::code::{self, Load, POOL};
use crate::detour::{DetourError, call_site, check};

/// A site: the function its call named, and what runs after it (with the
/// call's rcx and the site's cookie). Never freed: its stub holds its
/// address, so a call finds it without a lock.
struct Site {
    callee: usize,
    after: fn(usize, usize),
    cookie: usize,
}

thread_local! {
    /// The calls under way on this thread: site, return address, rcx.
    static UNDER_WAY: RefCell<Vec<(&'static Site, usize, usize)>> = const { RefCell::new(Vec::new()) };
}

extern "C" fn enter(site: &'static Site, back: usize, first: usize) -> usize {
    UNDER_WAY.with_borrow_mut(|calls| calls.push((site, back, first)));
    site.callee
}

extern "C" fn leave() -> usize {
    let (site, back, first) = UNDER_WAY.with_borrow_mut(|calls| calls.pop()).expect("a call that was entered");
    (site.after)(first, site.cookie);
    back
}

unsafe extern "C" {
    fn larp_after_thunk();
}

std::arch::global_asm!(
    "
    .globl larp_after_thunk
    .def larp_after_thunk; .scl 2; .type 32; .endef
larp_after_thunk:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x68
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    mov [rsp + 0x60], r10
    mov r8, rcx
    mov rdx, [rsp + 0x88]
    mov rcx, r11
    call {enter}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    mov r10, [rsp + 0x60]
    add rsp, 0x68
    pop r9
    pop r8
    pop rdx
    pop rcx
    lea r11, [rip + 2f]
    mov [rsp], r11
    jmp rax
2:
    sub rsp, 0x40
    mov [rsp + 0x20], rax
    movups [rsp + 0x28], xmm0
    call {leave}
    mov r11, rax
    mov rax, [rsp + 0x20]
    movups xmm0, [rsp + 0x28]
    add rsp, 0x40
    jmp r11
    ",
    enter = sym enter,
    leave = sym leave,
);

/// Makes the call at `target` (the bytes `old`, `E8 rel32`) run `after`
/// when the function it names has returned, with the rcx that function
/// was called with and `cookie`.
///
/// # Safety
/// `target` is a call instruction of mapped title code with the bytes
/// `old`; the function it names returns to its caller (no jump out past
/// it, no exception through it); no title code runs yet.
pub unsafe fn call_after(target: usize, old: &[u8; 5], after: fn(usize, usize), cookie: usize) -> Result<(), DetourError> {
    // SAFETY: mapped code, by contract.
    unsafe { check(target, old) }?;
    let callee = (target + 5).wrapping_add_signed(i32::from_le_bytes([old[1], old[2], old[3], old[4]]) as isize);
    let site: &'static Site = Box::leak(Box::new(Site { callee, after, cookie }));
    let stub = code::jump_with(Load::R11, std::ptr::from_ref(site) as usize, larp_after_thunk as *const () as usize);
    // SAFETY: by contract.
    unsafe { call_site(target, old, POOL.place(target, &stub)?) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static RAN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    /// Six arguments of both kinds, so a register or stack word the thunk
    /// lost shows; calls itself through `again` to nest.
    extern "C" fn callee(a: u64, b: f64, c: u64, d: f64, e: u64, again: Option<extern "C" fn(u64, f64, u64, f64, u64, usize) -> f64>) -> f64 {
        let inner = again.map_or(0.0, |f| f(a + 1, b, c, d, e, 0));
        a as f64 + b * 10.0 + c as f64 * 100.0 + d * 1000.0 + e as f64 * 10000.0 + inner
    }

    fn ran(first: usize, cookie: usize) {
        RAN.lock().unwrap().push((first, cookie));
    }

    #[test]
    fn the_call_gets_its_arguments_and_the_caller_its_result() {
        let to = callee as *const () as usize;
        // sub rsp, 0x38; mov rax, [rsp + 0x60]; mov [rsp + 0x20], rax;
        // mov rax, [rsp + 0x68]; mov [rsp + 0x28], rax; call callee;
        // add rsp, 0x38; ret
        let mut code = vec![0x48, 0x83, 0xEC, 0x38];
        code.extend([0x48, 0x8B, 0x44, 0x24, 0x60, 0x48, 0x89, 0x44, 0x24, 0x20]);
        code.extend([0x48, 0x8B, 0x44, 0x24, 0x68, 0x48, 0x89, 0x44, 0x24, 0x28]);
        let call = code.len();
        code.extend([0xE8, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x38, 0xC3]);
        let mut old = [0xE8; 5];
        let at = POOL
            .place_with(&code::Writing::begin(), to, code.len(), |at| {
                old[1..].copy_from_slice(&code::rel32(at + call + 5, to).unwrap().to_le_bytes());
                code[call..call + 5].copy_from_slice(&old);
                Ok(code)
            })
            .unwrap();
        // SAFETY: the function above, which passes its arguments on.
        let f: extern "C" fn(u64, f64, u64, f64, u64, usize) -> f64 = unsafe { std::mem::transmute(at) };
        assert_eq!(f(1, 2.0, 3, 4.0, 5, 0), 54321.0);

        let other = [0xE8, 1, 2, 3, 4];
        // SAFETY: our code, not running; refused, so unchanged.
        assert!(matches!(unsafe { call_after(at + call, &other, ran, 7) }, Err(DetourError::OtherCode(_))));
        assert_eq!(f(1, 2.0, 3, 4.0, 5, 0), 54321.0);
        assert!(RAN.lock().unwrap().is_empty());

        // SAFETY: our code, not running.
        unsafe { call_after(at + call, &old, ran, 7) }.unwrap();
        assert_eq!(f(1, 2.0, 3, 4.0, 5, 0), 54321.0);
        assert_eq!(*RAN.lock().unwrap(), [(1, 7)]);
        // A call under way inside another: the inner one ends first.
        assert_eq!(f(1, 2.0, 3, 4.0, 5, at), 54321.0 + 54322.0);
        assert_eq!(*RAN.lock().unwrap(), [(1, 7), (2, 7), (1, 7)]);
    }
}
