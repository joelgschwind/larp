//! The title's zeroing loops on a processor without `clzero`.
//!
//! The title zeroes memory all through a frame with one loop, built for the
//! console's processor:
//!
//! ```text
//! top: clzero                  ; the 64-byte line of rax
//!      add  rax, 0x40
//!      cmp  rax, limit         ; any register
//!      jb   top
//! ```
//!
//! Intel's processors have no `clzero`. `crate::console_insn` does a loop in
//! one exception, but an exception is a way through the kernel and every
//! handler of the process, thousands of times what clearing a few lines
//! takes, and a frame has as many as it happens to have. So on such a
//! processor each loop is replaced, before the title runs, by a call of a
//! routine that leaves memory, registers and flags as the loop does.
//!
//! Only a loop that its function enters at its top is replaced: the function
//! is decoded from its start, the `clzero` must be an instruction of it, and
//! no branch may lead behind it into the loop. Every other `clzero` is left
//! to the exception.

use std::arch::x86_64::__cpuid;
use std::collections::BTreeMap;

use iced_x86::{Code, FlowControl, OpKind};
use memchr::memmem;

use crate::code::{Writable, Writing, rel32};
use crate::console_insn::zero_loop;
use crate::detour::{DetourError, reachable};
use crate::relocate::{decode, layout};

/// `clzero`, whose address is all of rax.
const CLZERO: [u8; 3] = [0x0F, 0x01, 0xFC];

/// Whether this processor has `clzero` (AMD's, since Zen).
pub(crate) fn host_has_clzero() -> bool {
    // Leaf 0x8000_0000 names the highest extended leaf.
    __cpuid(0x8000_0000).eax >= 0x8000_0008 && __cpuid(0x8000_0008).ebx & 1 != 0
}

/// What [`replace_loops`] did: the loops it replaced, and the `clzero`s it
/// left.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Replaced {
    pub(crate) loops: usize,
    pub(crate) left: usize,
}

/// Replaces the zeroing loops of the image at `base`.
///
/// # Safety
/// `base` is a mapped PE32+ image of which no code runs yet.
pub(crate) unsafe fn replace_loops(base: usize) -> Result<Replaced, DetourError> {
    let mut done = Replaced::default();
    // SAFETY: a mapped image, by contract.
    let Some(layout) = (unsafe { layout(base) }) else {
        return Ok(done);
    };
    let mut routines = BTreeMap::new();
    let writing = Writing::begin();
    for section in &layout.code {
        let start = base + section.start as usize;
        // SAFETY: a section of the mapped image.
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, section.len()) };
        let mut looked_until = 0;
        // Found first, written after: `code` is borrowed meanwhile.
        let mut loops = Vec::new();
        for at in memmem::find_iter(code, &CLZERO) {
            let at = section.start + at as u32;
            if at < looked_until {
                continue;
            }
            let Some(function) = layout.around(at) else {
                continue;
            };
            looked_until = function.end;
            // SAFETY: code of the mapped image.
            let (found, left) = unsafe { loops_of(base, function.start, function.end) };
            loops.extend(found);
            done.left += left;
        }
        for Loop { at, end, limit } in loops {
            let Some(routine) = routine(limit) else {
                done.left += 1;
                continue;
            };
            let to = match routines.get(&limit) {
                Some(&to) => to,
                None => {
                    // From the image's start, for every loop of it.
                    let to = reachable(&writing, base, routine)?;
                    routines.insert(limit, to);
                    to
                }
            };
            let displacement = rel32(at + 5, to).ok_or(DetourError::Reach(to))?;
            let mut call = vec![0x90; end - at];
            call[0] = 0xE8;
            call[1..5].copy_from_slice(&displacement.to_le_bytes());
            // SAFETY: a whole loop of code that does not run yet and is
            // entered at its top only.
            unsafe { Writable::new(&writing, at, call.len())?.write(&call) };
            done.loops += 1;
        }
    }
    Ok(done)
}

/// A loop that can be replaced: its address, the address after it, and the
/// number of its limit's register.
struct Loop {
    at: usize,
    end: usize,
    limit: usize,
}

/// The loops of the function `[begin, end)` (offsets in the image) that are
/// entered at their top only, and the number of its other `clzero`s.
///
/// # Safety
/// The range is mapped code of the image at `base`.
unsafe fn loops_of(base: usize, begin: u32, end: u32) -> (Vec<Loop>, usize) {
    let mut clzeros = Vec::new();
    let mut targets = Vec::new();
    // SAFETY: by contract.
    unsafe {
        decode(base, begin, end, |ins, _| {
            if ins.code() == Code::Clzeroq {
                clzeros.push(ins.ip() as usize);
            }
            if matches!(
                ins.flow_control(),
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
            ) && ins.op0_kind() == OpKind::NearBranch64
            {
                targets.push(ins.near_branch64() as usize);
            }
        })
    };
    let all = clzeros.len();
    let loops: Vec<Loop> = clzeros
        .into_iter()
        .filter_map(|at| {
            let rest = base + end as usize - at;
            // SAFETY: the rest of the function.
            let code = unsafe { std::slice::from_raw_parts(at as *const u8, rest) };
            let (limit, end) = zero_loop(code, at as u64)?;
            let end = end as usize;
            let inside = |&to: &usize| at < to && to < end;
            (!targets.iter().any(inside)).then_some(Loop { at, end, limit })
        })
        .collect();
    let left = all - loops.len();
    (loops, left)
}

/// The routine for a loop whose limit is in the register of this number.
fn routine(limit: usize) -> Option<usize> {
    let routine: unsafe extern "C" fn() = match limit {
        1 => larp_zero_to_rcx,
        2 => larp_zero_to_rdx,
        3 => larp_zero_to_rbx,
        5 => larp_zero_to_rbp,
        6 => larp_zero_to_rsi,
        7 => larp_zero_to_rdi,
        8 => larp_zero_to_r8,
        9 => larp_zero_to_r9,
        10 => larp_zero_to_r10,
        11 => larp_zero_to_r11,
        12 => larp_zero_to_r12,
        13 => larp_zero_to_r13,
        14 => larp_zero_to_r14,
        15 => larp_zero_to_r15,
        // rax is the loop's own, and the call moves rsp.
        _ => return None,
    };
    Some(routine as *const () as usize)
}

unsafe extern "C" {
    fn larp_zero_to_rcx();
    fn larp_zero_to_rdx();
    fn larp_zero_to_rbx();
    fn larp_zero_to_rbp();
    fn larp_zero_to_rsi();
    fn larp_zero_to_rdi();
    fn larp_zero_to_r8();
    fn larp_zero_to_r9();
    fn larp_zero_to_r10();
    fn larp_zero_to_r11();
    fn larp_zero_to_r12();
    fn larp_zero_to_r13();
    fn larp_zero_to_r14();
    fn larp_zero_to_r15();
}

// One routine for each limit register. In: rax and the limit, as at the
// loop's top. Out: rax and the flags as the loop's last `cmp` leaves them,
// every line the loop zeroes zeroed, every other register as it was.
//
// A write may fault (the GPU layer guards title memory with page protection)
// and is then made again: every store below can be, and `rep stosb` goes on
// where it was.
//
// No vector register is used: the title may have a whole ymm register in
// use, and giving one back would leave the processor in the state in which
// SSE code is slow. From 512 bytes on `rep stosb` is about as quick as vector
// stores; below, its start costs more than plain stores do.
std::arch::global_asm!(
    r"
    .macro larp_zero_line
        mov qword ptr [rax], 0
        mov qword ptr [rax + 8], 0
        mov qword ptr [rax + 16], 0
        mov qword ptr [rax + 24], 0
        mov qword ptr [rax + 32], 0
        mov qword ptr [rax + 40], 0
        mov qword ptr [rax + 48], 0
        mov qword ptr [rax + 56], 0
    .endm

    .macro larp_zero_to limit
        .globl larp_zero_to_\limit
        .def larp_zero_to_\limit; .scl 2; .type 32; .endef
        .p2align 5
    larp_zero_to_\limit:
        test al, 63
        jnz 4f
        sub \limit, rax
        cmp \limit, 512
        lea \limit, [\limit + rax]
        jge larp_zero_far_to_\limit
    2:
        larp_zero_line
        add rax, 64
        cmp rax, \limit
        jb 2b
        ret
        // rax inside a line: the line is rax's, the steps are from rax.
    4:
        push rax
        and rax, -64
        larp_zero_line
        pop rax
        add rax, 64
        cmp rax, \limit
        jb 4b
        ret

        .def larp_zero_far_to_\limit; .scl 3; .type 32; .endef
        .seh_proc larp_zero_far_to_\limit
    larp_zero_far_to_\limit:
        push rdi
        .seh_pushreg rdi
        push rcx
        .seh_stackalloc 8
        .seh_endprologue
        mov rcx, \limit
        sub rcx, rax
        add rcx, 63
        and rcx, -64
        mov rdi, rax
        xor eax, eax
        rep stosb
        mov rax, rdi
        pop rcx
        pop rdi
        cmp rax, \limit
        ret
        .seh_endproc
    .endm

    larp_zero_to rcx
    larp_zero_to rdx
    larp_zero_to rbx
    larp_zero_to rbp
    larp_zero_to rsi
    larp_zero_to rdi
    larp_zero_to r8
    larp_zero_to r9
    larp_zero_to r10
    larp_zero_to r11
    larp_zero_to r12
    larp_zero_to r13
    larp_zero_to r14
    larp_zero_to r15
    "
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::POOL;

    /// The loop, its limit in register `limit`.
    fn zeroing(limit: u8) -> [u8; 12] {
        let (rex, modrm) = (0x48 | (limit >> 3) << 2, 0xC0 | (limit & 7) << 3);
        [
            0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, rex, 0x39, modrm, 0x72, 0xF4,
        ]
    }

    /// A mapped image of ours with these functions, 64 bytes or less each,
    /// and the functions' addresses. Those marked are in its function table.
    fn image(functions: &[(&[u8], bool)]) -> (usize, Vec<usize>) {
        const CODE: usize = 0x1000;
        const TABLE: usize = 0x400;
        let mut b = vec![0xCC; CODE + functions.len() * 64];
        b[..CODE].fill(0);
        let mut put = |at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
        put(0, b"MZ");
        put(0x3C, &0x80u32.to_le_bytes());
        put(0x80, b"PE\0\0");
        put(0x86, &1u16.to_le_bytes()); // sections
        put(0x94, &240u16.to_le_bytes()); // optional header's size
        put(0x98, &0x20Bu16.to_le_bytes());
        let section = 0x98 + 240;
        put(section + 8, &(functions.len() as u32 * 64).to_le_bytes());
        put(section + 12, &(CODE as u32).to_le_bytes());
        put(section + 36, &0x6000_0020u32.to_le_bytes());
        let mut entries = 0;
        for (i, (code, listed)) in functions.iter().enumerate() {
            let begin = CODE + i * 64;
            put(begin, code);
            if *listed {
                put(TABLE + 12 * entries, &(begin as u32).to_le_bytes());
                put(
                    TABLE + 12 * entries + 4,
                    &((begin + code.len()) as u32).to_le_bytes(),
                );
                entries += 1;
            }
        }
        put(0x98 + 112 + 24, &(TABLE as u32).to_le_bytes());
        put(0x98 + 116 + 24, &(12 * entries as u32).to_le_bytes());
        let base = POOL.place(image as *const () as usize, &b).unwrap();
        (
            base,
            (0..functions.len()).map(|i| base + CODE + i * 64).collect(),
        )
    }

    /// `f(rcx = start, rdx = limit, r8 = out)`: the loop with its limit in
    /// register `limit`, then rax, the limit, rcx, rdi and the flags in out.
    fn probe(limit: u8) -> Vec<u8> {
        let push = |r: u8| [0x40 | r >> 3, 0x50 | r & 7];
        let pop = |r: u8| [0x40 | r >> 3, 0x58 | r & 7];
        let mut c = Vec::new();
        c.extend(push(limit));
        c.extend(push(8));
        c.extend([0x48, 0x89, 0xC8]); // mov rax, rcx
        c.extend([0x48 | limit >> 3, 0x89, 0xD0 | limit & 7]); // mov limit, rdx
        c.extend(zeroing(limit));
        c.push(0x9C); // pushfq
        for r in [7, 1, limit, 0] {
            c.extend(push(r));
        }
        c.extend([0x48, 0x8B, 0x4C, 0x24, 0x28]); // mov rcx, [rsp + 0x28]: out
        for at in 0..5u8 {
            c.extend([0x8F, 0x41, at * 8]); // pop [rcx + 8 * at]
        }
        c.extend(pop(8));
        c.extend(pop(limit));
        c.push(0xC3);
        c
    }

    type Probe = extern "system" fn(u64, u64, *mut [u64; 5]);

    #[test]
    fn a_replaced_loop_leaves_what_the_loop_leaves() {
        const ARITHMETIC: u64 = 0x8D5;
        let limits: Vec<u8> = (1..16).filter(|&r| r != 4).collect();
        let probes: Vec<Vec<u8>> = limits.iter().map(|&r| probe(r)).collect();
        let functions: Vec<(&[u8], bool)> = probes.iter().map(|p| (&p[..], true)).collect();
        let (base, at) = image(&functions);
        // SAFETY: the image above, not running.
        let done = unsafe { replace_loops(base) }.unwrap();
        assert_eq!(
            done,
            Replaced {
                loops: limits.len(),
                left: 0
            }
        );

        #[repr(align(64))]
        struct Memory([u8; 8192]);
        let mut memory = Box::new(Memory([0; 8192]));
        let first = memory.0.as_ptr() as u64;
        // From a line's start and from inside one; to before the start,
        // to a line's end and past it, each side of the two ways' border.
        for (&limit, &at) in limits.iter().zip(&at) {
            // SAFETY: the probe, its loop replaced.
            let f: Probe = unsafe { std::mem::transmute(at) };
            for start in [128u64, 136, 191] {
                for span in [
                    -70i64, 0, 1, 63, 64, 65, 447, 448, 511, 512, 513, 576, 4095, 4096,
                ] {
                    let end = start.wrapping_add_signed(span);
                    memory.0.fill(0xFF);
                    let mut expected = memory.0;
                    let mut rax = start;
                    let last = loop {
                        let line = (rax & !63) as usize;
                        expected[line..line + 64].fill(0);
                        rax += 64;
                        if rax >= end {
                            break rax;
                        }
                    };
                    let mut out = [0; 5];
                    f(first + start, first.wrapping_add(end), &mut out);
                    let case = format!("limit in {limit}, {start} for {span}");
                    assert!(memory.0 == expected, "{case}");
                    let (rax, bound) = (first + last, first + end);
                    let rcx = if limit == 1 { bound } else { first + start };
                    assert_eq!(out[..3], [rax, bound, rcx], "{case}");
                    assert!(limit != 7 || out[3] == bound, "{case}");
                    let flags = u64::from(crate::console_insn::cmp_flags(rax, bound));
                    assert_eq!(out[4] & ARITHMETIC, flags, "{case}");
                }
            }
        }
    }

    #[test]
    fn only_a_loop_entered_at_its_top_is_replaced() {
        let plain = [&zeroing(2)[..], &[0xC3]].concat();
        // Entered at the comparison, as a `while` loop may be built.
        let rotated = [&[0xEB, 0x07][..], &zeroing(2), &[0xC3]].concat();
        // Entered at its top by a branch over something else.
        let skipped_to = [&[0x74, 0x01, 0x90][..], &zeroing(2), &[0xC3]].concat();
        let alone = [0x0F, 0x01, 0xFC, 0xC3];
        // The loop's bytes inside an immediate: no instruction.
        let number = [&[0x48, 0xB8][..], &zeroing(2)[..8], &[0xC3]].concat();
        let (base, at) = image(&[
            (&plain, true),
            (&rotated, true),
            (&skipped_to, true),
            (&alone, true),
            (&number, true),
            (&plain, false),
        ]);
        let bytes = |i: usize, len: usize| {
            // SAFETY: a function of the image above.
            unsafe { std::slice::from_raw_parts(at[i] as *const u8, len) }.to_vec()
        };
        // SAFETY: the image above, not running.
        let done = unsafe { replace_loops(base) }.unwrap();
        assert_eq!(done, Replaced { loops: 3, left: 2 });
        for (i, start, code) in [(0, 0, &plain), (2, 3, &skipped_to), (5, 0, &plain)] {
            let now = bytes(i, code.len());
            assert_eq!(now[start], 0xE8);
            assert_eq!(now[start + 5..start + 12], [0x90; 7]);
            assert_eq!((&now[..start], now[start + 12]), (&code[..start], 0xC3));
        }
        assert_eq!(bytes(1, rotated.len()), rotated);
        assert_eq!(bytes(3, alone.len()), alone);
        assert_eq!(bytes(4, number.len()), number);
        // A second time there is nothing to do.
        // SAFETY: as above.
        assert_eq!(
            unsafe { replace_loops(base) }.unwrap(),
            Replaced { loops: 0, left: 2 }
        );
    }
}
