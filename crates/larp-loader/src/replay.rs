//! A title function run again for threads the title was not built for.
//!
//! The title keeps a copy of its render state per recording thread ("slot")
//! and its state setters have two ways through them: on a recording thread
//! (a flag byte in the thread's TLS block is 1) a setter changes that
//! thread's slot, found by an index byte beside the flag; on any other
//! thread it changes every slot, with code written out for the slots the
//! build has. Slots added behind the title's back are reached by the first
//! way and not by the second.
//!
//! So each such function is detoured to a thunk. On a recording thread the
//! thunk is a jump to the function. Elsewhere it first calls the function
//! once for every added slot with the thread's TLS bytes saying "recording
//! thread, that slot", so the function does for the added slot what it is
//! about to do for the title's own, by its own code; then, with the bytes
//! as they were, it calls it as the title did, last, so that what the
//! function leaves in the calling thread's own state is what the title
//! leaves there. Functions the function calls meanwhile see the same bytes
//! and follow. A detoured function entered while another one's call is
//! under way on the thread (flag 0) is not run again by itself: the outer
//! one's added runs went through it, once per slot.
//!
//! Some setters store to the calling thread's slot only and mark every
//! slot dirty. Those are not run again: the thunk sets their dirty bits in
//! the added slots' words after the call.
//!
//! What must hold of a function for this to be the same as a longer loop in
//! it is the caller's to know: that it does nothing else that a repeat with
//! the same arguments would change.
//!
//! The thunk passes on rcx, rdx, r8, r9, r10, xmm0 to xmm3 and eight
//! stack arguments, afresh for each run, and returns the last run's rax and
//! xmm0.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use iced_x86::{Decoder, DecoderOptions, FlowControl};

use crate::code::{self, Load, POOL};
use crate::detour::{DetourError, detour};

/// The most slots that can be added.
pub const MAX_ADDED: usize = 16;

/// Where the thread's TLS array holds the title's block (the index by 8),
/// and the offsets in the block of the flag and the index bytes.
static TLS_SLOT: AtomicUsize = AtomicUsize::new(0);
static FLAG_AT: AtomicUsize = AtomicUsize::new(0);
static INDEX_AT: AtomicUsize = AtomicUsize::new(0);
/// The index byte of each added slot's thread, and how many there are.
static ADDED: [AtomicU8; MAX_ADDED] = [const { AtomicU8::new(0) }; MAX_ADDED];
static ADDED_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Calls that were run again (diagnostics).
static REPLAYED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Detoured functions under way on this thread with the flag 0, and the
    /// index byte the thread had before its first added run.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// The number of added slots captured by the outermost `begin`.
    static ADDED_SNAPSHOT: Cell<usize> = const { Cell::new(0) };
    static INDEX_WAS: Cell<u8> = const { Cell::new(0) };
    /// The thread's two bytes are an added slot's now.
    static FAKED: Cell<bool> = const { Cell::new(false) };
}

/// Where the three rows of the slots' dirty words are (a word per slot).
static DIRTY_ROWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// A detoured function: what runs it as it was. The thunk reads this at +0.
#[repr(C)]
struct Entry {
    original: AtomicUsize,
    /// Not 0: the function is not run again; these bits are set in the
    /// added slots' dirty words after it instead (off a recording thread it
    /// stores to the first slot only and marks every slot).
    dirty: u32,
}

/// The calling thread's block of the title's static TLS.
fn block() -> usize {
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    // SAFETY: the array has a slot for every TLS index of the process.
    unsafe { ((array + TLS_SLOT.load(Ordering::Relaxed)) as *const usize).read() }
}

/// Called by the thunk with the flag 0, before the function's first run:
/// how many more runs follow it.
extern "C" fn begin(entry: *const Entry) -> u32 {
    // SAFETY: an entry of `replay_install`, never freed.
    if unsafe { (*entry).dirty } != 0 {
        // Not a call under way in the sense of the others: what it calls
        // is run again as if called by itself.
        return 0;
    }
    let depth = DEPTH.get();
    DEPTH.set(depth + 1);
    if depth > 0 {
        return 0;
    }
    snapshot_added_count() as u32
}

fn snapshot_added_count() -> usize {
    let count = ADDED_COUNT.load(Ordering::Acquire);
    ADDED_SNAPSHOT.with(|snapshot| snapshot.set(count));
    count
}

fn replay_slot(left: u32) -> Option<usize> {
    ADDED_SNAPSHOT.with(|snapshot| snapshot.get().checked_sub(left as usize))
}

/// Before each added run (`left` of them still to make, this one counted):
/// the thread's bytes say it records for that slot.
extern "C" fn pass(_entry: *const Entry, left: u32) {
    let Some(slot) = replay_slot(left) else {
        return;
    };
    let block = block();
    // SAFETY: the title's TLS block of this thread, which a thread running
    // title code has, at the offsets of the title's two bytes.
    unsafe {
        let index = (block + INDEX_AT.load(Ordering::Relaxed)) as *mut u8;
        if slot == 0 {
            INDEX_WAS.set(index.read());
            FAKED.set(true);
            REPLAYED.fetch_add(1, Ordering::Relaxed);
        }
        index.write(ADDED[slot].load(Ordering::Relaxed));
        ((block + FLAG_AT.load(Ordering::Relaxed)) as *mut u8).write(1);
    }
}

/// After the added runs, before the function runs as the title called it
/// (last, so what it leaves in the calling thread's own state is what the
/// title left there): the thread's two bytes as they were.
extern "C" fn restore(_entry: *const Entry) {
    if !FAKED.replace(false) {
        return;
    }
    let block = block();
    // SAFETY: as in `pass`.
    unsafe {
        ((block + INDEX_AT.load(Ordering::Relaxed)) as *mut u8).write(INDEX_WAS.get());
        ((block + FLAG_AT.load(Ordering::Relaxed)) as *mut u8).write(0);
    }
}

extern "C" fn end(entry: *const Entry) {
    // SAFETY: an entry of `replay_install`, never freed.
    let dirty = unsafe { (*entry).dirty };
    if dirty == 0 {
        let depth = DEPTH.get() - 1;
        DEPTH.set(depth);
        if depth == 0 {
            ADDED_SNAPSHOT.with(|snapshot| snapshot.set(0));
        }
        return;
    }
    for added in &ADDED[..ADDED_COUNT.load(Ordering::Acquire)] {
        let slot = added.load(Ordering::Relaxed) as usize + 1;
        for row in &DIRTY_ROWS {
            // SAFETY: a dirty word of an added slot, in memory the caller
            // of `replay_dirty` keeps for good; its thread clears bits in
            // it meanwhile.
            unsafe { (*((row.load(Ordering::Relaxed) + slot * 4) as *const std::sync::atomic::AtomicU32)).fetch_or(dirty, Ordering::Relaxed) };
        }
    }
}

/// One run of the function at [rbx] with the arguments the thunk saved: the
/// stack's word by word, which for eight of them is quicker than `rep movsq`.
macro_rules! run {
    () => {
        "
        mov rax, [rbp + 0x30]
        mov r11, [rbp + 0x38]
        mov [rsp + 0x20], rax
        mov [rsp + 0x28], r11
        mov rax, [rbp + 0x40]
        mov r11, [rbp + 0x48]
        mov [rsp + 0x30], rax
        mov [rsp + 0x38], r11
        mov rax, [rbp + 0x50]
        mov r11, [rbp + 0x58]
        mov [rsp + 0x40], rax
        mov [rsp + 0x48], r11
        mov rax, [rbp + 0x60]
        mov r11, [rbp + 0x68]
        mov [rsp + 0x50], rax
        mov [rsp + 0x58], r11
        mov rcx, [rsp + 0x80]
        mov rdx, [rsp + 0x88]
        mov r8, [rsp + 0x90]
        mov r9, [rsp + 0x98]
        mov r10, [rsp + 0xA0]
        movaps xmm0, [rsp + 0xB0]
        movaps xmm1, [rsp + 0xC0]
        movaps xmm2, [rsp + 0xD0]
        movaps xmm3, [rsp + 0xE0]
        call qword ptr [rbx]
        "
    };
}

// In: r11 = the function's `Entry`; everything else as the function's
// caller left it. rax and r11 carry nothing between functions in the
// title's calling convention.
std::arch::global_asm!(
    concat!(
        "
        .globl larp_replay_thunk
        .def larp_replay_thunk; .scl 2; .type 32; .endef
        .seh_proc larp_replay_thunk
    larp_replay_thunk:
        mov rax, gs:[0x58]
        test rax, rax
        jz 5f
        add rax, [rip + {tls_slot}]
        mov rax, [rax]
        test rax, rax
        jz 5f
        add rax, [rip + {flag_at}]
        cmp byte ptr [rax], 0
        je 2f
    5:
        jmp qword ptr [r11]
    2:
        push rbp
        .seh_pushreg rbp
        mov rbp, rsp
        .seh_setframe rbp, 0
        push rbx
        .seh_pushreg rbx
        push r12
        .seh_pushreg r12
        sub rsp, 0x100
        .seh_stackalloc 0x100
        .seh_endprologue
        mov [rsp + 0x80], rcx
        mov [rsp + 0x88], rdx
        mov [rsp + 0x90], r8
        mov [rsp + 0x98], r9
        mov [rsp + 0xA0], r10
        movaps [rsp + 0xB0], xmm0
        movaps [rsp + 0xC0], xmm1
        movaps [rsp + 0xD0], xmm2
        movaps [rsp + 0xE0], xmm3
        mov rbx, r11
        mov rcx, rbx
        call {begin}
        mov r12d, eax
    3:
        test r12d, r12d
        jz 4f
        mov rcx, rbx
        mov edx, r12d
        call {pass}
        ",
        run!(),
        "
        dec r12d
        jmp 3b
    4:
        mov rcx, rbx
        call {restore}
        ",
        run!(),
        "
        mov [rsp + 0xA8], rax
        movaps [rsp + 0xF0], xmm0
        mov rcx, rbx
        call {end}
        mov rax, [rsp + 0xA8]
        movaps xmm0, [rsp + 0xF0]
        add rsp, 0x100
        pop r12
        pop rbx
        pop rbp
        ret
        .seh_endproc
        "
    ),
    tls_slot = sym TLS_SLOT,
    flag_at = sym FLAG_AT,
    begin = sym begin,
    pass = sym pass,
    restore = sym restore,
    end = sym end,
);

unsafe extern "C" {
    fn larp_replay_thunk();
}

/// The first whole instructions of the function at `target`, five bytes or
/// more, with the offsets of the 32-bit fields that are relative to the
/// instruction's end (RIP-relative operands, direct calls): what a detour
/// displaces. `None` if they hold a branch, or if code of the function up
/// to `end` branches into them.
///
/// # Safety
/// `[target, end)` is mapped code that starts at an instruction.
unsafe fn displaced(target: usize, end: usize) -> Option<(Vec<u8>, Vec<usize>)> {
    // SAFETY: by contract.
    let code = unsafe { std::slice::from_raw_parts(target as *const u8, end - target) };
    let mut decoder = Decoder::with_ip(64, code, target as u64, DecoderOptions::NONE);
    let mut len = 0;
    let mut relative = Vec::new();
    while len < 5 {
        let ins = decoder.decode();
        if ins.is_invalid() {
            return None;
        }
        let offsets = decoder.get_constant_offsets(&ins);
        match ins.flow_control() {
            FlowControl::Next => {
                if ins.is_ip_rel_memory_operand() {
                    if offsets.displacement_size() != 4 {
                        return None;
                    }
                    relative.push(len + offsets.displacement_offset());
                }
            }
            // `call rel32`: its field is aimed like a RIP-relative one.
            FlowControl::Call if ins.len() == 5 && code[len] == 0xE8 => relative.push(len + 1),
            _ => return None,
        }
        len += ins.len();
    }
    while decoder.can_decode() {
        let ins = decoder.decode();
        if ins.is_invalid() {
            break;
        }
        if matches!(ins.flow_control(), FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch) {
            let to = ins.near_branch_target() as usize;
            if to > target && to < target + len {
                return None;
            }
        }
    }
    Some((code[..len].to_vec(), relative))
}

/// [`detour`] with the displaced instructions found by decoding the function
/// `[target, end)`: refused if its first five bytes hold a branch or are
/// branched into.
///
/// # Safety
/// As [`detour`]; `[target, end)` is a whole function of mapped code.
pub unsafe fn detour_found(target: usize, end: usize, hook: usize, original: &AtomicUsize) -> Result<(), DetourError> {
    // SAFETY: by contract.
    unsafe {
        match displaced(target, end) {
            Some((bytes, relative)) => detour(target, &bytes, &relative, hook, original),
            None => Err(DetourError::OtherCode(target)),
        }
    }
}

/// Says which TLS bytes the thunk and its helpers read: the title's TLS
/// index, and the offsets of the flag and the index bytes in its block.
pub fn replay_bytes(tls_index: u32, flag_at: usize, index_at: usize) {
    TLS_SLOT.store(tls_index as usize * 8, Ordering::Relaxed);
    FLAG_AT.store(flag_at, Ordering::Relaxed);
    INDEX_AT.store(index_at, Ordering::Relaxed);
}

/// The index bytes of the added slots' threads: from now on a detoured
/// function called off the recording threads runs once more for each.
pub fn replay_for(index_bytes: &[u8]) {
    let count = index_bytes.len().min(MAX_ADDED);
    for (slot, &byte) in ADDED.iter().zip(&index_bytes[..count]) {
        slot.store(byte, Ordering::Relaxed);
    }
    ADDED_COUNT.store(count, Ordering::Release);
}

/// Says where the three rows of the slots' dirty words are.
pub fn replay_dirty(rows: [usize; 3]) {
    for (to, row) in DIRTY_ROWS.iter().zip(rows) {
        to.store(row, Ordering::Relaxed);
    }
}

/// Calls run again since the process started.
pub fn replayed() -> usize {
    REPLAYED.load(Ordering::Relaxed)
}

/// Detours each function of `functions` (its start, its end, and the dirty
/// bits it sets in the added slots instead of running again, or 0) to the
/// replay thunk. Returns the ones that could not be detoured, with why.
/// [`replay_bytes`] is called first.
///
/// # Safety
/// Each range is a whole function of mapped title code; no title code runs
/// yet.
pub unsafe fn replay_install(functions: &[(usize, usize, u32)]) -> Vec<(usize, DetourError)> {
    let place = |target: usize, end: usize, dirty: u32| {
        let entry: &'static Entry = Box::leak(Box::new(Entry { original: AtomicUsize::new(0), dirty }));
        let stub = code::jump_with(Load::R11, std::ptr::from_ref(entry) as usize, larp_replay_thunk as *const () as usize);
        // SAFETY: a whole function of mapped code, by contract.
        unsafe { detour_found(target, end, POOL.place(target, &stub)?, &entry.original) }
    };
    functions.iter().filter_map(|&(target, end, dirty)| place(target, end, dirty).err().map(|e| (target, e))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Held by a test that sets the number of added slots.
    static COUNT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn replay_passes_use_the_count_captured_by_begin() {
        let _alone = COUNT.lock().unwrap_or_else(|e| e.into_inner());
        let previous_count = ADDED_COUNT.swap(2, Ordering::Relaxed);
        let previous_snapshot = ADDED_SNAPSHOT.with(|snapshot| snapshot.replace(0));

        let captured = snapshot_added_count();
        ADDED_COUNT.store(4, Ordering::Relaxed);
        let slots = [
            replay_slot(2),
            replay_slot(1),
            replay_slot(0),
            replay_slot(3),
        ];

        ADDED_SNAPSHOT.with(|snapshot| snapshot.set(previous_snapshot));
        ADDED_COUNT.store(previous_count, Ordering::Relaxed);

        assert_eq!(captured, 2);
        assert_eq!(slots, [Some(0), Some(1), Some(2), None]);
    }

    thread_local! {
        /// The flag and the index byte, in our own image's TLS block here.
        static BYTES: Cell<[u8; 2]> = const { Cell::new([0, 9]) };
        /// The bytes, and the arguments but the first, of every run.
        static RUNS: std::cell::RefCell<Vec<([u8; 2], [f64; 7])>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Arguments in registers of both kinds and on the stack; spoils its
    /// own stack arguments, so each run must get them afresh.
    extern "C" fn setter(a: u64, b: f64, c: u64, d: f64, e: u64, mut f: f64, g: u64, h: u64) -> f64 {
        RUNS.with_borrow_mut(|runs| runs.push((BYTES.get(), [b, c as f64, d, e as f64, f, g as f64, h as f64])));
        std::hint::black_box(&mut f);
        f = 0.0;
        std::hint::black_box(&mut f);
        a as f64 + RUNS.with_borrow(Vec::len) as f64
    }

    /// The whole thunk: off a recording thread the function runs once for
    /// each added slot, then as called; on one, only as called. One test,
    /// since the slots are the process's.
    #[test]
    fn a_detoured_function_runs_for_the_added_slots_and_then_as_called() {
        let _alone = COUNT.lock().unwrap_or_else(|e| e.into_inner());
        // Our own image's TLS index, and where in its block the bytes are.
        let index = crate::threads::own_tls_index();
        replay_bytes(index, 0, 0);
        let at = BYTES.with(|bytes| bytes.as_ptr() as usize).checked_sub(block()).expect("in our image's block");
        replay_bytes(index, at, at + 1);
        replay_for(&[5, 6, 7]);

        // push rbx; sub rsp, 0x40; the four stack arguments passed on;
        // call [rip + setter]; add rsp, 0x40; pop rbx; ret
        let mut code = vec![0x53, 0x48, 0x83, 0xEC, 0x40];
        for i in 0..4u8 {
            code.extend([0x48, 0x8B, 0x84, 0x24, 0x70 + 8 * i, 0, 0, 0, 0x48, 0x89, 0x44, 0x24, 0x20 + 8 * i]);
        }
        code.extend([0xFF, 0x15, 6, 0, 0, 0, 0x48, 0x83, 0xC4, 0x40, 0x5B, 0xC3]);
        let end = code.len();
        code.extend((setter as *const () as u64).to_le_bytes());
        let make = || POOL.place(setter as *const () as usize, &code).unwrap();
        let (again, marks) = (make(), make());
        // SAFETY: the two functions above, not running.
        assert!(unsafe { replay_install(&[(again, again + end, 0), (marks, marks + end, 0x40)]) }.is_empty());
        // SAFETY: they pass their arguments on to `setter`.
        let [again, marks]: [extern "C" fn(u64, f64, u64, f64, u64, f64, u64, u64) -> f64; 2] = unsafe { std::mem::transmute([again, marks]) };
        let rest = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        assert_eq!(again(100, 2.0, 3, 4.0, 5, 6.0, 7, 8), 104.0);
        assert_eq!(RUNS.take(), [([1, 5], rest), ([1, 6], rest), ([1, 7], rest), ([0, 9], rest)]);
        assert_eq!((BYTES.get(), DEPTH.get()), ([0, 9], 0));

        BYTES.set([1, 2]);
        assert_eq!(again(100, 2.0, 3, 4.0, 5, 6.0, 7, 8), 101.0);
        assert_eq!(RUNS.take(), [([1, 2], rest)]);
        BYTES.set([0, 9]);

        // One that marks: run once, its bits set in the added slots' words.
        let words: [[std::sync::atomic::AtomicU32; 10]; 3] = Default::default();
        replay_dirty(std::array::from_fn(|row| words[row].as_ptr() as usize));
        assert_eq!(marks(100, 2.0, 3, 4.0, 5, 6.0, 7, 8), 101.0);
        assert_eq!(RUNS.take(), [([0, 9], rest)]);
        for row in &words {
            let set: Vec<u32> = row.iter().map(|word| word.load(Ordering::Relaxed)).collect();
            assert_eq!(set, [0, 0, 0, 0, 0, 0, 0x40, 0x40, 0x40, 0]);
        }
        replay_for(&[]);
    }
}
