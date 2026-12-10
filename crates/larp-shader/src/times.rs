//! Only on the branch `measure/shader-times`: where a translation's time goes.

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// The change of `fix/shader-loop-exchange`, on or off.
pub static LOOP_FIX: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct State {
    /// Steps under way: name, start, time spent in steps inside.
    stack: Vec<(&'static str, Instant, u64)>,
    /// Name, times it ran, its own time in ns.
    done: Vec<(&'static str, u64, u64)>,
    form: Option<u32>,
}

thread_local!(static STATE: RefCell<State> = RefCell::default());

pub struct Step;

#[inline]
pub fn at(name: &'static str) -> Step {
    STATE.with_borrow_mut(|s| s.stack.push((name, Instant::now(), 0)));
    Step
}

impl Drop for Step {
    fn drop(&mut self) {
        STATE.with_borrow_mut(|s| {
            let Some((name, start, inside)) = s.stack.pop() else { return };
            let all = start.elapsed().as_nanos() as u64;
            if let Some(outer) = s.stack.last_mut() {
                outer.2 += all;
            }
            add(&mut s.done, name, 1, all.saturating_sub(inside));
        });
    }
}

fn add(done: &mut Vec<(&'static str, u64, u64)>, name: &'static str, n: u64, ns: u64) {
    match done.iter_mut().find(|d| d.0 == name) {
        Some(d) => (d.1, d.2) = (d.1 + n, d.2 + ns),
        None => done.push((name, n, ns)),
    }
}

/// Adds to a plain count.
pub fn count(name: &'static str, n: usize) {
    STATE.with_borrow_mut(|s| add(&mut s.done, name, n as u64, 0));
}

/// The place in `emit_forms` that gave the program's form.
pub fn form(line: u32) {
    STATE.with_borrow_mut(|s| s.form = Some(line));
}

/// What this thread noted since the last call.
pub fn take() -> (Vec<(&'static str, u64, u64)>, Option<u32>) {
    STATE.with_borrow_mut(|s| (std::mem::take(&mut s.done), s.form.take()))
}
