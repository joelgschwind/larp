//! Runs a translated compute program as a host GPU may.
//!
//! The waves of a thread group run one after the other from barrier to barrier,
//! first to last or last to first: nothing orders them in between, so a program
//! must give the same either way. Lane `l` of wave `w` is thread `w * lanes + l`,
//! which every host does and D3D does not promise.
//!
//! One wave runs in step. Where its lanes part they run one way after the
//! other, and go on together where the ways meet again (the branch's
//! immediate postdominator), as a GPU does.
//!
//! One thing is taken for granted that DXIL does not promise: an early `ret`
//! (a translated loop that reaches its limit leaves by one) takes its lanes out
//! of the wave and does not keep the others from meeting where they would
//! without it. Under a driver that went by postdominators alone, cross-lane
//! operations behind a loop inside a branch would see a part of the wave.
//!
//! A result LLVM or DXIL leaves
//! undefined (a shift by the width or more, a division by zero, `undef`) is [`None`], and so is whatever is made of it: a program that
//! stores one relies on what no driver owes it.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Condvar, Mutex, MutexGuard};

use crate::dxil::{Constant, End, Inst, Module, Op, Type};

/// A value's parts (a struct has up to five), each `None` if undefined.
type Value = [Option<u64>; 5];
const NOTHING: Value = [None; 5];

fn one(bits: Option<u64>) -> Value {
    let mut v = NOTHING;
    v[0] = bits;
    v
}

/// What the program is bound to, and the choices D3D leaves a host.
#[derive(Clone, Copy)]
pub struct Host {
    /// The user-data buffer (`b0`), its first dwords.
    pub user_data: [u32; 8],
    /// The lanes of a wave.
    pub lanes: usize,
    /// Whether f32 arithmetic takes and gives denormals as zeros.
    pub flush: bool,
    /// Whether the last wave runs first.
    pub last_first: bool,
}

/// What the waves share.
struct Group {
    /// The raw buffer every view names.
    memory: Vec<Option<u32>>,
    /// The thread group's variables.
    globals: Vec<Vec<Option<u32>>>,
    /// The wave that runs, by its place in the order.
    turn: usize,
    state: Vec<State>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Runs,
    AtBarrier,
    Done,
}

struct Shared {
    group: Mutex<Group>,
    turns: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Group> {
        self.group.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits for the wave's turn.
    fn wait(&self, wave: usize) {
        let mut group = self.lock();
        while group.turn != wave {
            group = self.turns.wait(group).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The wave stops here: the next one's turn. An error if it waits for
    /// waves that are done.
    fn stop(&self, wave: usize, at: State) -> Result<(), String> {
        let mut group = self.lock();
        group.state[wave] = at;
        if !group.state.contains(&State::Runs) {
            let stuck =
                group.state.contains(&State::Done) && group.state.contains(&State::AtBarrier);
            for state in group.state.iter_mut().filter(|s| **s == State::AtBarrier) {
                *state = State::Runs;
            }
            if stuck {
                group.turn = group
                    .state
                    .iter()
                    .position(|s| *s == State::Runs)
                    .unwrap_or(0);
                self.turns.notify_all();
                return Err("a barrier not every wave comes to".into());
            }
        }
        group.turn = group
            .state
            .iter()
            .position(|s| *s == State::Runs)
            .unwrap_or(0);
        self.turns.notify_all();
        Ok(())
    }
}

/// The heap slot the view table names.
const VIEW: u64 = 3;

#[derive(Clone, Copy)]
enum Handle {
    UserData,
    ViewTable,
    ViewShifts,
    View,
}

struct Run<'a> {
    m: &'a Module,
    host: Host,
    shared: &'a Shared,
    /// The wave's place in the order they run in, and its first thread.
    wave: usize,
    first: usize,
    lanes: usize,
    values: Vec<Vec<Value>>,
    /// The block each lane came from.
    from: Vec<usize>,
    /// The block at which a block's ways meet again; `blocks.len()`: only at
    /// the end.
    meet: &'a [usize],
    steps: usize,
}

/// Runs the program for one thread group of `threads` on `memory`, and gives
/// back what it leaves there. An error is what no driver owes it: a branch on
/// an undefined value, a loop without end, a barrier some waves miss.
pub fn run(
    m: &Module,
    host: Host,
    threads: usize,
    memory: Vec<Option<u32>>,
) -> Result<Vec<Option<u32>>, String> {
    let waves = threads / host.lanes;
    let globals = m.globals.iter().map(|g| match g.init {
        Some(init) => match &m.constants[init - m.first_constant].1 {
            Constant::Aggregate(parts) => parts
                .iter()
                .map(|&p| constant(m, p)[0].map(|x| x as u32))
                .collect(),
            _ => panic!("a constant table"),
        },
        None => vec![None; g.len],
    });
    let shared = Shared {
        group: Mutex::new(Group {
            memory,
            globals: globals.collect(),
            turn: 0,
            state: vec![State::Runs; waves],
        }),
        turns: Condvar::new(),
    };
    let meet = meets(m);
    let wave = &|wave: usize| {
        shared.wait(wave);
        let place = if host.last_first {
            waves - 1 - wave
        } else {
            wave
        };
        let lanes = host.lanes;
        let mut values = vec![vec![NOTHING; lanes]; m.value_types.len()];
        for id in m.first_constant..m.first_constant + m.constants.len() {
            values[id] = vec![constant(m, id); lanes];
        }
        for global in 0..m.globals.len() {
            values[global] = vec![one(Some((global as u64) << 32)); lanes];
        }
        let from = vec![usize::MAX; lanes];
        let first = place * lanes;
        let mut run = Run {
            m,
            host,
            shared: &shared,
            wave,
            first,
            lanes,
            values,
            from,
            meet: &meet,
            steps: 0,
        };
        // A panic must not leave the other waves waiting for their turn.
        let ran = catch_unwind(AssertUnwindSafe(|| {
            run.go(0, &mut vec![true; lanes], m.blocks.len())
        }));
        let stopped = shared.stop(wave, State::Done);
        ran.unwrap_or_else(|panic| resume_unwind(panic))
            .and(stopped)
    };
    if waves == 1 {
        wave(0)?;
    } else {
        std::thread::scope(|s| {
            let all: Vec<_> = (0..waves).map(|w| s.spawn(move || wave(w))).collect();
            let all: Vec<_> = all.into_iter().map(|w| w.join().expect("a wave")).collect();
            all.into_iter().collect::<Result<(), String>>()
        })?;
    }
    Ok(shared
        .group
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .memory)
}

fn constant(m: &Module, id: usize) -> Value {
    match &m.constants[id - m.first_constant].1 {
        Constant::Bits(b) => one(Some(*b)),
        Constant::Undefined => NOTHING,
        Constant::Aggregate(parts) => {
            let mut v = NOTHING;
            for (to, part) in v.iter_mut().zip(parts) {
                *to = constant(m, *part)[0];
            }
            v
        }
    }
}

fn successors(end: &End) -> Vec<usize> {
    match *end {
        End::Return => vec![],
        End::Jump(to) => vec![to],
        End::Branch(_, a, b) => vec![a, b],
    }
}

/// Where each block's ways meet: its immediate postdominator, from the sets of
/// all of them, early returns left out.
fn meets(m: &Module) -> Vec<usize> {
    let n = m.blocks.len();
    // The blocks from which the last one, the program's end, can be reached.
    let mut to_end: Vec<bool> = (0..n).map(|b| b == n - 1).collect();
    for _ in 0..n {
        for b in 0..n {
            to_end[b] |= successors(&m.blocks[b].end).iter().any(|&s| to_end[s]);
        }
    }
    // `after[b]`: the blocks every way from `b` to the end passes.
    let mut after = vec![vec![true; n + 1]; n + 1];
    after[n] = (0..=n).map(|i| i == n).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut to = successors(&m.blocks[b].end);
            to.retain(|&s| to_end[s] || !to_end[b]);
            if to.is_empty() {
                to.push(n);
            }
            let new: Vec<bool> = (0..=n)
                .map(|i| i == b || to.iter().all(|&s| after[s][i]))
                .collect();
            if new != after[b] {
                after[b] = new;
                changed = true;
            }
        }
    }
    let count = |b: usize| after[b].iter().filter(|&&x| x).count();
    // The nearest is the one with the most behind it.
    (0..n)
        .map(|b| {
            let others = (0..=n).filter(|&i| i != b && after[b][i]);
            others.max_by_key(|&i| count(i)).unwrap_or(n)
        })
        .collect()
}

impl Run<'_> {
    /// Runs the lanes of `active` from `block` until they get to `stop`.
    /// Those that return on the way are in `active` no longer.
    fn go(&mut self, mut block: usize, active: &mut [bool], stop: usize) -> Result<(), String> {
        while block != stop {
            self.steps += 1;
            if self.steps == 100_000 {
                return Err("it does not end".into());
            }
            self.block(block, active)?;
            let m = self.m;
            match m.blocks[block].end {
                End::Return => {
                    active.fill(false);
                    return Ok(());
                }
                End::Jump(to) => {
                    self.came(block, active);
                    block = to;
                }
                End::Branch(c, yes, no) => {
                    let lanes = || (0..self.lanes).filter(|&l| active[l]);
                    if let Some(l) = lanes().find(|&l| self.values[c][l][0].is_none()) {
                        return Err(format!(
                            "block {block} branches on undefined %{c}, lane {l}"
                        ));
                    }
                    let way = |l: usize, to: u64| active[l] && self.values[c][l][0] == Some(to);
                    let mut taken: Vec<bool> = (0..self.lanes).map(|l| way(l, 1)).collect();
                    let mut other: Vec<bool> = (0..self.lanes).map(|l| way(l, 0)).collect();
                    self.came(block, active);
                    match (taken.contains(&true), other.contains(&true)) {
                        (true, true) => {
                            let meet = self.meet[block];
                            self.go(yes, &mut taken, meet)?;
                            self.go(no, &mut other, meet)?;
                            for (lane, active) in active.iter_mut().enumerate() {
                                *active = taken[lane] || other[lane];
                            }
                            if meet == self.m.blocks.len() || !active.contains(&true) {
                                return Ok(());
                            }
                            block = meet;
                        }
                        (true, false) => block = yes,
                        _ => block = no,
                    }
                }
            }
        }
        Ok(())
    }

    fn came(&mut self, block: usize, active: &[bool]) {
        for (from, _) in self.from.iter_mut().zip(active).filter(|x| *x.1) {
            *from = block;
        }
    }

    fn block(&mut self, block: usize, active: &[bool]) -> Result<(), String> {
        let m = self.m;
        let insts = &m.blocks[block].insts;
        // A block's phis are read together, before any of them is written.
        let phis = insts
            .iter()
            .take_while(|i| matches!(i.op, Op::Phi(_)))
            .count();
        let mut read = Vec::new();
        for inst in &insts[..phis] {
            let Op::Phi(ways) = &inst.op else {
                unreachable!()
            };
            for lane in (0..self.lanes).filter(|&l| active[l]) {
                let way = ways
                    .iter()
                    .find(|w| w.1 == self.from[lane])
                    .ok_or_else(|| {
                        let (id, from) = (inst.id.unwrap(), self.from[lane]);
                        format!("phi %{id} of block {block} has no way in from {from}")
                    })?;
                read.push((inst.id.unwrap(), lane, self.values[way.0][lane]));
            }
        }
        for (id, lane, value) in read {
            self.values[id][lane] = value;
        }
        for inst in &insts[phis..] {
            self.inst(inst, active)?;
        }
        Ok(())
    }

    fn width(&self, value: usize) -> u32 {
        match self.m.types[self.m.value_types[value]] {
            Type::Int(bits) => bits,
            Type::Float => 32,
            Type::Double => 64,
            ref t => panic!("the width of {t:?}"),
        }
    }

    fn is_float(&self, value: usize) -> bool {
        matches!(
            self.m.types[self.m.value_types[value]],
            Type::Float | Type::Double
        )
    }

    fn inst(&mut self, inst: &Inst, active: &[bool]) -> Result<(), String> {
        if let Op::Call(f, args) = &inst.op {
            return self.call(inst, self.m.function(*f), args, active);
        }
        for lane in (0..self.lanes).filter(|&l| active[l]) {
            let v = |id: usize| self.values[id][lane][0];
            let result = match &inst.op {
                Op::Binary(a, b, op) => {
                    let (x, y) = (v(*a), v(*b));
                    one(x.zip(y).and_then(|(x, y)| {
                        if self.is_float(*a) {
                            assert_eq!(self.width(*a), 32, "f64 arithmetic");
                            Some(self.float(*op, x as u32, y as u32).into())
                        } else {
                            integer(*op, x, y, self.width(*a))
                        }
                    }))
                }
                Op::Cast(a, op) => {
                    let from = self.width(*a);
                    let Type::Int(to) = self.m.types[inst.ty] else {
                        // To a float: from bits, or from an integer.
                        let Type::Float = self.m.types[inst.ty] else {
                            panic!("a cast to f64")
                        };
                        let r = v(*a).map(|x| match op {
                            11 => x,
                            5 => (x as f32).to_bits().into(),
                            6 => (sign(x, from) as f32).to_bits().into(),
                            op => panic!("cast {op} to a float"),
                        });
                        self.values[inst.id.unwrap()][lane] = one(r);
                        continue;
                    };
                    one(v(*a).map(|x| match op {
                        11 | 1 => x,
                        0 => x & mask(to),
                        2 => sign(x, from) as u64 & mask(to),
                        // D3D's: what does not fit gives the nearest that
                        // does, a NaN 0 (`ftou`, `ftoi`), as Rust's.
                        3 if to == 32 => (f32::from_bits(x as u32) as u32).into(),
                        4 if to == 32 => (f32::from_bits(x as u32) as i32 as u32).into(),
                        op => panic!("cast {op} to an integer"),
                    }))
                }
                Op::Compare(a, b, p) => {
                    let width = self.width(*a);
                    one(v(*a).zip(v(*b)).map(|(x, y)| match p {
                        0..16 => {
                            let (x, y) = (self.taken(x as u32), self.taken(y as u32));
                            u64::from(compare_float(*p, x, y))
                        }
                        _ => u64::from(compare(*p, x, y, width)),
                    }))
                }
                Op::Select(c, a, b) => match v(*c) {
                    Some(1) => self.values[*a][lane],
                    Some(_) => self.values[*b][lane],
                    None => NOTHING,
                },
                Op::Extract(a, part) => one(self.values[*a][lane][*part]),
                Op::Element(p, index) => one(v(*p).zip(v(*index)).map(|(p, i)| p + (i & mask(32)))),
                Op::Load(p) => one(self.global(v(*p), |x| *x)?),
                Op::Store(p, x) => {
                    let x = v(*x).map(|x| x as u32);
                    self.global(v(*p), |to| {
                        *to = x;
                        None
                    })?;
                    continue;
                }
                Op::Atomic(p, x, op) => {
                    let x = v(*x).map(|x| x as u32);
                    one(self.global(v(*p), |at| {
                        let old = *at;
                        *at = match op {
                            0 => x,
                            _ => old.zip(x).map(|(old, x)| atomic(*op, old, x)),
                        };
                        old
                    })?)
                }
                Op::Exchange(p, expected, new) => {
                    let (expected, new) =
                        (v(*expected).map(|x| x as u32), v(*new).map(|x| x as u32));
                    let old = self.global(v(*p), |at| {
                        let old = *at;
                        *at = match (old, expected) {
                            (Some(old), Some(expected)) if old != expected => Some(old),
                            (Some(_), Some(_)) => new,
                            _ => None,
                        };
                        old
                    })?;
                    let same = old.zip(expected).map(|(old, e)| (old as u32 == e).into());
                    [old, same, None, None, None]
                }
                Op::Phi(_) | Op::Call(..) => unreachable!(),
            };
            self.values[inst.id.unwrap()][lane] = result;
        }
        Ok(())
    }

    /// The dword of a variable at address `p`.
    fn global(
        &self,
        p: Option<u64>,
        with: impl FnOnce(&mut Option<u32>) -> Option<u32>,
    ) -> Result<Option<u64>, String> {
        let p = p.ok_or("an undefined address of shared memory")?;
        let mut group = self.shared.lock();
        let global = &mut group.globals[(p >> 32) as usize];
        let at = (p & mask(32)) as usize;
        let dword = global
            .get_mut(at)
            .ok_or(format!("shared memory past its end: dword {at}"))?;
        Ok(with(dword).map(u64::from))
    }

    /// A float as arithmetic takes it.
    fn taken(&self, bits: u32) -> f32 {
        let f = f32::from_bits(bits);
        if self.host.flush && f.is_subnormal() {
            0f32.copysign(f)
        } else {
            f
        }
    }

    /// A float as arithmetic gives it.
    fn given(&self, f: f32) -> u32 {
        self.taken(f.to_bits()).to_bits()
    }

    fn float(&self, op: u64, x: u32, y: u32) -> u32 {
        let (x, y) = (self.taken(x), self.taken(y));
        self.given(match op {
            0 => x + y,
            1 => x - y,
            2 => x * y,
            4 => x / y,
            op => panic!("float operation {op}"),
        })
    }

    fn call(
        &mut self,
        inst: &Inst,
        name: &str,
        args: &[usize],
        active: &[bool],
    ) -> Result<(), String> {
        let op = constant(self.m, args[0])[0].expect("an operation's number");
        if op == 80 {
            // A barrier of the thread group, if its mode says so.
            if constant(self.m, args[1])[0].expect("a barrier's mode") & 1 != 0 {
                if active.contains(&false) {
                    return Err("a barrier not every lane comes to".into());
                }
                self.shared.stop(self.wave, State::AtBarrier)?;
                self.shared.wait(self.wave);
            }
            return Ok(());
        }
        let lanes: Vec<usize> = (0..self.lanes).filter(|&l| active[l]).collect();
        // What the wave's lanes make together.
        let gather = |run: &Self| -> Vec<Option<u64>> {
            lanes.iter().map(|&l| run.values[args[1]][l][0]).collect()
        };
        let together = match op {
            // waveAnyTrue, waveAllTrue, waveActiveAllEqual
            113 => Some(one(all(gather(self)).map(|v| v.contains(&1).into()))),
            114 => Some(one(all(gather(self)).map(|v| (!v.contains(&0)).into()))),
            115 => Some(one(
                all(gather(self)).map(|v| v.windows(2).all(|w| w[0] == w[1]).into())
            )),
            // waveActiveBallot
            116 => Some({
                let votes = all(gather(self)).map(|v| {
                    v.iter()
                        .zip(&lanes)
                        .fold(0, |bits, (&vote, &lane)| bits | vote << lane)
                });
                let [low, high] = [0, 32].map(|at| votes.map(|v| v >> at & mask(32)));
                [low, high, Some(0), Some(0), None]
            }),
            // waveReadLaneFirst
            118 => Some(self.values[args[1]][lanes[0]]),
            _ => None,
        };
        for &lane in &lanes {
            let v = |i: usize| self.values[args[i]][lane][0];
            let f = |i: usize| v(i).map(|x| self.taken(x as u32));
            let give = |x: Option<f32>| one(x.map(|x| self.given(x).into()));
            let w = |i: usize| v(i).map(|x| x as u32);
            let int = |x: Option<u32>| one(x.map(u64::from));
            let result = match op {
                _ if together.is_some() => together.unwrap(),
                6 => one(v(1).map(|x| x & 0x7FFF_FFFF)),
                7 => give(f(1).map(|x| if x > 0.0 { x.min(1.0) } else { 0.0 })),
                8 => one(f(1).map(|x| x.is_nan().into())),
                9 => one(f(1).map(|x| x.is_infinite().into())),
                10 => one(f(1).map(|x| x.is_finite().into())),
                11 => one(f(1).map(|x| x.is_normal().into())),
                21 => give(f(1).map(f32::exp2)),
                22 => give(f(1).map(|x| x - x.floor())),
                23 => give(f(1).map(f32::log2)),
                24 => give(f(1).map(f32::sqrt)),
                25 => give(f(1).map(|x| (1.0 / f64::from(x).sqrt()) as f32)),
                26 => give(f(1).map(f32::round_ties_even)),
                27 => give(f(1).map(f32::floor)),
                28 => give(f(1).map(f32::ceil)),
                29 => give(f(1).map(f32::trunc)),
                30 => int(w(1).map(u32::reverse_bits)),
                31 => int(v(1).map(|x| x.count_ones())),
                32 => int(w(1).map(|x| if x == 0 { u32::MAX } else { x.trailing_zeros() })),
                33 => int(w(1).map(|x| if x == 0 { u32::MAX } else { x.leading_zeros() })),
                34 => int(
                    w(1).map(|x| match (x ^ (x as i32 >> 31) as u32).leading_zeros() {
                        32 => u32::MAX,
                        n => n,
                    }),
                ),
                // The other operand for a NaN.
                35 => give(f(1).zip(f(2)).map(|(a, b)| a.max(b))),
                36 => give(f(1).zip(f(2)).map(|(a, b)| a.min(b))),
                37 => int(w(1).zip(w(2)).map(|(a, b)| (a as i32).max(b as i32) as u32)),
                38 => int(w(1).zip(w(2)).map(|(a, b)| (a as i32).min(b as i32) as u32)),
                39 => int(w(1).zip(w(2)).map(|(a, b)| a.max(b))),
                40 => int(w(1).zip(w(2)).map(|(a, b)| a.min(b))),
                // High and low halves.
                41 => {
                    let p = w(1)
                        .zip(w(2))
                        .map(|(a, b)| i64::from(a as i32) * i64::from(b as i32));
                    let p = p.map(|p| p as u64);
                    [
                        p.map(|p| p >> 32),
                        p.map(|p| p & mask(32)),
                        None,
                        None,
                        None,
                    ]
                }
                42 => {
                    let p = v(1).zip(v(2)).map(|(a, b)| a * b);
                    [
                        p.map(|p| p >> 32),
                        p.map(|p| p & mask(32)),
                        None,
                        None,
                        None,
                    ]
                }
                // Fused or not: both are allowed, so the test uses both.
                46 => give(f(1).zip(f(2)).zip(f(3)).map(|((a, b), c)| {
                    if self.host.flush {
                        a * b + c
                    } else {
                        a.mul_add(b, c)
                    }
                })),
                48 | 49 => int(w(1)
                    .zip(w(2))
                    .zip(w(3))
                    .map(|((a, b), c)| a.wrapping_mul(b).wrapping_add(c))),
                // Width, offset, value: the low five bits of the first two.
                51 | 52 => int(w(1).zip(w(2)).zip(w(3)).map(|((width, at), x)| {
                    let (width, at) = (width & 31, at & 31);
                    if width == 0 {
                        return 0;
                    }
                    let top = 32 - (width + at).min(32);
                    let x = x << top;
                    let down = top + at;
                    if op == 51 {
                        (x as i32 >> down) as u32
                    } else {
                        x >> down
                    }
                })),
                // Width, offset, what goes in, what it goes into.
                53 => int(w(1)
                    .zip(w(2))
                    .zip(w(3))
                    .zip(w(4))
                    .map(|(((width, at), x), base)| {
                        let bits = ((1u32 << (width & 31)) - 1) << (at & 31);
                        x << (at & 31) & bits | base & !bits
                    })),
                // cbufferLoadLegacy: a row.
                59 => {
                    let Some(Handle::UserData) = self.handle(v(1)) else {
                        panic!("{name}")
                    };
                    let row = v(2).expect("a row") as usize * 4;
                    let mut r = NOTHING;
                    for (i, to) in r.iter_mut().take(4).enumerate() {
                        *to = self.host.user_data.get(row + i).map(|&x| x.into());
                    }
                    r
                }
                // threadIdInGroup, flattenedThreadIdInGroup
                95 if v(1) != Some(0) => one(Some(0)),
                95 | 96 => one(Some((self.first + lane) as u64)),
                111 => one(Some(lane as u64)),
                110 => one(Some((lane == lanes[0]).into())),
                112 => one(Some(self.lanes as u64)),
                // waveReadLaneAt: of a lane that runs.
                117 => match v(2).map(|l| l as usize) {
                    Some(l) if lanes.contains(&l) => self.values[args[1]][l],
                    _ => NOTHING,
                },
                139 => {
                    let handle = self.handle(v(1)).expect("a handle");
                    let at = v(2).expect("a load's address") as usize;
                    assert_eq!(at % 4, 0, "a load's alignment");
                    let wanted = v(4).expect("a load's mask");
                    let mut r = NOTHING;
                    for i in (0..4).filter(|i| wanted >> i & 1 != 0) {
                        r[i] = match handle {
                            Handle::ViewTable => Some(VIEW),
                            Handle::ViewShifts => Some(0),
                            // Past the end reads as zero.
                            Handle::View => match self.shared.lock().memory.get(at / 4 + i) {
                                Some(word) => word.map(u64::from),
                                None => Some(0),
                            },
                            Handle::UserData => panic!("{name}"),
                        };
                    }
                    r
                }
                140 => {
                    let Some(Handle::View) = self.handle(v(1)) else {
                        panic!("{name}")
                    };
                    let at = v(2).expect("a store's address") as usize;
                    assert_eq!(at % 4, 0, "a store's alignment");
                    let wanted = v(8).expect("a store's mask");
                    let words: Vec<_> = (0..4).map(|i| w(4 + i)).collect();
                    for i in (0..4).filter(|i| wanted >> i & 1 != 0) {
                        if let Some(word) = self.shared.lock().memory.get_mut(at / 4 + i) {
                            *word = words[i];
                        }
                    }
                    continue;
                }
                216 => one(v(1)),
                217 => {
                    // Its range's class is the binding's fourth field; the
                    // slot is the index.
                    let class = constant(self.m, args[1])[3];
                    one(Some(match (class, v(2)) {
                        (Some(2), Some(0)) => 1 << 32,
                        (Some(0), Some(252)) => 2 << 32,
                        (Some(0), Some(253)) => 3 << 32,
                        other => panic!("binding {other:?}"),
                    }))
                }
                218 => {
                    assert_eq!(v(1), Some(VIEW), "the heap slot of a view");
                    one(Some(4 << 32))
                }
                op => panic!("{name} ({op}) is not run yet"),
            };
            if let Some(id) = inst.id {
                self.values[id][lane] = result;
            }
        }
        Ok(())
    }

    fn handle(&self, v: Option<u64>) -> Option<Handle> {
        Some(match v? >> 32 {
            1 => Handle::UserData,
            2 => Handle::ViewTable,
            3 => Handle::ViewShifts,
            4 => Handle::View,
            _ => return None,
        })
    }
}

fn atomic(op: u64, old: u32, x: u32) -> u32 {
    match op {
        1 => old.wrapping_add(x),
        2 => old.wrapping_sub(x),
        3 => old & x,
        5 => old | x,
        6 => old ^ x,
        7 => (old as i32).max(x as i32) as u32,
        8 => (old as i32).min(x as i32) as u32,
        9 => old.max(x),
        10 => old.min(x),
        op => panic!("atomic operation {op}"),
    }
}

fn all(v: Vec<Option<u64>>) -> Option<Vec<u64>> {
    v.into_iter().collect()
}

fn mask(bits: u32) -> u64 {
    u64::MAX >> (64 - bits)
}

/// `x` of `bits` bits, its sign extended.
fn sign(x: u64, bits: u32) -> i64 {
    (x << (64 - bits)) as i64 >> (64 - bits)
}

fn integer(op: u64, x: u64, y: u64, bits: u32) -> Option<u64> {
    let in_width = y < bits.into();
    let r = match op {
        0 => x.wrapping_add(y),
        1 => x.wrapping_sub(y),
        2 => x.wrapping_mul(y),
        3 => x.checked_div(y)?,
        4 => sign(x, bits).checked_div(sign(y, bits))? as u64,
        5 => x.checked_rem(y)?,
        7 => in_width.then(|| x << y)?,
        8 => in_width.then(|| x >> y)?,
        9 => in_width.then(|| (sign(x, bits) >> y) as u64)?,
        10 => x & y,
        11 => x | y,
        12 => x ^ y,
        op => panic!("integer operation {op}"),
    };
    Some(r & mask(bits))
}

fn compare(p: u64, x: u64, y: u64, bits: u32) -> bool {
    let (sx, sy) = (sign(x, bits), sign(y, bits));
    match p {
        32 => x == y,
        33 => x != y,
        34 => x > y,
        35 => x >= y,
        36 => x < y,
        37 => x <= y,
        38 => sx > sy,
        39 => sx >= sy,
        40 => sx < sy,
        41 => sx <= sy,
        p => panic!("integer comparison {p}"),
    }
}

/// The predicate's bits: equal, greater, less, unordered.
fn compare_float(p: u64, x: f32, y: f32) -> bool {
    let is = match x.partial_cmp(&y) {
        Some(std::cmp::Ordering::Equal) => 1,
        Some(std::cmp::Ordering::Greater) => 2,
        Some(std::cmp::Ordering::Less) => 4,
        None => 8,
    };
    p & is != 0
}
