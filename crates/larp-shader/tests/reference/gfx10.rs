//! A reference for the console's shader code: what AMD documents its
//! instructions to do ("RDNA 1.0 Instruction Set Architecture"), one wave of
//! 32 or 64 lanes, as plainly as it can be written.
//!
//! It shares nothing with the translator: a program is made of [`Inst`]s,
//! which hold their encoding for the translator and their meaning for
//! [`run`]. The encodings' numbers were checked with LLVM's assembler
//! (`llvm-mc -mcpu=gfx1013`).

/// The most lanes a wave has.
const MOST: usize = 64;

/// Scalar registers with a name. Masks take two in a wave of 64.
pub const VCC: u8 = 106;
pub const EXEC: u8 = 126;

/// An operand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Src {
    V(u8),
    S(u8),
    /// A constant: inline where the encoding has it, else a literal.
    K(u32),
}
use Src::{K, S, V};

impl Src {
    fn code(self) -> u32 {
        const FLOATS: [f32; 8] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
        match self {
            V(n) => 256 + u32::from(n),
            S(n) => n.into(),
            K(k @ 0..=64) => 128 + k,
            K(k) if k >= -16i32 as u32 => 192 + k.wrapping_neg(),
            K(k) => match FLOATS.iter().position(|f| f.to_bits() == k) {
                Some(i) => 240 + i as u32,
                None => 255,
            },
        }
    }

    pub fn is_literal(self) -> bool {
        self.code() == 255
    }
}

/// The meaning of an instruction that makes one dword of up to three.
pub type Made = fn(u32, u32, u32) -> u32;

#[derive(Debug, Clone, Copy)]
pub enum Form {
    Vop1(u32),
    Vop2(u32),
    Vop3(u32),
}

/// A vector instruction without side results.
#[derive(Debug, Clone, Copy)]
pub struct Vector {
    pub name: &'static str,
    pub form: Form,
    pub sources: usize,
    pub made: Made,
}

/// A scalar one: from two operands and SCC, the result and the new SCC (if
/// it writes it).
#[derive(Debug, Clone, Copy)]
pub struct Scalar {
    pub name: &'static str,
    /// One operand (SOP1) or two (SOP2).
    pub sources: usize,
    pub op: u32,
    pub made: fn(u32, u32, bool) -> (u32, Option<bool>),
}

/// A comparison: less, equal, greater, as bits 0 to 2 of its number, over
/// unsigned or signed integers.
#[derive(Debug, Clone, Copy)]
pub struct Order {
    pub number: u32,
    pub signed: bool,
}

impl Order {
    fn holds(self, a: u32, b: u32) -> bool {
        let order = if self.signed {
            (a as i32).cmp(&(b as i32))
        } else {
            a.cmp(&b)
        };
        self.number >> (order as i32 + 1) & 1 != 0
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Carry {
    Add,
    Sub,
    /// The second operand minus the first.
    SubRev,
}

#[derive(Debug, Clone, Copy)]
pub enum Inst {
    Vector(Vector, u8, [Src; 3]),
    /// Into a mask register, and into EXEC too (`v_cmpx`) if it is that.
    Compare(Order, u8, Src, Src),
    /// The second operand where the mask's bit is set, else the first.
    Choose(u8, Src, Src, u8),
    /// Result, carry out, operands, and the carry in if it takes one.
    Carry(Carry, u8, u8, Src, Src, Option<u8>),
    /// `v[d:d+1]`, carry out, two factors, and `v[a:a+1]` added.
    MulAdd64(u8, u8, Src, Src, u8),
    /// `v[d:d+1]` from `v[a:a+1]`: left, right, right with the sign.
    Shift64(u32, u8, Src, u8),
    ReadFirstLane(u8, u8),
    /// A mask register of two, or of the second alone.
    Mask(MaskOp, u8, Lanes, Lanes),
    /// Into a scalar register: how many lanes a mask has, the first of them
    /// (all ones if it has none).
    CountLanes(u8, u8),
    FirstLane(u8, u8),
    /// Into a vector register: how many lanes a mask has below the lane.
    LanesBelow(u8, u8),
    Scalar(Scalar, u8, Src, Src),
    ScalarCompare(Order, Src, Src),
    /// EXEC combined with a mask, the old one saved: and, and-not of the
    /// saved.
    SaveExec(SaveExec, u8, u8),
    /// To the instruction with this number, if the condition holds.
    Branch(When, usize),
    /// `vN` from or to the buffer at `v1` plus the offset.
    Load(u8, u32),
    Store(u8, u32),
    /// `s[8:11]`: the buffer's descriptor, from the table at `s[4:5]`.
    LoadDescriptor,
    /// Checked for themselves ([`Float::result`]), not run here.
    Float(Float, Modifiers, u8, [Src; 3]),
    FloatCompare(u32, u8, Src, Src),
    End,
}

/// A mask as an operand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lanes {
    All,
    Of(u8),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaskOp {
    Move,
    And,
    Or,
}

#[derive(Debug, Clone, Copy)]
pub enum SaveExec {
    And,
    AndNot2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum When {
    Always,
    Scc(bool),
    ExecZero,
    ExecNotZero,
}

impl Inst {
    /// Its words for a wave of 64 or of 32, a branch's distance left out.
    fn words(&self, wide: bool) -> Vec<u32> {
        let vop3 = |op: u32, d: u8, s: [u32; 3], sdst: u8| {
            let first = 0x35 << 26 | op << 16 | u32::from(sdst) << 8 | u32::from(d);
            vec![first, s[0] | s[1] << 9 | s[2] << 18]
        };
        let literal = |mut words: Vec<u32>, all: &[Src]| {
            let mut k = all.iter().filter_map(|s| match s {
                K(k) if s.is_literal() => Some(*k),
                _ => None,
            });
            words.extend(k.next());
            assert!(k.all(|other| Some(&other) == words.last()), "two literals");
            words
        };
        match *self {
            Inst::Vector(v, d, s) => {
                let used = &s[..v.sources];
                let d32 = u32::from(d);
                let code = |i: usize| if i < v.sources { s[i].code() } else { 0 };
                let words = match (v.form, s[1]) {
                    (Form::Vop1(op), _) => vec![0x7E00_0000 | d32 << 17 | op << 9 | code(0)],
                    // The short form takes a vector register second.
                    (Form::Vop2(op), V(b)) => {
                        vec![op << 25 | d32 << 17 | u32::from(b) << 9 | code(0)]
                    }
                    (Form::Vop2(op), _) => vop3(0x100 + op, d, [code(0), code(1), 0], 0),
                    (Form::Vop3(op), _) => vop3(op, d, [code(0), code(1), code(2)], 0),
                };
                literal(words, used)
            }
            Inst::Compare(order, d, a, b) => {
                let base = if order.signed { 0x80 } else { 0xC0 };
                let op = base + order.number + if d == EXEC { 0x10 } else { 0 };
                literal(vop3(op, d, [a.code(), b.code(), 0], 0), &[a, b])
            }
            Inst::Choose(d, a, b, mask) => literal(
                vop3(0x101, d, [a.code(), b.code(), mask.into()], 0),
                &[a, b],
            ),
            Inst::Carry(kind, d, out, a, b, carry) => {
                let op = match (kind, carry) {
                    (Carry::Add, None) => 0x30F,
                    (Carry::Sub, None) => 0x310,
                    (Carry::SubRev, None) => 0x319,
                    (Carry::Add, Some(_)) => 0x128,
                    (Carry::Sub, Some(_)) => 0x129,
                    (Carry::SubRev, Some(_)) => 0x12A,
                };
                let carry = carry.map_or(0, u32::from);
                literal(vop3(op, d, [a.code(), b.code(), carry], out), &[a, b])
            }
            Inst::MulAdd64(d, out, a, b, c) => literal(
                vop3(0x176, d, [a.code(), b.code(), V(c).code()], out),
                &[a, b],
            ),
            Inst::Shift64(kind, d, by, a) => vop3(0x2FF + kind, d, [by.code(), V(a).code(), 0], 0),
            Inst::ReadFirstLane(d, a) => {
                vec![0x7E00_0000 | u32::from(d) << 17 | 2 << 9 | V(a).code()]
            }
            Inst::Scalar(s, d, a, b) => {
                let d = u32::from(d) << 16;
                if s.sources == 1 {
                    return literal(vec![0xBE80_0000 | d | s.op << 8 | a.code()], &[a]);
                }
                let word = 0x8000_0000 | s.op << 23 | d | b.code() << 8 | a.code();
                literal(vec![word], &[a, b])
            }
            Inst::ScalarCompare(order, a, b) => {
                // eq, lg, gt, ge, lt, le
                let at = [2, 5, 4, 6, 1, 3].iter().position(|&n| n == order.number);
                let op = at.expect("a scalar order") as u32 + if order.signed { 0 } else { 6 };
                literal(
                    vec![0xBF00_0000 | op << 16 | b.code() << 8 | a.code()],
                    &[a, b],
                )
            }
            Inst::Mask(op, d, a, b) => {
                let code = |l: Lanes| match l {
                    Lanes::All => 193,
                    Lanes::Of(n) => u32::from(n),
                };
                let (d, wide) = (u32::from(d) << 16, u32::from(wide));
                vec![match op {
                    MaskOp::Move => 0xBE80_0000 | d | (3 + wide) << 8 | code(a),
                    _ => {
                        let op = if op == MaskOp::And { 0x0E } else { 0x10 };
                        0x8000_0000 | (op + wide) << 23 | d | code(b) << 8 | code(a)
                    }
                }]
            }
            Inst::CountLanes(d, a) | Inst::FirstLane(d, a) => {
                let op = if matches!(self, Inst::CountLanes(..)) {
                    0x0F
                } else {
                    0x13
                };
                vec![0xBE80_0000 | u32::from(d) << 16 | (op + u32::from(wide)) << 8 | u32::from(a)]
            }
            Inst::LanesBelow(d, a) => {
                let mut words = vop3(0x365, d, [S(a).code(), K(0).code(), 0], 0);
                if wide {
                    words.extend(vop3(0x366, d, [S(a + 1).code(), V(d).code(), 0], 0));
                }
                words
            }
            Inst::SaveExec(kind, d, a) => {
                let op = match (kind, wide) {
                    (SaveExec::And, false) => 0x3C,
                    (SaveExec::AndNot2, false) => 0x3F,
                    (SaveExec::And, true) => 0x24,
                    (SaveExec::AndNot2, true) => 0x27,
                };
                vec![0xBE80_0000 | u32::from(d) << 16 | op << 8 | u32::from(a)]
            }
            Inst::Branch(when, _) => {
                let op = match when {
                    When::Always => 2,
                    When::Scc(false) => 4,
                    When::Scc(true) => 5,
                    When::ExecZero => 8,
                    When::ExecNotZero => 9,
                };
                vec![0xBF80_0000 | op << 16]
            }
            Inst::Load(v, offset) => buffer(0x0C, v, offset),
            Inst::Store(v, offset) => buffer(0x1C, v, offset),
            Inst::LoadDescriptor => vec![0x3D << 26 | 2 << 18 | 8 << 6 | 4 >> 1, 125 << 25],
            Inst::Float(f, m, d, s) => f.words(m, d, s),
            Inst::FloatCompare(number, d, a, b) => vop3(number, d, [a.code(), b.code(), 0], 0),
            Inst::End => vec![0xBF81_0000],
        }
    }
}

fn buffer(op: u32, v: u8, offset: u32) -> Vec<u32> {
    assert!(offset < 4096);
    vec![
        0x38 << 26 | op << 18 | 1 << 12 | offset,
        0x80 << 24 | 2 << 16 | u32::from(v) << 8 | 1,
    ]
}

/// The program's machine code for a wave of `lanes`.
pub fn assemble(program: &[Inst], lanes: usize) -> Vec<u32> {
    let words: Vec<Vec<u32>> = program.iter().map(|i| i.words(lanes == 64)).collect();
    let mut at = vec![0];
    for w in &words {
        at.push(at[at.len() - 1] + w.len());
    }
    let mut code = Vec::new();
    for (i, (inst, mut w)) in program.iter().zip(words).enumerate() {
        if let Inst::Branch(_, to) = inst {
            let distance = at[*to] as i64 - at[i + 1] as i64;
            w[0] |= u32::from(i16::try_from(distance).expect("a branch's distance") as u16);
        }
        code.extend(w);
    }
    code
}

/// A wave's registers.
struct Wave<'a> {
    /// The lanes that ran when each scalar register was last written, SCC
    /// behind them; and the lanes that wrote each vector register.
    s_for: [Option<u64>; 129],
    v_for: [u64; 64],
    lanes: usize,
    v: Vec<[u32; MOST]>,
    s: [u32; 128],
    scc: bool,
    memory: &'a mut [u32],
}

impl Inst {
    /// Whether a lane's result depends on other lanes.
    pub fn is_across(&self) -> bool {
        matches!(
            self,
            Inst::ReadFirstLane(..)
                | Inst::CountLanes(..)
                | Inst::FirstLane(..)
                | Inst::LanesBelow(..)
        )
    }
}

/// Why a program is no test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stop {
    /// It takes too long.
    Endless,
    /// It reads what no compiler lets it: a register nothing wrote, or a
    /// scalar one written while only some of the lanes ran that run now. The
    /// console has one value there for all lanes; a shader's source, and so
    /// the translation, has one for each way the lanes took.
    Unfounded,
}

/// Runs the program on one wave of `lanes`.
pub fn run(
    program: &[Inst],
    lanes: usize,
    constants: [u32; 4],
    memory: &mut [u32],
) -> Result<(), Stop> {
    let mut w = Wave {
        s_for: [None; 129],
        v_for: [0; 64],
        lanes,
        v: vec![[0; MOST]; 64],
        s: [0; 128],
        scc: false,
        memory,
    };
    w.s_for[..5].fill(Some(u64::MAX));
    w.v_for[0] = u64::MAX;
    w.s[..4].copy_from_slice(&constants);
    w.set_lanes(EXEC, u64::MAX);
    w.v[0] = std::array::from_fn(|lane| lane as u32);
    let mut at = 0;
    for _ in 0..50_000 {
        let inst = program.get(at).ok_or(Stop::Unfounded)?;
        at += 1;
        if !w.founded(inst) {
            return Err(Stop::Unfounded);
        }
        match inst {
            Inst::End => return Ok(()),
            Inst::Branch(when, to) => {
                let exec = w.mask(EXEC);
                let taken = match when {
                    When::Always => true,
                    When::Scc(is) => w.scc == *is,
                    When::ExecZero => exec == 0,
                    When::ExecNotZero => exec != 0,
                };
                if taken {
                    at = *to;
                }
            }
            inst => w.step(inst),
        }
    }
    Err(Stop::Endless)
}

impl Wave<'_> {
    /// Whether everything `inst` reads was written for the lanes that run
    /// ([`Stop::Unfounded`]); notes what it writes. Masks hold a bit of each
    /// lane's own: those need only have been written.
    fn founded(&mut self, inst: &Inst) -> bool {
        const SCC: usize = 128;
        let exec = self.mask(EXEC);
        let (mut sources, mut masks, mut scc) = (Vec::new(), Vec::new(), false);
        // Vector and scalar registers written, a mask, and SCC (by a mask
        // operation: not to be read).
        let (mut v, mut s, mut mask, mut sets_scc) = (vec![], None, None, None);
        match *inst {
            Inst::Vector(i, d, all) => {
                sources.extend(&all[..i.sources]);
                v.push(d);
            }
            Inst::Compare(_, d, a, b) => {
                sources.extend([a, b]);
                mask = Some(d);
            }
            Inst::Choose(d, a, b, m) => {
                sources.extend([a, b]);
                masks.push(m);
                v.push(d);
            }
            Inst::Carry(_, d, out, a, b, carry) => {
                sources.extend([a, b]);
                masks.extend(carry);
                v.push(d);
                mask = Some(out);
            }
            Inst::MulAdd64(d, out, a, b, c) => {
                sources.extend([a, b, V(c), V(c + 1)]);
                v.extend([d, d + 1]);
                mask = Some(out);
            }
            Inst::Shift64(_, d, by, a) => {
                sources.extend([by, V(a), V(a + 1)]);
                v.extend([d, d + 1]);
            }
            Inst::ReadFirstLane(d, a) => {
                sources.push(V(a));
                s = Some(d);
            }
            Inst::Mask(op, d, a, b) => {
                let used = if op == MaskOp::Move {
                    &[a][..]
                } else {
                    &[a, b]
                };
                masks.extend(used.iter().filter_map(|l| match l {
                    Lanes::All => None,
                    Lanes::Of(n) => Some(*n),
                }));
                mask = Some(d);
                sets_scc = (op != MaskOp::Move).then_some(None);
            }
            Inst::CountLanes(d, m) | Inst::FirstLane(d, m) => {
                masks.push(m);
                s = Some(d);
                sets_scc = matches!(inst, Inst::CountLanes(..)).then_some(None);
            }
            Inst::LanesBelow(d, m) => {
                masks.push(m);
                v.push(d);
            }
            Inst::Scalar(i, d, a, b) => {
                sources.push(a);
                sources.extend((i.sources == 2).then_some(b));
                scc = ["s_addc_u32", "s_subb_u32", "s_cselect_b32"].contains(&i.name);
                s = Some(d);
                sets_scc = (i.made)(0, 0, false).1.map(|_| Some(exec));
            }
            Inst::ScalarCompare(_, a, b) => {
                sources.extend([a, b]);
                sets_scc = Some(Some(exec));
            }
            Inst::SaveExec(_, d, a) => {
                masks.push(a);
                mask = Some(d);
                sets_scc = Some(None);
            }
            Inst::Branch(when, _) => scc = matches!(when, When::Scc(_)),
            Inst::Load(d, _) => {
                sources.push(V(1));
                v.push(d);
            }
            Inst::Store(a, _) => sources.extend([V(a), V(1)]),
            Inst::LoadDescriptor => sources.push(S(5)),
            Inst::Float(..) | Inst::FloatCompare(..) | Inst::End => {}
        }
        let for_now = |written: Option<u64>| written.is_some_and(|w| exec & !w == 0);
        let good = sources.iter().all(|source| match *source {
            V(n) => exec & !self.v_for[usize::from(n)] == 0,
            S(n) => for_now(self.s_for[usize::from(n)]),
            K(_) => true,
        }) && masks
            .iter()
            .all(|&m| m == EXEC || self.s_for[usize::from(m)].is_some())
            && (!scc || for_now(self.s_for[SCC]));
        for d in v {
            self.v_for[usize::from(d)] |= exec;
        }
        if let Some(d) = s {
            self.s_for[usize::from(d)] = Some(exec);
        }
        if let Some(d) = mask {
            self.s_for[usize::from(d)] = Some(u64::MAX);
        }
        self.s_for[SCC] = sets_scc.unwrap_or(self.s_for[SCC]);
        good
    }

    fn get(&self, s: Src, lane: usize) -> u32 {
        match s {
            V(n) => self.v[usize::from(n)][lane],
            S(n) => self.s[usize::from(n)],
            K(k) => k,
        }
    }

    /// The mask in a register, or in two.
    fn mask(&self, n: u8) -> u64 {
        let n = usize::from(n);
        let high = if self.lanes == 64 {
            u64::from(self.s[n + 1]) << 32
        } else {
            0
        };
        u64::from(self.s[n]) | high
    }

    fn set_lanes(&mut self, n: u8, mask: u64) {
        let n = usize::from(n);
        self.s[n] = mask as u32;
        if self.lanes == 64 {
            self.s[n + 1] = (mask >> 32) as u32;
        }
    }

    fn lanes(&self) -> impl Iterator<Item = usize> + use<> {
        let exec = self.mask(EXEC);
        (0..self.lanes).filter(move |l| exec >> l & 1 != 0)
    }

    fn bit(&self, mask: u8, lane: usize) -> bool {
        self.mask(mask) >> lane & 1 != 0
    }

    /// Writes a mask: a lane that does not run gets 0.
    fn set_mask(&mut self, d: u8, of: impl Fn(&Self, usize) -> bool) {
        let mask = self.lanes().fold(0, |m, l| m | u64::from(of(self, l)) << l);
        self.set_lanes(d, mask);
    }

    fn step(&mut self, inst: &Inst) {
        match *inst {
            Inst::Vector(v, d, s) => {
                for l in self.lanes() {
                    let of = |i: usize| if i < v.sources { self.get(s[i], l) } else { 0 };
                    self.v[usize::from(d)][l] = (v.made)(of(0), of(1), of(2));
                }
            }
            Inst::Compare(order, d, a, b) => {
                self.set_mask(d, |w, l| order.holds(w.get(a, l), w.get(b, l)));
            }
            Inst::Choose(d, a, b, mask) => {
                for l in self.lanes() {
                    let from = if self.bit(mask, l) { b } else { a };
                    self.v[usize::from(d)][l] = self.get(from, l);
                }
            }
            Inst::Carry(kind, d, out, a, b, carry) => {
                let of = |w: &Self, l: usize| {
                    let (a, b) = (u64::from(w.get(a, l)), u64::from(w.get(b, l)));
                    let c = u64::from(carry.is_some_and(|c| w.bit(c, l)));
                    // A borrow shows in the bits above the result too.
                    match kind {
                        Carry::Add => a + b + c,
                        Carry::Sub => a.wrapping_sub(b).wrapping_sub(c),
                        Carry::SubRev => b.wrapping_sub(a).wrapping_sub(c),
                    }
                };
                let all: Vec<(usize, u64)> = self.lanes().map(|l| (l, of(self, l))).collect();
                self.set_mask(out, |w, l| of(w, l) >> 32 != 0);
                for (l, r) in all {
                    self.v[usize::from(d)][l] = r as u32;
                }
            }
            Inst::MulAdd64(d, out, a, b, c) => {
                let of = |w: &Self, l: usize| {
                    let product = u64::from(w.get(a, l)) * u64::from(w.get(b, l));
                    product.overflowing_add(w.pair(c, l))
                };
                let all: Vec<(usize, u64)> = self.lanes().map(|l| (l, of(self, l).0)).collect();
                self.set_mask(out, |w, l| of(w, l).1);
                all.into_iter().for_each(|(l, r)| self.set_pair(d, l, r));
            }
            Inst::Shift64(kind, d, by, a) => {
                for l in self.lanes() {
                    let (by, a) = (self.get(by, l) & 63, self.pair(a, l));
                    let r = match kind {
                        0 => a << by,
                        1 => a >> by,
                        _ => (a as i64 >> by) as u64,
                    };
                    self.set_pair(d, l, r);
                }
            }
            Inst::ReadFirstLane(d, a) => {
                // With no lane running, lane 0.
                let lane = self.lanes().next().unwrap_or(0);
                self.s[usize::from(d)] = self.v[usize::from(a)][lane];
            }
            Inst::Scalar(s, d, a, b) => {
                let b = if s.sources == 2 { self.get(b, 0) } else { 0 };
                let (r, scc) = (s.made)(self.get(a, 0), b, self.scc);
                self.s[usize::from(d)] = r;
                self.scc = scc.unwrap_or(self.scc);
            }
            Inst::ScalarCompare(order, a, b) => {
                self.scc = order.holds(self.get(a, 0), self.get(b, 0));
            }
            Inst::Mask(op, d, a, b) => {
                let of = |l: Lanes| match l {
                    Lanes::All => u64::MAX,
                    Lanes::Of(n) => self.mask(n),
                };
                let r = match op {
                    MaskOp::Move => of(a),
                    MaskOp::And => of(a) & of(b),
                    MaskOp::Or => of(a) | of(b),
                };
                self.set_lanes(d, r);
                if op != MaskOp::Move {
                    self.scc = self.mask(d) != 0;
                }
            }
            Inst::CountLanes(d, a) => {
                let count = self.mask(a).count_ones();
                self.s[usize::from(d)] = count;
                self.scc = count != 0;
            }
            Inst::FirstLane(d, a) => {
                let mask = self.mask(a);
                self.s[usize::from(d)] = if mask == 0 {
                    u32::MAX
                } else {
                    mask.trailing_zeros()
                };
            }
            Inst::LanesBelow(d, a) => {
                let mask = self.mask(a);
                for l in self.lanes() {
                    self.v[usize::from(d)][l] = (mask & ((1 << l) - 1)).count_ones();
                }
            }
            Inst::SaveExec(kind, d, a) => {
                let (exec, a) = (self.mask(EXEC), self.mask(a));
                let new = match kind {
                    SaveExec::And => a & exec,
                    SaveExec::AndNot2 => a & !exec,
                };
                self.set_lanes(d, exec);
                self.set_lanes(EXEC, new);
                self.scc = new != 0;
            }
            Inst::Load(v, offset) => {
                for l in self.lanes() {
                    let at = (self.v[1][l] + offset) as usize / 4;
                    self.v[usize::from(v)][l] = self.memory[at];
                }
            }
            Inst::Store(v, offset) => {
                for l in self.lanes() {
                    let at = (self.v[1][l] + offset) as usize / 4;
                    self.memory[at] = self.v[usize::from(v)][l];
                }
            }
            // The descriptor's words are the test's business.
            Inst::LoadDescriptor => {}
            Inst::Branch(..) | Inst::End | Inst::Float(..) | Inst::FloatCompare(..) => {
                unreachable!()
            }
        }
    }

    fn pair(&self, v: u8, lane: usize) -> u64 {
        let v = usize::from(v);
        u64::from(self.v[v][lane]) | u64::from(self.v[v + 1][lane]) << 32
    }

    fn set_pair(&mut self, v: u8, lane: usize, r: u64) {
        let v = usize::from(v);
        (self.v[v][lane], self.v[v + 1][lane]) = (r as u32, (r >> 32) as u32);
    }
}

const fn vector(name: &'static str, form: Form, sources: usize, made: Made) -> Vector {
    Vector {
        name,
        form,
        sources,
        made,
    }
}

/// The low 24 bits as a signed number.
fn i24(x: u32) -> i32 {
    (x << 8) as i32 >> 8
}

fn u24(x: u32) -> u32 {
    x & 0xFF_FFFF
}

/// A leading-bit count: all ones where there is none.
fn found(count: u32) -> u32 {
    if count == 32 { u32::MAX } else { count }
}

fn middle<T: Ord>(a: T, b: T, c: T) -> T {
    let mut all = [a, b, c];
    all.sort();
    let [_, middle, _] = all;
    middle
}

/// `v_perm_b32`'s byte for selector `s`, from `a` (high) and `b` (low).
fn picked(a: u32, b: u32, s: u32) -> u32 {
    let both = u64::from(a) << 32 | u64::from(b);
    match s {
        0..=7 => (both >> (8 * s)) as u32 & 0xFF,
        // The signs of the four halves.
        8..=11 => (both >> (16 * (s - 8) + 15)) as u32 & 1,
        12 => 0,
        _ => 0xFF,
    }
    .wrapping_mul(if (8..=11).contains(&s) { 0xFF } else { 1 })
}

use Form::{Vop1, Vop2, Vop3};

pub const INTEGERS: &[Vector] = &[
    vector("v_mov_b32", Vop1(0x01), 1, |a, _, _| a),
    vector("v_not_b32", Vop1(0x37), 1, |a, _, _| !a),
    vector("v_bfrev_b32", Vop1(0x38), 1, |a, _, _| a.reverse_bits()),
    vector("v_ffbh_u32", Vop1(0x39), 1, |a, _, _| {
        found(a.leading_zeros())
    }),
    vector("v_ffbl_b32", Vop1(0x3A), 1, |a, _, _| {
        found(a.trailing_zeros())
    }),
    vector("v_ffbh_i32", Vop1(0x3B), 1, |a, _, _| {
        found((a ^ (a as i32 >> 31) as u32).leading_zeros())
    }),
    vector("v_add_nc_u32", Vop2(0x25), 2, |a, b, _| a.wrapping_add(b)),
    vector("v_sub_nc_u32", Vop2(0x26), 2, |a, b, _| a.wrapping_sub(b)),
    vector("v_subrev_nc_u32", Vop2(0x27), 2, |a, b, _| {
        b.wrapping_sub(a)
    }),
    vector("v_mul_i32_i24", Vop2(0x09), 2, |a, b, _| {
        i24(a).wrapping_mul(i24(b)) as u32
    }),
    vector("v_mul_u32_u24", Vop2(0x0B), 2, |a, b, _| {
        u24(a).wrapping_mul(u24(b))
    }),
    vector("v_min_i32", Vop2(0x11), 2, |a, b, _| {
        (a as i32).min(b as i32) as u32
    }),
    vector("v_max_i32", Vop2(0x12), 2, |a, b, _| {
        (a as i32).max(b as i32) as u32
    }),
    vector("v_min_u32", Vop2(0x13), 2, |a, b, _| a.min(b)),
    vector("v_max_u32", Vop2(0x14), 2, |a, b, _| a.max(b)),
    vector("v_lshrrev_b32", Vop2(0x16), 2, |a, b, _| b >> (a & 31)),
    vector("v_ashrrev_i32", Vop2(0x18), 2, |a, b, _| {
        (b as i32 >> (a & 31)) as u32
    }),
    vector("v_lshlrev_b32", Vop2(0x1A), 2, |a, b, _| b << (a & 31)),
    vector("v_and_b32", Vop2(0x1B), 2, |a, b, _| a & b),
    vector("v_or_b32", Vop2(0x1C), 2, |a, b, _| a | b),
    vector("v_xor_b32", Vop2(0x1D), 2, |a, b, _| a ^ b),
    vector("v_xnor_b32", Vop2(0x1E), 2, |a, b, _| !(a ^ b)),
    vector("v_add3_u32", Vop3(0x36D), 3, |a, b, c| {
        a.wrapping_add(b).wrapping_add(c)
    }),
    vector("v_lshl_add_u32", Vop3(0x346), 3, |a, b, c| {
        (a << (b & 31)).wrapping_add(c)
    }),
    vector("v_add_lshl_u32", Vop3(0x347), 3, |a, b, c| {
        a.wrapping_add(b) << (c & 31)
    }),
    vector("v_lshl_or_b32", Vop3(0x36F), 3, |a, b, c| a << (b & 31) | c),
    vector("v_and_or_b32", Vop3(0x371), 3, |a, b, c| a & b | c),
    vector("v_or3_b32", Vop3(0x372), 3, |a, b, c| a | b | c),
    vector("v_xor3_b32", Vop3(0x178), 3, |a, b, c| a ^ b ^ c),
    vector("v_xad_u32", Vop3(0x345), 3, |a, b, c| {
        (a ^ b).wrapping_add(c)
    }),
    vector("v_bfe_u32", Vop3(0x148), 3, |a, b, c| {
        a >> (b & 31) & ((1 << (c & 31)) - 1)
    }),
    vector("v_bfe_i32", Vop3(0x149), 3, |a, b, c| {
        let (at, width) = (b & 31, c & 31);
        if width == 0 {
            return 0;
        }
        // Past the top the sign goes on.
        let field = ((a as i32 >> at) as u32) << (32 - width);
        (field as i32 >> (32 - width)) as u32
    }),
    vector("v_bfi_b32", Vop3(0x14A), 3, |a, b, c| a & b | !a & c),
    vector("v_alignbit_b32", Vop3(0x14E), 3, |a, b, c| {
        ((u64::from(a) << 32 | u64::from(b)) >> (c & 31)) as u32
    }),
    vector("v_alignbyte_b32", Vop3(0x14F), 3, |a, b, c| {
        ((u64::from(a) << 32 | u64::from(b)) >> (8 * (c & 3))) as u32
    }),
    vector("v_min3_i32", Vop3(0x152), 3, |a, b, c| {
        (a as i32).min(b as i32).min(c as i32) as u32
    }),
    vector("v_min3_u32", Vop3(0x153), 3, |a, b, c| a.min(b).min(c)),
    vector("v_max3_i32", Vop3(0x155), 3, |a, b, c| {
        (a as i32).max(b as i32).max(c as i32) as u32
    }),
    vector("v_max3_u32", Vop3(0x156), 3, |a, b, c| a.max(b).max(c)),
    vector("v_med3_i32", Vop3(0x158), 3, |a, b, c| {
        middle(a as i32, b as i32, c as i32) as u32
    }),
    vector("v_med3_u32", Vop3(0x159), 3, middle),
    vector("v_mad_i32_i24", Vop3(0x142), 3, |a, b, c| {
        (i24(a).wrapping_mul(i24(b)) as u32).wrapping_add(c)
    }),
    vector("v_mad_u32_u24", Vop3(0x143), 3, |a, b, c| {
        u24(a).wrapping_mul(u24(b)).wrapping_add(c)
    }),
    vector("v_mul_lo_u32", Vop3(0x169), 2, |a, b, _| a.wrapping_mul(b)),
    vector("v_mul_hi_u32", Vop3(0x16A), 2, |a, b, _| {
        ((u64::from(a) * u64::from(b)) >> 32) as u32
    }),
    vector("v_mul_hi_i32", Vop3(0x16C), 2, |a, b, _| {
        ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32
    }),
    vector("v_bcnt_u32_b32", Vop3(0x364), 2, |a, b, _| {
        a.count_ones().wrapping_add(b)
    }),
    vector("v_bfm_b32", Vop3(0x363), 2, |a, b, _| {
        ((1 << (a & 31)) - 1) << (b & 31)
    }),
    vector("v_perm_b32", Vop3(0x344), 3, |a, b, c| {
        (0..4).fold(0, |r, i| r | picked(a, b, c >> (8 * i) & 0xFF) << (8 * i))
    }),
];

const fn scalar(
    name: &'static str,
    sources: usize,
    op: u32,
    made: fn(u32, u32, bool) -> (u32, Option<bool>),
) -> Scalar {
    Scalar {
        name,
        sources,
        op,
        made,
    }
}

/// SCC says whether a bit of the result is set.
fn bits(r: u32) -> (u32, Option<bool>) {
    (r, Some(r != 0))
}

/// `at` in bits 4:0 and the width in bits 22:16 of `b`.
fn field(b: u32) -> (u32, u32) {
    (b & 31, b >> 16 & 0x7F)
}

pub const SCALARS: &[Scalar] = &[
    scalar("s_mov_b32", 1, 0x03, |a, _, _| (a, None)),
    scalar("s_not_b32", 1, 0x07, |a, _, _| bits(!a)),
    scalar("s_brev_b32", 1, 0x0B, |a, _, _| (a.reverse_bits(), None)),
    scalar("s_bcnt0_i32_b32", 1, 0x0D, |a, _, _| bits(a.count_zeros())),
    scalar("s_bcnt1_i32_b32", 1, 0x0F, |a, _, _| bits(a.count_ones())),
    scalar("s_ff0_i32_b32", 1, 0x11, |a, _, _| {
        (found((!a).trailing_zeros()), None)
    }),
    scalar("s_ff1_i32_b32", 1, 0x13, |a, _, _| {
        (found(a.trailing_zeros()), None)
    }),
    scalar("s_flbit_i32_b32", 1, 0x15, |a, _, _| {
        (found(a.leading_zeros()), None)
    }),
    scalar("s_flbit_i32", 1, 0x17, |a, _, _| {
        (found((a ^ (a as i32 >> 31) as u32).leading_zeros()), None)
    }),
    scalar("s_sext_i32_i8", 1, 0x19, |a, _, _| (a as i8 as u32, None)),
    scalar("s_sext_i32_i16", 1, 0x1A, |a, _, _| (a as i16 as u32, None)),
    scalar("s_abs_i32", 1, 0x34, |a, _, _| {
        bits((a as i32).unsigned_abs())
    }),
    scalar("s_add_u32", 2, 0x00, |a, b, _| {
        let (r, carry) = a.overflowing_add(b);
        (r, Some(carry))
    }),
    scalar("s_sub_u32", 2, 0x01, |a, b, _| {
        let (r, borrow) = a.overflowing_sub(b);
        (r, Some(borrow))
    }),
    scalar("s_add_i32", 2, 0x02, |a, b, _| {
        let (r, over) = (a as i32).overflowing_add(b as i32);
        (r as u32, Some(over))
    }),
    scalar("s_sub_i32", 2, 0x03, |a, b, _| {
        let (r, over) = (a as i32).overflowing_sub(b as i32);
        (r as u32, Some(over))
    }),
    scalar("s_addc_u32", 2, 0x04, |a, b, c| {
        let r = u64::from(a) + u64::from(b) + u64::from(c);
        (r as u32, Some(r >> 32 != 0))
    }),
    scalar("s_subb_u32", 2, 0x05, |a, b, c| {
        let r = u64::from(a)
            .wrapping_sub(u64::from(b))
            .wrapping_sub(u64::from(c));
        (r as u32, Some(r >> 32 != 0))
    }),
    // SCC: the first operand was taken.
    scalar("s_min_i32", 2, 0x06, |a, b, _| {
        ((a as i32).min(b as i32) as u32, Some((a as i32) < b as i32))
    }),
    scalar("s_min_u32", 2, 0x07, |a, b, _| (a.min(b), Some(a < b))),
    scalar("s_max_i32", 2, 0x08, |a, b, _| {
        ((a as i32).max(b as i32) as u32, Some(a as i32 > b as i32))
    }),
    scalar("s_max_u32", 2, 0x09, |a, b, _| (a.max(b), Some(a > b))),
    scalar("s_cselect_b32", 2, 0x0A, |a, b, c| {
        (if c { a } else { b }, None)
    }),
    scalar("s_and_b32", 2, 0x0E, |a, b, _| bits(a & b)),
    scalar("s_or_b32", 2, 0x10, |a, b, _| bits(a | b)),
    scalar("s_xor_b32", 2, 0x12, |a, b, _| bits(a ^ b)),
    scalar("s_andn2_b32", 2, 0x14, |a, b, _| bits(a & !b)),
    scalar("s_orn2_b32", 2, 0x16, |a, b, _| bits(a | !b)),
    scalar("s_nand_b32", 2, 0x18, |a, b, _| bits(!(a & b))),
    scalar("s_nor_b32", 2, 0x1A, |a, b, _| bits(!(a | b))),
    scalar("s_xnor_b32", 2, 0x1C, |a, b, _| bits(!(a ^ b))),
    scalar("s_lshl_b32", 2, 0x1E, |a, b, _| bits(a << (b & 31))),
    scalar("s_lshr_b32", 2, 0x20, |a, b, _| bits(a >> (b & 31))),
    scalar("s_ashr_i32", 2, 0x22, |a, b, _| {
        bits((a as i32 >> (b & 31)) as u32)
    }),
    scalar("s_bfm_b32", 2, 0x24, |a, b, _| {
        (((1 << (a & 31)) - 1) << (b & 31), None)
    }),
    scalar("s_mul_i32", 2, 0x26, |a, b, _| (a.wrapping_mul(b), None)),
    scalar("s_bfe_u32", 2, 0x27, |a, b, _| {
        let (at, width) = field(b);
        let all = if width >= 32 {
            u32::MAX
        } else {
            (1 << width) - 1
        };
        bits(a >> at & all)
    }),
    scalar("s_bfe_i32", 2, 0x28, |a, b, _| {
        let (at, width) = field(b);
        let down = 32 - width.min(32);
        let x = a as i32 >> at;
        bits(if width == 0 {
            0
        } else {
            (x << down >> down) as u32
        })
    }),
    scalar("s_lshl1_add_u32", 2, 0x2E, |a, b, _| shifted_add(a, 1, b)),
    scalar("s_lshl2_add_u32", 2, 0x2F, |a, b, _| shifted_add(a, 2, b)),
    scalar("s_lshl3_add_u32", 2, 0x30, |a, b, _| shifted_add(a, 3, b)),
    scalar("s_lshl4_add_u32", 2, 0x31, |a, b, _| shifted_add(a, 4, b)),
    scalar("s_mul_hi_u32", 2, 0x35, |a, b, _| {
        (((u64::from(a) * u64::from(b)) >> 32) as u32, None)
    }),
    scalar("s_mul_hi_i32", 2, 0x36, |a, b, _| {
        (
            ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32,
            None,
        )
    }),
];

/// SCC: the sum, its shift included, has a bit past the 32nd.
fn shifted_add(a: u32, by: u32, b: u32) -> (u32, Option<bool>) {
    let r = (u64::from(a) << by) + u64::from(b);
    (r as u32, Some(r >> 32 != 0))
}

/// A float instruction: its result's bits from up to three floats. `around`:
/// how many units in the last place the console's own result may be off.
#[derive(Debug, Clone, Copy)]
pub struct Float {
    pub name: &'static str,
    pub form: Form,
    pub sources: usize,
    pub around: u32,
    pub made: fn(f32, f32, f32) -> Given,
}

/// What a float instruction gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Given {
    F(f32),
    /// Bits that are no float: output modifiers do not act on them.
    Bits(u32),
}
use Given::{Bits, F};

/// Changes to a float instruction's operands and result, in the order they
/// act: absolute values, signs, a factor, a clamp to 0 and 1.
#[derive(Debug, Clone, Copy, Default)]
pub struct Modifiers {
    pub abs: u32,
    pub neg: u32,
    /// 1: twice, 2: four times, 3: half.
    pub factor: u32,
    pub clamp: bool,
}

/// The program's FLOAT_MODE flushes f32 denormals, going in and out.
pub fn flushed(x: f32) -> f32 {
    if x.is_subnormal() {
        0f32.copysign(x)
    } else {
        x
    }
}

impl Float {
    /// The result for operands `x`; `flush` as the console has it, or not.
    pub fn result(&self, m: Modifiers, x: [u32; 3], flush: bool) -> Given {
        let zero = |x: f32| if flush { flushed(x) } else { x };
        let x: [f32; 3] = std::array::from_fn(|i| {
            let x = zero(f32::from_bits(x[i]));
            let x = if m.abs >> i & 1 != 0 { x.abs() } else { x };
            if m.neg >> i & 1 != 0 { -x } else { x }
        });
        let F(r) = (self.made)(x[0], x[1], x[2]) else {
            return (self.made)(x[0], x[1], x[2]);
        };
        let r = zero(r) * [1.0, 2.0, 4.0, 0.5][m.factor as usize];
        // A NaN clamps to 0 (DX10_CLAMP).
        F(zero(if !m.clamp {
            r
        } else if r > 0.0 {
            r.min(1.0)
        } else {
            0.0
        }))
    }

    pub fn words(&self, m: Modifiers, d: u8, s: [Src; 3]) -> Vec<u32> {
        let op = match self.form {
            Vop1(op) => 0x180 + op,
            Vop2(op) => 0x100 + op,
            Vop3(op) => op,
        };
        let code = |i: usize| if i < self.sources { s[i].code() } else { 0 };
        let clamp = u32::from(m.clamp);
        vec![
            0x35 << 26 | op << 16 | clamp << 15 | m.abs << 8 | u32::from(d),
            m.neg << 29 | m.factor << 27 | code(0) | code(1) << 9 | code(2) << 18,
        ]
    }
}

/// The smaller and the larger: the other for a NaN, and -0 below +0.
fn smaller(a: f32, b: f32) -> f32 {
    match a.partial_cmp(&b) {
        None => {
            if a.is_nan() {
                b
            } else {
                a
            }
        }
        Some(_) => {
            if a.total_cmp(&b).is_le() {
                a
            } else {
                b
            }
        }
    }
}

fn larger(a: f32, b: f32) -> f32 {
    match a.partial_cmp(&b) {
        None => {
            if a.is_nan() {
                b
            } else {
                a
            }
        }
        Some(_) => {
            if a.total_cmp(&b).is_ge() {
                a
            } else {
                b
            }
        }
    }
}

fn to_i32(x: f32) -> Given {
    // A NaN gives 0, what does not fit the nearest that does: as Rust's.
    Bits(x as i32 as u32)
}

const fn float(
    name: &'static str,
    form: Form,
    sources: usize,
    around: u32,
    made: fn(f32, f32, f32) -> Given,
) -> Float {
    Float {
        name,
        form,
        sources,
        around,
        made,
    }
}

pub const FLOATS: &[Float] = &[
    float("v_add_f32", Vop2(0x03), 2, 0, |a, b, _| F(a + b)),
    float("v_sub_f32", Vop2(0x04), 2, 0, |a, b, _| F(a - b)),
    float("v_subrev_f32", Vop2(0x05), 2, 0, |a, b, _| F(b - a)),
    float("v_mul_f32", Vop2(0x08), 2, 0, |a, b, _| F(a * b)),
    // Zero times anything is +0.
    float("v_mul_legacy_f32", Vop2(0x07), 2, 0, |a, b, _| {
        F(if a == 0.0 || b == 0.0 { 0.0 } else { a * b })
    }),
    float("v_min_f32", Vop2(0x0F), 2, 0, |a, b, _| F(smaller(a, b))),
    float("v_max_f32", Vop2(0x10), 2, 0, |a, b, _| F(larger(a, b))),
    // The product rounded before the sum.
    float("v_mad_f32", Vop3(0x141), 3, 0, |a, b, c| {
        F(flushed(a * b) + c)
    }),
    float("v_min3_f32", Vop3(0x151), 3, 0, |a, b, c| {
        F(smaller(smaller(a, b), c))
    }),
    float("v_max3_f32", Vop3(0x154), 3, 0, |a, b, c| {
        F(larger(larger(a, b), c))
    }),
    float("v_med3_f32", Vop3(0x157), 3, 0, |a, b, c| {
        if a.is_nan() || b.is_nan() || c.is_nan() {
            return F(smaller(smaller(a, b), c));
        }
        // As documented; the comparisons take zeros of either sign for equal.
        let top = larger(larger(a, b), c);
        F(if top == a {
            larger(b, c)
        } else if top == b {
            larger(a, c)
        } else {
            larger(a, b)
        })
    }),
    float("v_trunc_f32", Vop1(0x21), 1, 0, |a, _, _| F(a.trunc())),
    float("v_ceil_f32", Vop1(0x22), 1, 0, |a, _, _| F(a.ceil())),
    float("v_rndne_f32", Vop1(0x23), 1, 0, |a, _, _| {
        F(a.round_ties_even())
    }),
    float("v_floor_f32", Vop1(0x24), 1, 0, |a, _, _| F(a.floor())),
    // Never 1: the largest float below it.
    float("v_fract_f32", Vop1(0x20), 1, 0, |a, _, _| {
        let r = a - a.floor();
        F(if r >= 1.0 {
            f32::from_bits(0x3F7F_FFFF)
        } else {
            r
        })
    }),
    float("v_cvt_u32_f32", Vop1(0x07), 1, 0, |a, _, _| Bits(a as u32)),
    float("v_cvt_i32_f32", Vop1(0x08), 1, 0, |a, _, _| to_i32(a)),
    float("v_cvt_rpi_i32_f32", Vop1(0x0C), 1, 0, |a, _, _| {
        to_i32((a + 0.5).floor())
    }),
    float("v_cvt_flr_i32_f32", Vop1(0x0D), 1, 0, |a, _, _| {
        to_i32(a.floor())
    }),
    float("v_rcp_f32", Vop1(0x2A), 1, 1, |a, _, _| F(1.0 / a)),
    float("v_rsq_f32", Vop1(0x2E), 1, 2, |a, _, _| {
        F((1.0 / f64::from(a).sqrt()) as f32)
    }),
    float("v_sqrt_f32", Vop1(0x33), 1, 1, |a, _, _| F(a.sqrt())),
    float("v_exp_f32", Vop1(0x25), 1, 2, |a, _, _| {
        F(f64::from(a).exp2() as f32)
    }),
    float("v_log_f32", Vop1(0x27), 1, 2, |a, _, _| {
        F(f64::from(a).log2() as f32)
    }),
];

/// Whether float comparison `number` (the low four bits of its opcode) holds:
/// less, equal, greater as bits 0 to 2; from 8 on, the opposite of the one as
/// far from the other end.
pub fn float_holds(number: u32, a: f32, b: f32) -> bool {
    let is = match a.partial_cmp(&b) {
        Some(order) => 1 << (order as i32 + 1),
        None => 0,
    };
    match number {
        0..8 => number & is != 0,
        _ => !float_holds(15 - number, a, b),
    }
}
