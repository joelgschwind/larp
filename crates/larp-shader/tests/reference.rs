//! Translated programs against a reference of the console's instructions.
//!
//! A console program is run twice: by the reference (`reference/gfx10.rs`,
//! from AMD's documentation), and translated, its DXIL read back from the
//! finished container (`reference/dxil.rs`) and run as a driver may run it
//! (`reference/host.rs`). Both must leave the same memory. The programs are
//! each instruction by itself, over values that show its edges, and random
//! ones, with lanes that part and loops.
//!
//! 32-bit integers and floats, masks, control flow and what lanes read of each
//! other, in compute programs of 32 and 64 lanes, on hosts whose waves have 32
//! (NVIDIA: a console wave of 64 is two that exchange through shared memory)
//! or 64. Not checked: 16-bit and packed instructions, textures, the programs'
//! own shared memory, other stages; and of a wave in two halves, what lanes
//! read of each other where only some run ([`Maker::across_inside`]).

#[path = "reference/console.rs"]
mod console;
#[path = "reference/dxil.rs"]
mod dxil;
#[path = "reference/gfx10.rs"]
mod gfx10;
#[path = "reference/host.rs"]
mod host;

use gfx10::{
    Carry, EXEC, FLOATS, INTEGERS, Inst, Lanes, MaskOp, Modifiers, Order, SCALARS, SaveExec, Src,
    VCC, When,
};
use larp_shader::ShaderError;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// xorshift64*: the same programs on every run.
struct Random(u64);

impl Random {
    fn new(seed: u64) -> Random {
        Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn word(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    fn below(&mut self, n: usize) -> usize {
        self.word() as usize % n
    }

    fn one<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }

    /// A value that is likely to be at an edge.
    fn value(&mut self) -> u32 {
        const EDGES: [u32; 16] = [
            0,
            1,
            2,
            31,
            32,
            33,
            63,
            64,
            0xFF,
            0xFFFF,
            0x7F_FFFF,
            0x80_0000,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
        ];
        match self.below(4) {
            0 => self.one(&EDGES),
            1 => self.word() >> self.below(32),
            2 => 1 << self.below(32),
            _ => self.word(),
        }
    }
}

/// The registers programs compute with: eight loaded, eight of constants,
/// and eight scalar ones. `v0` and `v1` are the lane and its place in memory.
const FIRST_V: u8 = 2;
const LAST_V: u8 = 17;
const FIRST_S: u8 = 12;
const LAST_S: u8 = 19;
/// A lane's bytes of memory: it loads the first, and stores from `OUT` on.
const STRIDE: u32 = 128;
const OUT: u32 = 64;

fn named(of: &[gfx10::Vector], name: &str) -> gfx10::Vector {
    *of.iter().find(|v| v.name == name).expect("an instruction")
}

fn named_scalar(name: &str) -> gfx10::Scalar {
    *SCALARS
        .iter()
        .find(|s| s.name == name)
        .expect("an instruction")
}

fn mov(d: u8, a: Src) -> Inst {
    Inst::Vector(named(INTEGERS, "v_mov_b32"), d, [a, Src::K(0), Src::K(0)])
}

fn s_mov(d: u8, a: Src) -> Inst {
    Inst::Scalar(named_scalar("s_mov_b32"), d, a, Src::K(0))
}

/// What every program begins with: all its registers hold something.
fn begin(r: &mut Random) -> Vec<Inst> {
    let shift = named(INTEGERS, "v_lshlrev_b32");
    let mut p = vec![
        s_mov(5, Src::K(0)),
        Inst::LoadDescriptor,
        Inst::Vector(shift, 1, [Src::K(7), Src::V(0), Src::K(0)]),
    ];
    for i in 0..8 {
        p.push(Inst::Load(FIRST_V + i, 4 * u32::from(i)));
    }
    for v in FIRST_V + 8..=LAST_V {
        p.push(mov(v, Src::K(r.value())));
    }
    for s in FIRST_S..=LAST_S {
        p.push(s_mov(
            s,
            if s < FIRST_S + 4 {
                Src::S(s - FIRST_S)
            } else {
                Src::K(r.value())
            },
        ));
    }
    p
}

/// And ends with: every lane stores its registers, or the scalar ones in
/// place of half of them.
fn end(p: &mut Vec<Inst>, scalars: bool) {
    p.push(Inst::Mask(MaskOp::Move, EXEC, Lanes::All, Lanes::All));
    if scalars {
        for s in FIRST_S..=LAST_S {
            p.push(mov(FIRST_V + 8 + s - FIRST_S, Src::S(s)));
        }
    }
    for v in FIRST_V..=LAST_V {
        p.push(Inst::Store(v, OUT + 4 * u32::from(v - FIRST_V)));
    }
    p.push(Inst::End);
}

#[derive(Debug)]
enum Outcome {
    Same,
    /// The translator does not take it.
    Refused(ShaderError),
    /// Translated to something that is not meant to be exact.
    Approximate,
    /// The reference stops.
    #[expect(dead_code, reason = "shown when a test fails")]
    NoTest(gfx10::Stop),
    Wrong(String),
}

/// A console wave, and the waves of the hosts its translation runs on.
#[derive(Debug, Clone, Copy)]
struct Waves {
    console: usize,
    host: usize,
}

/// Runs a program both ways, on the memory and constants of `seed`.
fn run_both(program: &[Inst], waves: Waves, seed: u64) -> Outcome {
    let mut r = Random::new(seed);
    let constants: [u32; 4] = std::array::from_fn(|_| r.value());
    let memory = r.memory(waves.console, Random::value);
    let mut expected = memory.clone();
    if let Err(stop) = gfx10::run(program, waves.console, constants, &mut expected) {
        return Outcome::NoTest(stop);
    }
    let code = gfx10::assemble(program, waves.console);
    let shader = match console::translate(&code, waves.console) {
        Ok(shader) => shader,
        Err(e) => return Outcome::Refused(e),
    };
    let module = dxil::Module::read(&shader.dxil);
    // The halves of a wave hear of each other at group barriers; one, at the
    // start, only gives them their places.
    let barriers =
        module.blocks.iter().flat_map(|b| &b.insts).filter(
            |i| matches!(i.op, dxil::Op::Call(f, _) if module.function(f).contains("barrier")),
        );
    let alone =
        waves.console > waves.host && program.iter().any(|i| i.is_across()) && barriers.count() < 2;
    if alone {
        return Outcome::Approximate;
    }
    let mut user_data = [0; 8];
    user_data[..4].copy_from_slice(&constants);
    for other in [false, true] {
        let host = host::Host {
            user_data,
            lanes: waves.host,
            flush: other,
            last_first: other,
        };
        let before = memory.iter().copied().map(Some).collect();
        let got = match host::run(&module, host, waves.console, before) {
            Ok(got) => got,
            Err(e) => return Outcome::Wrong(e),
        };
        if let Some(i) = (0..expected.len()).find(|&i| got[i] != Some(expected[i])) {
            let (lane, at) = (i as u32 * 4 / STRIDE, i as u32 * 4 % STRIDE);
            return Outcome::Wrong(format!(
                "lane {lane}, v{}: {:x?}, not {:#x}; constants {constants:x?}, loaded {:x?}",
                i64::from(at) / 4 - i64::from(OUT) / 4 + i64::from(FIRST_V),
                got[i],
                expected[i],
                &memory[(lane * STRIDE / 4) as usize..][..8]
            ));
        }
    }
    Outcome::Same
}

/// [`run_both`], which stops the test at a wrong program, made as short as it
/// stays wrong.
fn check(program: &[Inst], waves: Waves, r: &mut Random) -> Outcome {
    let seed = u64::from(r.word());
    let outcome = run_both(program, waves, seed);
    let Outcome::Wrong(mut what) = outcome else {
        return outcome;
    };
    let mut shortest = program.to_vec();
    let mut len = shortest.len() / 2;
    while len > 0 {
        let before = shortest.len();
        let mut at = 0;
        while at + len < shortest.len() {
            let shorter = without(&shortest, at..at + len);
            match run_both(&shorter, waves, seed) {
                Outcome::Wrong(now) => (shortest, what) = (shorter, now),
                _ => at += 1,
            }
        }
        // As long as something goes, again with pieces of the same size.
        if shortest.len() == before {
            len /= 2;
        }
    }
    let listing = shortest
        .iter()
        .enumerate()
        .map(|(n, i)| format!("{n:4} {}", show(i)));
    panic!(
        "{waves:?}\n{}\n{what}",
        listing.collect::<Vec<_>>().join("\n")
    );
}

/// The program without these, its branches aimed where they were.
fn without(program: &[Inst], gone: std::ops::Range<usize>) -> Vec<Inst> {
    let mut p = program.to_vec();
    p.drain(gone.clone());
    for inst in &mut p {
        if let Inst::Branch(_, to) = inst {
            *to = if *to >= gone.end {
                *to - gone.len()
            } else {
                (*to).min(gone.start)
            };
        }
    }
    p
}

fn show(i: &Inst) -> String {
    match i {
        Inst::Vector(v, d, s) => format!("{} v{d}, {:x?}", v.name, &s[..v.sources]),
        Inst::Scalar(s, d, a, b) if s.sources == 2 => format!("{} s{d}, {a:x?}, {b:x?}", s.name),
        Inst::Float(f, ..) => f.name.into(),
        Inst::Scalar(s, d, a, _) => format!("{} s{d}, {a:x?}", s.name),
        i => format!("{i:x?}"),
    }
}

/// For instructions by themselves: nothing crosses lanes.
const ALONE: Waves = Waves {
    console: 32,
    host: 32,
};

#[test]
fn every_integer_instruction_does_what_the_console_does() {
    let mut r = Random::new(1);
    let mut refused = Vec::new();
    let first = [Src::V(2), Src::V(3), Src::V(4)];
    for v in INTEGERS {
        for round in 0..24 {
            let mut p = begin(&mut r);
            // Registers first, then constants in each place.
            let mut s = first;
            if round >= 12 {
                s[round % v.sources] = Src::K(r.value());
            }
            for d in 10..14 {
                p.push(Inst::Vector(*v, d, s));
                s.rotate_left(usize::from(v.sources == 3));
            }
            end(&mut p, false);
            if let Outcome::Refused(_) = check(&p, ALONE, &mut r) {
                refused.push(v.name);
                break;
            }
        }
    }
    for s in SCALARS {
        for _ in 0..24 {
            let mut p = begin(&mut r);
            // SCC is defined, and seen after it.
            p.push(Inst::ScalarCompare(
                Order {
                    number: 1,
                    signed: false,
                },
                Src::S(12),
                Src::S(13),
            ));
            let b = if r.below(2) == 0 {
                Src::S(13)
            } else {
                Src::K(r.value())
            };
            p.push(Inst::Scalar(*s, 16, Src::S(12), b));
            p.push(Inst::Scalar(
                named_scalar("s_cselect_b32"),
                17,
                Src::K(1),
                Src::K(0),
            ));
            end(&mut p, true);
            if let Outcome::Refused(_) = check(&p, ALONE, &mut r) {
                refused.push(s.name);
                break;
            }
        }
    }
    // Known gaps: the first, and the overflow the others leave in SCC.
    assert_eq!(refused, ["s_ff0_i32_b32", "s_add_i32", "s_sub_i32"]);
}

/// Floats at which something changes.
const FLOAT_EDGES: [u32; 30] = [
    0,
    0x8000_0000, // zeros
    1,
    0x807F_FFFF,
    0x0040_0000, // denormals
    0x0080_0000,
    0x8080_0000,
    0x0100_0001, // the least normals
    0x3F80_0000,
    0xBF80_0000,
    0x3F7F_FFFF,
    0x3F80_0001, // around 1
    0x3F00_0000,
    0xBF00_0000,
    0x3EFF_FFFF,
    0x3FC0_0000,
    0x4020_0000,
    0xC020_0000, // halves
    0x4B00_0001,
    0x4AFF_FFFF, // where fractions end
    0x4EFF_FFFF,
    0x4F00_0000,
    0xCF00_0000,
    0xCF00_0001,
    0x4F7F_FFFF,
    0x4F80_0000, // 2^31, 2^32
    0x7F7F_FFFF,
    0x7F80_0000,
    0xFF80_0000,
    0x7FC0_0000, // the largest, infinities, a NaN
];

impl Random {
    /// Memory for a wave of `lanes`.
    fn memory(&mut self, lanes: usize, mut of: impl FnMut(&mut Random) -> u32) -> Vec<u32> {
        (0..lanes * STRIDE as usize / 4).map(|_| of(self)).collect()
    }

    fn float(&mut self) -> u32 {
        match self.below(4) {
            0 | 1 => self.one(&FLOAT_EDGES),
            // Of ordinary size.
            2 => (self.word() & 0x807F_FFFF) | (117 + self.below(20) as u32) << 23,
            _ => self.word(),
        }
    }
}

/// The dwords a program of `middle`, which writes `v10` up, leaves in each
/// lane's first `results` of them.
fn run_floats(
    middle: &[Inst],
    memory: &[u32],
    results: usize,
    flush: bool,
) -> Result<Vec<Vec<Option<u32>>>, String> {
    let mut p = begin(&mut Random::new(1));
    p.extend(middle);
    end(&mut p, false);
    let lanes = ALONE.console;
    let shader =
        console::translate(&gfx10::assemble(&p, lanes), lanes).map_err(|e| e.to_string())?;
    let module = dxil::Module::read(&shader.dxil);
    let host = host::Host {
        user_data: [0; 8],
        lanes: ALONE.host,
        flush,
        last_first: false,
    };
    let got = host::run(
        &module,
        host,
        lanes,
        memory.iter().copied().map(Some).collect(),
    )?;
    let first = |lane: usize| (lane as u32 * STRIDE + OUT) as usize / 4 + 8;
    Ok((0..lanes)
        .map(|lane| got[first(lane)..][..results].to_vec())
        .collect())
}

/// Whether `got` is a result the console may give: `wanted` up to a NaN's
/// bits, a flushed denormal, and `around` units in the last place. With
/// `tiny` operands or products a zero's sign and the last denormal's worth
/// are the host's choice.
fn acceptable(got: u32, wanted: gfx10::Given, around: u32, tiny: bool) -> bool {
    let wanted = match wanted {
        gfx10::Given::Bits(bits) => return got == bits,
        gfx10::Given::F(f) => f,
    };
    let got = f32::from_bits(got);
    if wanted.is_nan() || got.is_nan() {
        return wanted.is_nan() && got.is_nan();
    }
    let (got, wanted) = (gfx10::flushed(got), gfx10::flushed(wanted));
    if got.to_bits() == wanted.to_bits() || tiny && (got - wanted).abs() <= f32::MIN_POSITIVE * 8.0
    {
        return true;
    }
    around > 0
        && got.is_finite() == wanted.is_finite()
        && got.is_sign_negative() == wanted.is_sign_negative()
        && got.to_bits().abs_diff(wanted.to_bits()) <= around
}

#[test]
fn every_float_instruction_does_what_the_console_does() {
    let mut r = Random::new(2);
    let mut wrong = Vec::new();
    for f in FLOATS {
        'rounds: for round in 0..40 {
            let memory = r.memory(ALONE.console, Random::float);
            // The plain instruction, then with modifiers.
            let pick = |r: &mut Random, n: usize| if round < 10 { 0 } else { r.below(n) as u32 };
            let m: [Modifiers; 4] = std::array::from_fn(|_| Modifiers {
                abs: pick(&mut r, 8) & ((1 << f.sources) - 1),
                neg: pick(&mut r, 8) & ((1 << f.sources) - 1),
                factor: pick(&mut r, 4),
                clamp: pick(&mut r, 2) != 0,
            });
            let converts = matches!((f.made)(1.0, 1.0, 1.0), gfx10::Given::Bits(_));
            let m = m.map(|m| {
                if converts {
                    Modifiers {
                        factor: 0,
                        clamp: false,
                        ..m
                    }
                } else {
                    m
                }
            });
            let s = [Src::V(2), Src::V(3), Src::V(4)];
            let middle: Vec<Inst> = (0..4)
                .map(|i| Inst::Float(*f, m[i], 10 + i as u8, s))
                .collect();
            for flush in [false, true] {
                let got = match run_floats(&middle, &memory, 4, flush) {
                    Ok(got) => got,
                    Err(e) => {
                        wrong.push(format!("{}: {e}", f.name));
                        break 'rounds;
                    }
                };
                for (lane, got) in got.iter().enumerate() {
                    let x = std::array::from_fn(|i| memory[lane * (STRIDE / 4) as usize + i]);
                    let f32s = x.map(f32::from_bits);
                    let tiny = f32s[..f.sources].iter().any(|x| x.is_subnormal())
                        || f.sources == 3 && (f32s[0] * f32s[1]).is_subnormal();
                    for (got, m) in got.iter().zip(m) {
                        // A host may take denormals as they are or as zeros.
                        let may = [true, false].map(|flush| f.result(m, x, flush));
                        // The middle of zeros of both signs: its comparisons, and
                        // Direct3D's, take them for equal.
                        let zeros = f32s[..f.sources].iter().filter(|x| **x == 0.0).count();
                        let either = f.name == "v_med3_f32" && zeros > 1;
                        let good = |got: u32| {
                            may.iter().any(|w| {
                                acceptable(got, *w, f.around, tiny)
                                    || either
                                        && got << 1 == 0
                                        && acceptable(got ^ 1 << 31, *w, f.around, tiny)
                            })
                        };
                        if !got.is_some_and(good) {
                            let x = &x[..f.sources];
                            wrong.push(format!(
                                "{} of {x:08x?}, {m:?}, host {}: {got:08x?}, not {may:x?}",
                                f.name,
                                if flush { "flushes" } else { "keeps denormals" },
                            ));
                            break 'rounds;
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn every_float_comparison_does_what_the_console_does() {
    let mut r = Random::new(3);
    for number in 0..16 {
        for _ in 0..12 {
            let memory = r.memory(ALONE.console, Random::float);
            let middle = [
                Inst::FloatCompare(number, VCC, Src::V(2), Src::V(3)),
                Inst::Choose(10, Src::K(0), Src::K(1), VCC),
            ];
            for flush in [false, true] {
                let got = run_floats(&middle, &memory, 1, flush).expect("a comparison");
                for (lane, got) in got.iter().enumerate() {
                    let at = lane * (STRIDE / 4) as usize;
                    let [a, b] = [0, 1].map(|i| f32::from_bits(memory[at + i]));
                    let as_is = gfx10::float_holds(number, a, b);
                    let zeros = gfx10::float_holds(number, gfx10::flushed(a), gfx10::flushed(b));
                    let holds = got[0].expect("a defined result") == 1;
                    assert!(
                        holds == as_is || holds == zeros,
                        "{number}: {a:?} and {b:?}: {holds}"
                    );
                }
            }
        }
    }
}

/// A random program's parts, as a compiler may make them: a scalar register
/// written where only some lanes run is not read where others do. The console
/// has one value there for all lanes; the translation, like the source of a
/// shader, has one for each way the lanes took.
struct Maker<'a> {
    r: &'a mut Random,
    p: Vec<Inst>,
    /// Masks and counters of the regions around, which the code inside must
    /// not write: from `s20` up.
    saved: u8,
    /// Scalar registers to define again ([`Self::partly`]).
    again: Vec<u8>,
    /// With instructions that read other lanes.
    across: bool,
    /// Those also where only some lanes may run. Not for a wave in two
    /// halves: there the translation may take a half for the whole (a first
    /// lane), or zero for what lanes keep that a later instruction leaves out,
    /// and is right only for what compilers make of it.
    across_inside: bool,
    /// Inside a region.
    inside: bool,
}

impl Maker<'_> {
    fn v(&mut self) -> u8 {
        FIRST_V + self.r.below(usize::from(LAST_V - FIRST_V) + 1) as u8
    }

    fn s(&mut self) -> u8 {
        FIRST_S + self.r.below(usize::from(LAST_S - FIRST_S) + 1) as u8
    }

    /// Operands as the encodings allow them: at most two scalar places, a
    /// literal among them.
    fn sources<const N: usize>(&mut self) -> [Src; N] {
        let mut places = 2;
        let mut literal = false;
        std::array::from_fn(|_| {
            let kind = self.r.below(8);
            let s = match kind {
                0 if places > 0 => Src::S(self.s()),
                1 => Src::K(self.r.below(65) as u32),
                2 if places > 0 && !literal => Src::K(self.r.value()),
                _ => return Src::V(self.v()),
            };
            literal |= s.is_literal();
            places -= usize::from(kind != 1);
            s
        })
    }

    fn scalar_sources(&mut self) -> [Src; 2] {
        let a = if self.r.below(3) == 0 {
            Src::K(self.r.value())
        } else {
            Src::S(self.s())
        };
        [
            a,
            if self.r.below(3) == 0 {
                Src::K(self.r.below(65) as u32)
            } else {
                Src::S(self.s())
            },
        ]
    }

    fn order(&mut self) -> Order {
        Order {
            number: 1 + self.r.below(6) as u32,
            signed: self.r.below(2) == 0,
        }
    }

    fn straight(&mut self) {
        let d = self.v();
        let pair = FIRST_V + 2 * self.r.below(8) as u8;
        let across = self.across && (self.across_inside || !self.inside);
        let inst = match self.r.below(if across { 24 } else { 20 }) {
            0..=9 => Inst::Vector(self.r.one(INTEGERS), d, self.sources()),
            10 | 11 => {
                let ([a, b], order) = (self.sources(), self.order());
                self.p.push(Inst::Compare(order, VCC, a, b));
                let [a, b] = self.sources();
                // The mask is a scalar place of its own.
                let narrow = |s: Src| if matches!(s, Src::S(_)) { Src::V(d) } else { s };
                Inst::Choose(d, narrow(a), narrow(b), VCC)
            }
            12 | 13 => {
                let kind = self.r.one(&[Carry::Add, Carry::Sub, Carry::SubRev]);
                let [a, b] = self.sources();
                self.p.push(Inst::Carry(kind, d, VCC, a, b, None));
                let (a, b) = (Src::V(self.v()), Src::V(self.v()));
                Inst::Carry(kind, self.v(), VCC, a, b, Some(VCC))
            }
            14 => {
                let (a, b) = (Src::V(self.v()), Src::V(self.v()));
                Inst::MulAdd64(pair, VCC, a, b, FIRST_V + 2 * self.r.below(8) as u8)
            }
            15 => {
                let by = if self.r.below(2) == 0 {
                    Src::V(self.v())
                } else {
                    Src::S(self.s())
                };
                Inst::Shift64(
                    self.r.below(3) as u32,
                    pair,
                    by,
                    FIRST_V + 2 * self.r.below(8) as u8,
                )
            }
            16 if across => Inst::ReadFirstLane(self.s(), d),
            20.. => {
                let ([a, b], order) = (self.sources(), self.order());
                self.p.push(Inst::Compare(order, VCC, a, b));
                match self.r.below(5) {
                    0 => Inst::CountLanes(self.s(), VCC),
                    1 => Inst::FirstLane(self.s(), VCC),
                    2 => Inst::LanesBelow(d, VCC),
                    3 => {
                        // The first of some lanes, with no branch around it.
                        let (s, from, value) = (self.s(), self.v(), self.r.value());
                        self.p.push(Inst::SaveExec(SaveExec::And, self.saved, VCC));
                        self.p.push(Inst::ReadFirstLane(s, from));
                        self.p.push(mov(d, Src::S(s)));
                        let all = Lanes::Of(self.saved);
                        self.p.push(Inst::Mask(MaskOp::Move, EXEC, all, Lanes::All));
                        s_mov(s, Src::K(value))
                    }
                    _ => Inst::LanesBelow(d, EXEC),
                }
            }
            _ => {
                // SCC in, for those that read it.
                let [a, b] = self.scalar_sources();
                let order = Order {
                    number: self.r.one(&[1, 2, 3, 4, 5, 6]),
                    signed: false,
                };
                self.p.push(Inst::ScalarCompare(order, a, b));
                let [a, b] = self.scalar_sources();
                Inst::Scalar(self.r.one(SCALARS), self.s(), a, b)
            }
        };
        self.p.push(inst);
    }

    /// Code for some of the lanes; then the scalar registers it wrote hold
    /// something known again.
    fn partly(&mut self, depth: usize) {
        let from = self.p.len();
        self.region(depth);
        for s in FIRST_S..=LAST_S {
            let written = self.p[from..].iter().any(|i| match i {
                Inst::Scalar(_, d, ..) | Inst::ReadFirstLane(d, _) => *d == s,
                Inst::CountLanes(d, _) | Inst::FirstLane(d, _) => *d == s,
                _ => false,
            });
            if written {
                self.again.push(s);
            }
        }
    }

    /// Gives what [`Self::partly`] wrote a value, for the lanes that run now.
    fn known_again(&mut self, from: usize) {
        let mut again = self.again.split_off(from);
        again.sort_unstable();
        again.dedup();
        for s in again {
            let value = Src::K(self.r.value());
            self.p.push(s_mov(s, value));
        }
    }

    fn region(&mut self, depth: usize) {
        for _ in 0..1 + self.r.below(6) {
            if depth == 0 || self.r.below(4) != 0 {
                self.straight();
                continue;
            }
            let outside = std::mem::replace(&mut self.inside, true);
            match self.r.below(4) {
                0 => self.lanes_part(depth),
                1 => self.wave_chooses(depth),
                2 => self.wave_loops(depth),
                _ => self.lanes_loop(depth),
            }
            self.inside = outside;
        }
    }

    /// `if` with or without `else`, by lane.
    fn lanes_part(&mut self, depth: usize) {
        let saved = self.saved;
        self.saved += 2;
        let again = self.again.len();
        let ([a, b], order) = (self.sources(), self.order());
        self.p.push(Inst::Compare(order, VCC, a, b));
        self.p.push(Inst::SaveExec(SaveExec::And, saved, VCC));
        let skip = self.p.len();
        self.p.push(Inst::Branch(When::ExecZero, 0));
        self.partly(depth - 1);
        self.p[skip] = Inst::Branch(When::ExecZero, self.p.len());
        if self.r.below(2) == 0 {
            // EXEC: those of the saved that did not go the first way.
            self.p.push(Inst::SaveExec(SaveExec::AndNot2, saved, saved));
            // For the lanes of this way only: once more where the ways meet.
            let written = self.again[again..].to_vec();
            self.known_again(again);
            self.again.extend(written);
            let skip = self.p.len();
            self.p.push(Inst::Branch(When::ExecZero, 0));
            self.partly(depth - 1);
            self.p[skip] = Inst::Branch(When::ExecZero, self.p.len());
            self.p.push(Inst::Mask(
                MaskOp::Or,
                EXEC,
                Lanes::Of(EXEC),
                Lanes::Of(saved),
            ));
        } else {
            self.p
                .push(Inst::Mask(MaskOp::Move, EXEC, Lanes::Of(saved), Lanes::All));
        }
        self.known_again(again);
        self.saved -= 2;
    }

    /// `if` and `else` by a scalar condition.
    fn wave_chooses(&mut self, depth: usize) {
        let [a, b] = self.scalar_sources();
        let order = Order {
            number: self.r.one(&[1, 2, 3, 4, 5, 6]),
            signed: self.r.below(2) == 0,
        };
        self.p.push(Inst::ScalarCompare(order, a, b));
        let when = When::Scc(self.r.below(2) == 0);
        let other = self.p.len();
        self.p.push(Inst::Branch(when, 0));
        self.region(depth - 1);
        let after = self.p.len();
        self.p.push(Inst::Branch(When::Always, 0));
        self.p[other] = Inst::Branch(when, self.p.len());
        self.region(depth - 1);
        self.p[after] = Inst::Branch(When::Always, self.p.len());
    }

    /// A loop of the whole wave with a `continue`: two ways back to its top.
    fn wave_loops(&mut self, depth: usize) {
        let counter = self.saved;
        self.saved += 2;
        let rounds = 1 + self.r.below(4) as u32;
        self.p.push(s_mov(counter, Src::K(rounds)));
        let top = self.p.len();
        let less = named_scalar("s_add_u32");
        self.p.push(Inst::Scalar(
            less,
            counter,
            Src::S(counter),
            Src::K(u32::MAX),
        ));
        self.region(depth - 1);
        let none = Order {
            number: 2,
            signed: false,
        };
        self.p
            .push(Inst::ScalarCompare(none, Src::S(counter), Src::K(0)));
        let out = self.p.len();
        self.p.push(Inst::Branch(When::Scc(true), 0));
        let ([a, b], number) = (self.scalar_sources(), self.r.one(&[1, 2, 3, 4, 5, 6]));
        self.p.push(Inst::ScalarCompare(
            Order {
                number,
                signed: false,
            },
            a,
            b,
        ));
        self.p.push(Inst::Branch(When::Scc(true), top));
        self.region(depth - 1);
        self.p.push(Inst::Branch(When::Always, top));
        self.p[out] = Inst::Branch(When::Scc(true), self.p.len());
        self.saved -= 2;
    }

    /// A loop each lane leaves after a number of rounds of its own (its
    /// counter: a register above the others).
    fn lanes_loop(&mut self, depth: usize) {
        let (saved, counter) = (self.saved, 20 + self.saved);
        self.saved += 2;
        let again = self.again.len();
        let and = named(INTEGERS, "v_and_b32");
        let from = Src::V(self.v());
        self.p
            .push(Inst::Vector(and, counter, [Src::K(3), from, Src::K(0)]));
        self.p
            .push(Inst::Mask(MaskOp::Move, saved, Lanes::Of(EXEC), Lanes::All));
        let top = self.p.len();
        self.partly(depth - 1);
        let add = named(INTEGERS, "v_add_nc_u32");
        self.p.push(Inst::Vector(
            add,
            counter,
            [Src::K(u32::MAX), Src::V(counter), Src::K(0)],
        ));
        // Those with rounds left go on.
        let more = Order {
            number: 6,
            signed: true,
        };
        self.p
            .push(Inst::Compare(more, VCC, Src::V(counter), Src::K(0)));
        self.p.push(Inst::Mask(
            MaskOp::And,
            EXEC,
            Lanes::Of(EXEC),
            Lanes::Of(VCC),
        ));
        self.p.push(Inst::Branch(When::ExecNotZero, top));
        self.p
            .push(Inst::Mask(MaskOp::Move, EXEC, Lanes::Of(saved), Lanes::All));
        self.known_again(again);
        self.saved -= 2;
    }
}

fn random_program(r: &mut Random, waves: Waves, across: bool) -> Vec<Inst> {
    let p = begin(r);
    let mut m = Maker {
        r,
        p,
        saved: 20,
        again: Vec::new(),
        across,
        across_inside: waves.console == waves.host,
        inside: false,
    };
    for _ in 0..1 + m.r.below(4) {
        m.region(3);
    }
    let scalars = m.r.below(2) == 0;
    end(&mut m.p, scalars);
    m.p
}

/// Runs random programs and says how many ran, and why the others were
/// refused. `REFERENCE_PROGRAMS`: how many, for a longer search.
fn search(waves: Waves, across: bool) -> (f64, BTreeMap<String, usize>) {
    let programs = std::env::var("REFERENCE_PROGRAMS").map_or(150, |n| n.parse().unwrap());
    let next = AtomicU64::new(0);
    let ran = AtomicU64::new(0);
    let refused = Mutex::new(BTreeMap::<String, usize>::new());
    std::thread::scope(|threads| {
        for _ in 0..std::thread::available_parallelism().map_or(2, |n| n.get()) {
            threads.spawn(|| {
                loop {
                    let seed = next.fetch_add(1, Relaxed);
                    if seed >= programs {
                        return;
                    }
                    let mut r = Random::new(seed + 1);
                    let program = random_program(&mut r, waves, across);
                    match check(&program, waves, &mut r) {
                        Outcome::Refused(ShaderError::Unsupported { what, .. }) => {
                            *refused.lock().unwrap().entry(what.into()).or_default() += 1;
                        }
                        Outcome::Approximate => {
                            *refused
                                .lock()
                                .unwrap()
                                .entry("approximate".into())
                                .or_default() += 1;
                        }
                        Outcome::Same => _ = ran.fetch_add(1, Relaxed),
                        other => panic!("seed {seed}: {other:?}"),
                    }
                }
            });
        }
    });
    let (ran, refused) = (ran.into_inner(), refused.into_inner().unwrap());
    println!("{waves:?}, across lanes: {across}: {ran} of {programs} ran; refused: {refused:?}");
    (ran as f64 / programs as f64, refused)
}

/// A loop each lane leaves on its own, with a count of lanes in the block that
/// tests it and one that has the halves of the wave exchange before it.
fn counts_in_a_loop() -> Vec<Inst> {
    let (counter, saved) = (40, 20);
    let rounds = named(INTEGERS, "v_and_b32");
    let add = named(INTEGERS, "v_add_nc_u32");
    let mut p = begin(&mut Random::new(1));
    p.push(Inst::LanesBelow(FIRST_V, EXEC));
    p.push(Inst::Vector(
        rounds,
        counter,
        [Src::K(3), Src::V(0), Src::K(0)],
    ));
    p.push(Inst::Mask(MaskOp::Move, saved, Lanes::Of(EXEC), Lanes::All));
    let top = p.len();
    p.push(Inst::LanesBelow(FIRST_V + 1, EXEC));
    p.push(Inst::Vector(
        add,
        counter,
        [Src::K(u32::MAX), Src::V(counter), Src::K(0)],
    ));
    let more = Order {
        number: 6,
        signed: true,
    };
    p.push(Inst::Compare(more, VCC, Src::V(counter), Src::K(0)));
    p.push(Inst::Mask(
        MaskOp::And,
        EXEC,
        Lanes::Of(EXEC),
        Lanes::Of(VCC),
    ));
    p.push(Inst::Branch(When::ExecNotZero, top));
    p.push(Inst::Mask(MaskOp::Move, EXEC, Lanes::Of(saved), Lanes::All));
    end(&mut p, false);
    p
}

/// The host is the process's: one test sets it.
#[test]
fn random_programs_do_what_the_console_does() {
    // The halves must not wait for each other in a loop that lanes leave one
    // by one: the group's barriers would no longer be the same for all.
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    let outcome = run_both(
        &counts_in_a_loop(),
        Waves {
            console: 64,
            host: 32,
        },
        1,
    );
    assert!(
        matches!(outcome, Outcome::Same | Outcome::Approximate),
        "{outcome:?}"
    );

    for (host, nvidia) in [(32, true), (64, false)] {
        larp_shader::emit::set_host_max_wave(host as u32);
        larp_shader::emit::set_host_nvidia(nvidia);
        for across in [false, true] {
            // A console wave of 32 runs on one of 32 on either host.
            let (ran, refused) = search(
                Waves {
                    console: 32,
                    host: 32,
                },
                across,
            );
            assert!(ran > 0.8, "{refused:?}");
            let (ran, refused) = search(Waves { console: 64, host }, across);
            assert!(ran > 0.7, "{refused:?}");
        }
    }
}
