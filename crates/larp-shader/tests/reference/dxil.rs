//! Reads a DXIL container's module back from its bitcode.
//!
//! Written against LLVM's bitcode format and not the translator's writer, so
//! that what is run is what a driver is given. Only what the tested programs
//! need is read (unabbreviated records, globals of dwords); anything else stops
//! the test.

use larp_shader::{Container, FourCC};

#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    Void,
    Float,
    Double,
    Int(u32),
    Pointer,
    Array(usize, usize),
    Struct(Vec<usize>),
    Function(usize),
}

#[derive(Debug, Clone)]
pub enum Constant {
    Bits(u64),
    Undefined,
    /// Value ids of its parts.
    Aggregate(Vec<usize>),
}

#[derive(Debug, Clone)]
pub enum Op {
    Binary(usize, usize, u64),
    Cast(usize, u64),
    Compare(usize, usize, u64),
    /// Condition, then, else.
    Select(usize, usize, usize),
    Extract(usize, usize),
    /// The function's value id and the arguments.
    Call(usize, Vec<usize>),
    /// (value, block) for each way in.
    Phi(Vec<(usize, usize)>),
    /// The address of an array's element.
    Element(usize, usize),
    Load(usize),
    Store(usize, usize),
    Atomic(usize, usize, u64),
    /// Address, expected, new.
    Exchange(usize, usize, usize),
}

#[derive(Debug, Clone)]
pub struct Inst {
    /// The value it gives, if any.
    pub id: Option<usize>,
    pub ty: usize,
    pub op: Op,
}

#[derive(Debug, Clone)]
pub enum End {
    Return,
    Jump(usize),
    /// Condition, then, else.
    Branch(usize, usize, usize),
}

#[derive(Debug, Clone)]
pub struct Block {
    pub insts: Vec<Inst>,
    pub end: End,
}

/// A variable: an array of dwords shared by the thread group, or a constant.
#[derive(Debug)]
pub struct Global {
    pub len: usize,
    pub init: Option<usize>,
}

#[derive(Debug, Default)]
pub struct Module {
    pub types: Vec<Type>,
    /// By value id, which they have the first of.
    pub globals: Vec<Global>,
    /// The name of every function, by value id.
    pub functions: Vec<(usize, String)>,
    /// (type, constant), the first with the id `first_constant`.
    pub constants: Vec<(usize, Constant)>,
    pub first_constant: usize,
    /// The type of every value.
    pub value_types: Vec<usize>,
    pub blocks: Vec<Block>,
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn fixed(&mut self, width: usize) -> u64 {
        let mut value = 0;
        for i in 0..width {
            let bit = self.data[self.at / 8] >> (self.at % 8) & 1;
            value |= u64::from(bit) << i;
            self.at += 1;
        }
        value
    }

    fn variable(&mut self, width: usize) -> u64 {
        let more = 1 << (width - 1);
        let (mut value, mut shift) = (0, 0);
        loop {
            let piece = self.fixed(width);
            value |= (piece & (more - 1)) << shift;
            shift += width - 1;
            if piece & more == 0 {
                return value;
            }
        }
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(32);
    }
}

/// One entry of a block: a record, or a block inside it.
enum Item {
    Record(u64, Vec<u64>),
    Block(u64, Vec<Item>),
}

/// The items up to the block's end, or the data's for the outermost.
fn items(bits: &mut Bits<'_>, width: usize, outermost: bool) -> Vec<Item> {
    let mut all = Vec::new();
    loop {
        if outermost && bits.at + 32 > bits.data.len() * 8 {
            return all;
        }
        match bits.fixed(width) {
            0 => {
                bits.align();
                return all;
            }
            1 => {
                let id = bits.variable(8);
                let inner = bits.variable(4) as usize;
                bits.align();
                let words = bits.fixed(32) as usize;
                let start = bits.at;
                all.push(Item::Block(id, items(bits, inner, false)));
                assert_eq!(bits.at, start + words * 32, "a block's length");
                if outermost {
                    return all;
                }
            }
            3 => {
                let code = bits.variable(6);
                let count = bits.variable(6);
                all.push(Item::Record(
                    code,
                    (0..count).map(|_| bits.variable(6)).collect(),
                ));
            }
            id => panic!("abbreviation {id}"),
        }
    }
}

/// A number with its sign in the lowest bit.
fn signed(v: u64) -> i64 {
    if v & 1 == 0 {
        (v >> 1) as i64
    } else if v == 1 {
        i64::MIN
    } else {
        -((v >> 1) as i64)
    }
}

impl Module {
    pub fn read(container: &[u8]) -> Module {
        let container = Container::parse(container).expect("a container");
        let part = container.part(FourCC::DXIL).expect("a DXIL part").data;
        // The program header: its bitcode's offset counts from its magic.
        let word = |at: usize| u32::from_le_bytes(part[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(&part[8..12], b"DXIL");
        let code = &part[8 + word(16)..][..word(20)];
        assert_eq!(&code[..4], b"BC\xC0\xDE");
        let mut bits = Bits { data: code, at: 32 };
        let mut module = Module::default();
        for item in items(&mut bits, 2, true) {
            if let Item::Block(8, inner) = item {
                module.module(inner);
            }
        }
        module
    }

    fn module(&mut self, all: Vec<Item>) {
        let mut body = None;
        let mut names = Vec::new();
        for item in all {
            match item {
                Item::Block(17, types) => self.types(types),
                Item::Record(7, r) => {
                    let Type::Array(len, of) = self.types[r[0] as usize] else {
                        panic!("a global")
                    };
                    assert_eq!(self.types[of], Type::Int(32), "a global's elements");
                    let init = (r[2] != 0).then(|| r[2] as usize - 1);
                    self.globals.push(Global { len, init });
                    self.value_types.push(usize::MAX);
                }
                Item::Record(8, r) => {
                    self.functions.push((self.value_types.len(), String::new()));
                    self.value_types.push(r[0] as usize);
                }
                Item::Block(11, constants) => self.constants(constants),
                Item::Block(14, symbols) => names = symbols,
                Item::Block(12, b) => {
                    assert!(body.replace(b).is_none(), "one function has a body");
                }
                _ => {}
            }
        }
        for item in names {
            if let Item::Record(1, r) = item
                && let Some(f) = self.functions.iter_mut().find(|f| f.0 == r[0] as usize)
            {
                f.1 = r[1..].iter().map(|&c| c as u8 as char).collect();
            }
        }
        self.body(body.expect("a function body"));
    }

    fn types(&mut self, all: Vec<Item>) {
        for item in all {
            let Item::Record(code, r) = item else {
                continue;
            };
            let t = |i: usize| r[i] as usize;
            self.types.push(match code {
                // The number of types, and a struct's name.
                1 | 19 => continue,
                2 => Type::Void,
                3 => Type::Float,
                4 => Type::Double,
                7 => Type::Int(r[0] as u32),
                8 => Type::Pointer,
                11 => Type::Array(t(0), t(1)),
                18 | 20 => Type::Struct(r[1..].iter().map(|&f| f as usize).collect()),
                21 => Type::Function(t(1)),
                code => panic!("type record {code}"),
            });
        }
    }

    fn constants(&mut self, all: Vec<Item>) {
        self.first_constant = self.value_types.len();
        let mut ty = usize::MAX;
        for item in all {
            let Item::Record(code, r) = item else {
                continue;
            };
            let constant = match code {
                1 => {
                    ty = r[0] as usize;
                    continue;
                }
                2 => Constant::Bits(0),
                3 => Constant::Undefined,
                4 => {
                    let Type::Int(bits) = self.types[ty] else {
                        panic!("an integer's type")
                    };
                    Constant::Bits(signed(r[0]) as u64 & u64::MAX >> (64 - bits))
                }
                6 => Constant::Bits(r[0]),
                7 => Constant::Aggregate(r.iter().map(|&i| i as usize).collect()),
                code => panic!("constant record {code}"),
            };
            self.constants.push((ty, constant));
            self.value_types.push(ty);
        }
    }

    fn body(&mut self, all: Vec<Item>) {
        let records: Vec<(u64, Vec<u64>)> = all
            .into_iter()
            .map(|item| match item {
                Item::Record(code, r) => (code, r),
                Item::Block(id, _) => panic!("block {id} in a function"),
            })
            .collect();
        // Types of values used before they are defined (phis) are not
        // needed to read the records.
        let find = |types: &[Type], t: Type| types.iter().position(|x| *x == t);
        let mut insts = Vec::new();
        for (code, r) in &records[1..] {
            let next = self.value_types.len();
            let v = |i: usize| next - r[i] as usize;
            let type_of = |id: usize| self.value_types[id];
            let (ty, op) = match code {
                10 => {
                    self.blocks.push(Block {
                        insts: std::mem::take(&mut insts),
                        end: End::Return,
                    });
                    continue;
                }
                11 => {
                    let end = match r.len() {
                        1 => End::Jump(r[0] as usize),
                        _ => End::Branch(v(2), r[0] as usize, r[1] as usize),
                    };
                    self.blocks.push(Block {
                        insts: std::mem::take(&mut insts),
                        end,
                    });
                    continue;
                }
                2 => (type_of(v(0)), Op::Binary(v(0), v(1), r[2])),
                3 => (r[1] as usize, Op::Cast(v(0), r[2])),
                28 => {
                    let i1 = find(&self.types, Type::Int(1)).expect("i1");
                    (i1, Op::Compare(v(0), v(1), r[2]))
                }
                29 => (type_of(v(0)), Op::Select(v(2), v(0), v(1))),
                26 => {
                    let field = r[1] as usize;
                    let ty = match &self.types[type_of(v(0))] {
                        Type::Struct(fields) => fields[field],
                        Type::Array(_, of) => *of,
                        t => panic!("a part of {t:?}"),
                    };
                    (ty, Op::Extract(v(0), field))
                }
                34 => {
                    let Type::Function(ret) = self.types[r[2] as usize] else {
                        panic!("a call")
                    };
                    (ret, Op::Call(v(3), (4..r.len()).map(v).collect()))
                }
                16 => {
                    let ways = r[1..]
                        .chunks(2)
                        .map(|w| ((next as i64 - signed(w[0])) as usize, w[1] as usize));
                    (r[0] as usize, Op::Phi(ways.collect()))
                }
                43 => {
                    let ty = find(&self.types, Type::Pointer).expect("a pointer type");
                    assert_eq!(r.len(), 5, "an element of an array");
                    (ty, Op::Element(v(2), v(4)))
                }
                20 => (r[1] as usize, Op::Load(v(0))),
                44 => (
                    find(&self.types, Type::Void).expect("void"),
                    Op::Store(v(0), v(1)),
                ),
                38 => (type_of(v(1)), Op::Atomic(v(0), v(1), r[2])),
                46 => {
                    let pair = self.types.iter().position(|t| {
                        matches!(t, Type::Struct(f) if f.len() == 2 && f[0] == type_of(v(2))
                            && self.types[f[1]] == Type::Int(1))
                    });
                    (pair.expect("{i32, i1}"), Op::Exchange(v(0), v(1), v(2)))
                }
                code => panic!("instruction record {code}"),
            };
            let id = (self.types[ty] != Type::Void).then_some(next);
            if id.is_some() {
                self.value_types.push(ty);
            }
            insts.push(Inst { id, ty, op });
        }
        assert_eq!(
            self.blocks.len(),
            records[0].1[0] as usize,
            "the number of blocks"
        );
        assert!(insts.is_empty(), "instructions behind the last block's end");
    }

    pub fn function(&self, id: usize) -> &str {
        &self
            .functions
            .iter()
            .find(|f| f.0 == id)
            .expect("a function")
            .1
    }
}
