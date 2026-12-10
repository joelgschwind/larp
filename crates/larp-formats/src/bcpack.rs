//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 255 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file.
//!
//! Streams decode while the title waits for its textures, so the two stages
//! keep to straight-line code: all lanes advance at once and input is handed
//! out with bit masks, and the blocks are summed a word at a time.

use std::fmt;
use std::sync::LazyLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(&'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;

/// The format's constants, little-endian without padding: 128 x 9 u16 model
/// frequencies (per bucket, the frequency of each of its symbols), the rank
/// tables (BC1 256 B, BC3 alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B),
/// 512 u16 BC7 control words, then 255 dictionary entries per format in
/// format order: BC1 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H
/// (u8 mode, 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8,
/// 32 i16).
const TABLES: &[u8; TABLES_SIZE] = include_bytes!("bcpack-tables.bin");

const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// What decides this decoder's output: its source and its tables. The
/// storage module's store of decoded results is valid only for the decoder
/// that filled it, and is emptied when either changes. The tests are in a
/// file of their own so that a change to them empties nothing.
pub const IDENTITY: [&[u8]; 2] = [include_bytes!("bcpack.rs"), TABLES];

/// The blocks a reference can reach, by block number modulo 256. Before block
/// 0 it holds the dictionary (blocks -1 to -255), and the slot of the block
/// being decoded, which reference 0 names, is zero.
type History<T> = Box<[T; 256]>;

struct Tables {
    models: Box<[Model; MODELS]>,
    /// Index residuals by symbol, as [`Plain::ix`] holds them: the colour
    /// ones for the quad at pixel 0, the alpha ones for pixels 0 and 1.
    rank1: [u32; 256],
    rank3a: [u8; 64],
    rank3c: [u32; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc7: [Bc7Shape; 32],
    history1: History<Plain>,
    history3: History<Plain>,
    history4: History<Plain>,
    history5: History<Plain>,
    history6: History<Bc6>,
    history7: History<Bc7>,
}

static BUILTIN: LazyLock<Tables> = LazyLock::new(|| Tables::parse(TABLES));

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self
            .0
            .split_first_chunk()
            .expect("the tables' size is fixed");
        self.0 = rest;
        *head
    }
    fn words<const N: usize>(&mut self) -> [u16; N] {
        std::array::from_fn(|_| u16::from_le_bytes(self.bytes()))
    }
}

/// A fresh history: `entry` gives the dictionary's blocks from -1 back.
fn history<T: Copy + Default>(mut entry: impl FnMut() -> T) -> History<T> {
    let mut blocks = Box::new([T::default(); 256]);
    blocks[1..]
        .iter_mut()
        .rev()
        .for_each(|block| *block = entry());
    blocks
}

impl Tables {
    fn parse(bytes: &[u8; TABLES_SIZE]) -> Tables {
        let mut r = Reader(bytes);
        let mut models = Box::new([const { Model::EMPTY }; MODELS]);
        for (m, model) in models.iter_mut().enumerate() {
            // Model 16 g + shape has g + 2 buckets.
            *model = Model::new(&r.words::<BUCKETS>()[..m / 16 + 2]);
        }
        // Four 2-bit indices: pixels 0, 1, 4 and 5.
        let quads = |rank: [u8; 256]| rank.map(|v| u32::from(v & 15) | u32::from(v >> 4) << 8);
        // Two 3-bit indices in the nibbles.
        let pairs = |rank: [u8; 64]| rank.map(|v| v & 7 | (v >> 4 & 7) << 3);
        let rank1 = quads(r.bytes());
        let rank3a = pairs(r.bytes());
        let rank3c = quads(r.bytes());
        let rank4 = pairs(r.bytes());
        let rank5 = pairs(r.bytes());
        let ctrl7 = r.words();
        let mut plain = |f: &PlainFormat, ends: usize| {
            history(|| {
                let mut ep = [0; 8];
                ep[..ends].fill_with(|| r.bytes::<1>()[0]);
                let mut ix = [0; 2];
                for (word, &top) in ix.iter_mut().zip(f.tops).filter(|(_, top)| **top != 0) {
                    let bits = top.trailing_zeros() + 1;
                    for p in 0..16 {
                        *word |= (u64::from(r.bytes::<1>()[0]) & ((1 << bits) - 1)) << (p * bits);
                    }
                }
                Plain {
                    ep: u64::from_le_bytes(ep) & f.ends,
                    ix,
                }
            })
        };
        let history1 = plain(&BC1, 6);
        let history3 = plain(&BC3, 8);
        let history4 = plain(&BC4, 2);
        let history5 = plain(&BC5, 4);
        let history6 = history(|| {
            // The endpoint entry's mode byte plays no part in decoding.
            r.bytes::<1>();
            let ep = r.words();
            let [mode] = r.bytes();
            Bc6 {
                ep,
                ix: aligned(r.words(), bc6_index_bits(mode)),
            }
        });
        let history7 = history(|| {
            let [ctrl] = r.words();
            let ep = std::array::from_fn(|_| r.words());
            let bits: [u8; 2] = r.bytes();
            // The 32 index slots follow the widths. The first word holds the
            // widths again in all entries but the first, yet the console's
            // decoder (GDK BCPack.dll, compared byte for byte on the title's
            // streams) takes it as pixel 0's index. The last word spills into
            // set 1, which no entry uses (0 bits).
            Bc7 {
                subsets: subsets(ctrl),
                ep,
                ix: bits.map(|bits| aligned(r.words(), bits)),
            }
        });
        Tables {
            models,
            rank1,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc7: std::array::from_fn(|k| Bc7Shape::new(k as u16)),
            history1,
            history3,
            history4,
            history5,
            history6,
            history7,
        }
    }
}

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored. A stream that runs out or is corrupt is an error,
/// with the blocks before it written.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let t = &*BUILTIN;
    match bc {
        1 => blocks(
            [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7],
            src,
            dst,
            &t.history1,
            |s: &[u8; 12], ep, ix, out| {
                let colour = quads(&t.rank1, [s[8], s[9], s[10], s[11]]);
                let v = Plain::sum(
                    &BC1,
                    [s[2], s[3], s[4], s[5], s[6], s[7], 0, 0],
                    [colour, 0],
                    ep,
                    ix,
                );
                *out = bc1_colour(v.ep, v.ix[0]).to_le_bytes();
                Ok(v)
            },
        ),
        3 => blocks(
            [3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7],
            src,
            dst,
            &t.history3,
            |s: &[u8; 24], ep, ix, out| {
                // Colour lanes carry each channel's two endpoints together.
                let ends = [s[14], s[16], s[18], s[15], s[17], s[19], s[4], s[5]];
                let indices = [
                    pairs(&t.rank3a, &s[6..14]),
                    quads(&t.rank3c, [s[20], s[21], s[22], s[23]]),
                ];
                let v = Plain::sum(&BC3, ends, indices, ep, ix);
                *out = halves(bc4_alpha(v.ep >> 48, v.ix[0]), bc1_colour(v.ep, v.ix[1]));
                Ok(v)
            },
        ),
        4 => blocks(
            [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5],
            src,
            dst,
            &t.history4,
            |s: &[u8; 12], ep, ix, out| {
                let ends = [s[2], s[3], 0, 0, 0, 0, 0, 0];
                let v = Plain::sum(&BC4, ends, [pairs(&t.rank4, &s[4..12]), 0], ep, ix);
                *out = bc4_alpha(v.ep, v.ix[0]).to_le_bytes();
                Ok(v)
            },
        ),
        5 => blocks(
            [3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5],
            src,
            dst,
            &t.history5,
            |s: &[u8; 24], ep, ix, out| {
                let ends = [s[4], s[5], s[6], s[7], 0, 0, 0, 0];
                let indices = [pairs(&t.rank5, &s[8..16]), pairs(&t.rank5, &s[16..24])];
                let v = Plain::sum(&BC5, ends, indices, ep, ix);
                *out = halves(bc4_alpha(v.ep, v.ix[0]), bc4_alpha(v.ep >> 16, v.ix[1]));
                Ok(v)
            },
        ),
        6 => blocks(
            [3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4],
            src,
            dst,
            &t.history6,
            bc6,
        ),
        7 => blocks(
            [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4],
            src,
            dst,
            &t.history7,
            |s, ep, ix, out| bc7(t, s, ep, ix, out),
        ),
        _ => Err(Error("unsupported BC format")),
    }
}

/// Decodes the lanes of `widths` into a record of `S` symbols per block of
/// `B` bytes (one or two per lane, a lane's side by side), and has `block`
/// turn each record into the block, given the blocks its endpoints and its
/// indices build on.
fn blocks<const N: usize, const S: usize, const B: usize, T: Copy + Default>(
    widths: [u8; N],
    src: &[u8],
    dst: &mut [u8],
    dictionary: &History<T>,
    block: impl Fn(&[u8; S], &T, &T, &mut [u8; B]) -> Result<T, Error>,
) -> Result<(), Error> {
    let (dst, []) = dst.as_chunks_mut::<B>() else {
        return Err(Error("destination is not a whole number of blocks"));
    };
    if dst.is_empty() {
        return Err(Error("destination is not a whole number of blocks"));
    }
    let mut lanes = Lanes::new(&BUILTIN.models, widths, src);
    let mut history = dictionary.clone();
    let mut record = [0; S];
    for (i, out) in dst.iter_mut().enumerate() {
        for k in 0..S / N {
            let row = lanes.next()?;
            for (to, symbol) in record[k..].iter_mut().step_by(S / N).zip(row) {
                *to = symbol;
            }
        }
        let pair = |k: usize| {
            if S == N {
                record[k]
            } else {
                interleave(record[2 * k], record[2 * k + 1]) as u8
            }
        };
        let (delta, ix) = (pair(0), pair(1));
        let ep = ix.wrapping_add((delta >> 1) ^ (delta & 1).wrapping_neg());
        let i = i as u8;
        history[usize::from(i)] = T::default();
        let back = |r: u8| &history[usize::from(i.wrapping_sub(r))];
        let decoded = block(&record, back(ep), back(ix), out)?;
        history[usize::from(i)] = decoded;
    }
    Ok(())
}

// Lanes.

/// The symbols of one bucket, all of one frequency. A slot's symbol is
/// `first + (slot - start) / freq`.
#[derive(Clone, Copy)]
struct Bucket {
    start: u32,
    freq: u32,
    /// `ceil(2^31 / freq)`, for the division; 0 in a bucket of one symbol.
    reciprocal: u32,
    first: u32,
}

/// A static model: the 65536 slots cut into buckets.
#[repr(align(512))]
struct Model {
    /// The bucket of the first slot of each 256-slot window: the search for a
    /// slot's bucket starts there and seldom moves on.
    window: [u8; 256],
    /// Starts ascend; past the model's last bucket they are out of reach.
    buckets: [Bucket; 16],
}

impl Model {
    const EMPTY: Model = Model {
        window: [0; 256],
        buckets: [Bucket {
            start: 1 << 16,
            freq: 0,
            reciprocal: 0,
            first: 0,
        }; 16],
    };

    /// Bucket 0 holds symbol 0, bucket b > 0 the next 2^(b-1) symbols.
    fn new(frequencies: &[u16]) -> Model {
        let mut model = Model::EMPTY;
        let mut start = 0;
        for (b, (bucket, &freq)) in model.buckets.iter_mut().zip(frequencies).enumerate() {
            let freq = u32::from(freq);
            *bucket = match b {
                // Slot 0 is never used: symbol 0 owns one slot less.
                0 => Bucket {
                    start: 1,
                    freq: freq - 1,
                    reciprocal: 0,
                    first: 0,
                },
                1 => Bucket {
                    start,
                    freq,
                    reciprocal: 0,
                    first: 1,
                },
                _ => Bucket {
                    start,
                    freq,
                    reciprocal: (1u32 << 31).div_ceil(freq),
                    first: 1 << (b - 1),
                },
            };
            start += freq << b.saturating_sub(1);
        }
        for (window, b) in model.window.iter_mut().enumerate() {
            let slot = (window as u32) << 8;
            *b = model.buckets[1..]
                .iter()
                .filter(|bucket| bucket.start <= slot)
                .count() as u8;
        }
        model
    }

    /// The symbol a state above [`LOW`] holds, and the state without it.
    #[inline(always)]
    fn decode(&self, x: u32) -> (u32, u32) {
        let slot = x & 0xffff;
        let mut b = usize::from(self.window[(slot >> 8) as usize]);
        while self.buckets[(b + 1) & 15].start <= slot {
            b += 1;
        }
        let bucket = &self.buckets[b & 15];
        let offset = slot.wrapping_sub(bucket.start);
        let nth = ((u64::from(offset) * u64::from(bucket.reciprocal)) >> 31) as u32;
        let rest = (x >> 16)
            .wrapping_sub(nth)
            .wrapping_mul(bucket.freq)
            .wrapping_add(offset);
        (bucket.first + nth, rest)
    }
}

/// What a lane's next byte is, outside a payload.
#[derive(Clone, Copy)]
enum Field {
    Header,
    Length,
    LengthHigh,
}

/// What a lane knows of its fragment, beside the state in [`Lanes`].
#[derive(Clone, Copy)]
struct Fragment {
    /// Symbol bits - 1 at the full alphabet, 3 to 7.
    width: u8,
    next: Field,
    long: bool,
    /// The state starts from 0 after this fragment.
    reset: bool,
}

/// Lane `j`'s bit in the masks of [`Lanes`].
const BIT: [u32; 16] = {
    let mut bits = [0; 16];
    let mut j = 0;
    while j < 16 {
        bits[j] = 1 << j;
        j += 1;
    }
    bits
};

/// `N` lanes and the schedule between them. Each round every lane that is not
/// held back takes its latched byte and decodes at most one symbol; then, in
/// lane order, those that need a byte latch the next of the input, at most 8
/// between them. A lane is held back when it got no byte for that limit, or
/// when its symbol is for a row later than the one being filled.
///
/// Inside a round only the input ties the lanes together, so the states
/// advance in loops without branches, and the rest is sums over sets of lanes
/// (`u32` masks, bit `j` for lane `j`).
struct Lanes<'a, const N: usize> {
    models: &'a [Model; MODELS],
    input: &'a [u8],
    x: [u32; N],
    /// Payload bytes the state has not taken yet.
    left: [u32; N],
    /// The byte each lane read ahead. The entry after the lanes takes the
    /// input bytes that no lane asked for.
    latch: [u32; 32],
    model: [u8; N],
    fragment: [Fragment; N],
    symbol: [u32; N],
    /// Lanes inside a payload, with a latched byte, in want of one, held
    /// back, and with a symbol not delivered.
    payload: u32,
    latched: u32,
    need: u32,
    held: u32,
    decoded: u32,
}

impl<'a, const N: usize> Lanes<'a, N> {
    const ALL: u32 = (1 << N) - 1;

    fn new(models: &'a [Model; MODELS], widths: [u8; N], input: &'a [u8]) -> Self {
        Lanes {
            models,
            input,
            x: [0; N],
            left: [0; N],
            latch: [0; 32],
            model: [0; N],
            fragment: widths.map(|width| Fragment {
                width,
                next: Field::Header,
                long: false,
                reset: false,
            }),
            symbol: [0; N],
            payload: 0,
            latched: 0,
            need: Self::ALL,
            held: 0,
            decoded: 0,
        }
    }

    /// The next symbol of every lane.
    fn next(&mut self) -> Result<[u8; N], Error> {
        let mut row = [0u32; N];
        let (mut done, mut idle) = (0, 0);
        while done != Self::ALL {
            self.step();
            let waiting = self.decoded & done;
            let read = self.read(waiting);
            let deliver = self.decoded & !self.held;
            self.decoded &= self.held;
            for j in 0..N {
                row[j] = if deliver & BIT[j] != 0 {
                    self.symbol[j]
                } else {
                    row[j]
                };
            }
            done |= deliver;
            // Nothing read and nothing delivered for a few rounds: no lane can go on.
            idle = if read || deliver != 0 { 0 } else { idle + 1 };
            if idle > 3 {
                return Err(Error("the stream ends early or is corrupt"));
            }
        }
        Ok(row.map(|symbol| symbol as u8))
    }

    /// Lets every lane not held back take its latched byte and decode at most
    /// one symbol.
    #[inline(always)]
    fn step(&mut self) {
        let active = self.payload & !self.held;
        let ready = active & self.latched;
        let fields = Self::ALL & !self.payload & !self.held & self.latched;
        // Each pass writes arrays of its own: a lane's word kept in place "unless
        // the lane takes part" compiles to a branch per lane, which nothing
        // predicts, where these compile to vector code.
        let (old, latch) = (self.x, self.latch);
        let (mut x, mut left) = ([0; N], [0; N]);
        let (mut took, mut above, mut empty) = (0, 0, 0);
        for j in 0..N {
            let take = (old[j] < LOW) & (ready & BIT[j] != 0);
            x[j] = if take { old[j] << 8 | latch[j] } else { old[j] };
            left[j] = self.left[j].wrapping_sub(u32::from(take));
            took |= if take { BIT[j] } else { 0 };
            above |= if x[j] > LOW { BIT[j] } else { 0 };
            empty |= if left[j] == 0 { BIT[j] } else { 0 };
        }
        self.left = left;
        // Every lane looks its state up; the ones that may not decode drop it.
        let (mut symbol, mut rest) = ([0; N], [0; N]);
        for j in 0..N {
            (symbol[j], rest[j]) = self.models[usize::from(self.model[j]) % MODELS].decode(x[j]);
        }
        let decodes = active & above;
        let last = self.symbol;
        for j in 0..N {
            let decodes = decodes & BIT[j] != 0;
            self.x[j] = if decodes { rest[j] } else { x[j] };
            self.symbol[j] = if decodes { symbol[j] } else { last[j] };
        }
        self.decoded |= decodes;
        self.latched &= !took;
        self.need = self.need & !active | active & !empty & !self.latched;
        // A state at or below 2^24 with no bytes left ends the fragment. (At
        // exactly 2^24 with bytes left the lane neither reads nor decodes
        // again; only one that has delivered its symbols may end up there.)
        let ended = active & !above & empty;
        if ended | fields != 0 {
            self.between_payloads(ended, took, fields);
        }
    }

    /// Ends the fragments of the lanes `ended`, and has the lanes `fields`
    /// take their latched byte as a header or length.
    #[cold]
    fn between_payloads(&mut self, ended: u32, took: u32, fields: u32) {
        for j in 0..N {
            let bit = BIT[j];
            let fragment = &mut self.fragment[j];
            if ended & bit != 0 {
                self.payload &= !bit;
                self.need |= bit & !self.latched;
                fragment.next = Field::Header;
                if fragment.reset {
                    self.x[j] = 0;
                } else if took & bit != 0 {
                    // A byte taken in this round does not reach the carried state.
                    self.x[j] >>= 8;
                }
            }
            if fields & bit != 0 {
                self.latched &= !bit;
                self.need |= bit;
                let byte = self.latch[j];
                match fragment.next {
                    Field::Header => {
                        // The top two bits shrink the alphabet.
                        let group = fragment.width - (byte >> 6) as u8;
                        self.model[j] = group * 16 + (byte & 15) as u8;
                        fragment.reset = byte & 0x10 != 0;
                        fragment.long = byte & 0x20 != 0;
                        fragment.next = Field::Length;
                    }
                    Field::Length if fragment.long => {
                        self.left[j] = byte;
                        fragment.next = Field::LengthHigh;
                    }
                    Field::Length => {
                        self.left[j] = byte + 1;
                        self.payload |= bit;
                    }
                    Field::LengthHigh => {
                        self.left[j] = (byte << 8 | self.left[j]) + 257;
                        self.payload |= bit;
                    }
                }
            }
        }
    }

    /// Hands input to the lanes that need it, except those `waiting` for the
    /// row, and settles which are held back. Whether any byte was read.
    #[inline(always)]
    fn read(&mut self, waiting: u32) -> bool {
        const NO_LANE: u32 = 1 << 16;
        let want = self.need & !waiting;
        let mut over = want | NO_LANE;
        let mut latch = |byte: u8| {
            self.latch[over.trailing_zeros() as usize % 32] = byte.into();
            over = over & (over - 1) | NO_LANE;
        };
        let wanted = want.count_ones() as usize;
        if let Some(bytes) = self.input.first_chunk::<ROUND_BYTES>() {
            bytes.iter().for_each(|&byte| latch(byte));
            over &= !NO_LANE;
            self.held = waiting | over;
        } else {
            // Past the end nothing arrives, and the limit holds no lane back;
            // in a valid stream only finished lanes ask there.
            self.input.iter().for_each(|&byte| latch(byte));
            over &= !NO_LANE;
            self.held = waiting;
        }
        self.latched |= want & !over;
        let read = wanted.min(ROUND_BYTES).min(self.input.len());
        self.input = &self.input[read..];
        read != 0
    }
}

// Blocks.

/// Bits 0-7 of a byte on the even bits of a word.
const SPREAD: [u16; 256] = {
    let mut table = [0; 256];
    let mut v = 0;
    while v < 256 {
        let mut k = 0;
        while k < 8 {
            table[v] |= ((v >> k & 1) << (2 * k)) as u16;
            k += 1;
        }
        v += 1;
    }
    table
};

/// The bits of two symbols in turn, the first on the even bits.
fn interleave(a: u8, b: u8) -> u16 {
    SPREAD[usize::from(a)] | SPREAD[usize::from(b)] << 1
}

/// Zigzag residual: 0, -1, 1, -2, ...
const fn zigzag(v: u16) -> u16 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// A field at the top of each 16-bit word, so that a plain sum wraps at the
/// field's width whatever that is: `v` at `bits` bits.
fn aligned(v: [u16; 16], bits: u8) -> [u16; 16] {
    v.map(|v| if bits == 0 { 0 } else { v << (16 - bits) })
}

/// Bit writer for one 16-byte block, from the lowest bit up.
#[derive(Default)]
struct Bits {
    words: [u64; 2],
    word: usize,
    at: u32,
}

impl Bits {
    /// The low `n` (below 64) bits of `value`.
    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        let value = value & ((1 << n) - 1);
        self.words[self.word & 1] |= value << self.at;
        self.at += n;
        if self.at >= 64 && self.word == 0 {
            self.word = 1;
            self.at -= 64;
            self.words[1] = value >> (n - self.at);
        }
    }

    fn block(&self) -> [u8; 16] {
        halves(self.words[0], self.words[1])
    }
}

fn halves(low: u64, high: u64) -> [u8; 16] {
    (u128::from(high) << 64 | u128::from(low)).to_le_bytes()
}

// BC1, BC3, BC4 and BC5.

/// Endpoints and indices of a block with one mode: small unsigned values,
/// summed modulo their own width, many to a word.
#[derive(Clone, Copy, Default)]
struct Plain {
    /// One endpoint value per byte: colour R G B of both ends, then alpha; or
    /// both ends of each alpha.
    ep: u64,
    /// The 16 indices of each half from bit 0 up, 2 bits (colour) or 3.
    ix: [u64; 2],
}

/// The fields of a format's [`Plain`].
struct PlainFormat {
    /// The bits the endpoints use.
    ends: u64,
    /// The top bit of every index field, per half.
    tops: &'static [u64; 2],
}

const COLOUR_ENDS: u64 = 0x1f_3f_1f_1f_3f_1f;
const COLOUR_TOPS: u64 = 0xaaaa_aaaa;
const ALPHA_TOPS: u64 = 0o4444_4444_4444_4444;

const BC1: PlainFormat = PlainFormat {
    ends: COLOUR_ENDS,
    tops: &[COLOUR_TOPS, 0],
};
const BC3: PlainFormat = PlainFormat {
    ends: 0xffff << 48 | COLOUR_ENDS,
    tops: &[ALPHA_TOPS, COLOUR_TOPS],
};
const BC4: PlainFormat = PlainFormat {
    ends: 0xffff,
    tops: &[ALPHA_TOPS, 0],
};
const BC5: PlainFormat = PlainFormat {
    ends: 0xffff_ffff,
    tops: &[ALPHA_TOPS, ALPHA_TOPS],
};

/// Adds the fields of two words, each modulo its width. `tops` has the top
/// bit of every field, which is added without its carry.
fn add_fields(a: u64, b: u64, tops: u64) -> u64 {
    ((a & !tops) + (b & !tops)) ^ ((a ^ b) & tops)
}

impl Plain {
    /// The residuals (`ends` zigzag-coded) on top of the references.
    #[inline(always)]
    fn sum(f: &PlainFormat, ends: [u8; 8], indices: [u64; 2], ep: &Plain, ix: &Plain) -> Plain {
        const LOWEST: u64 = 0x0101_0101_0101_0101;
        let v = u64::from_le_bytes(ends);
        let ends = (v >> 1 & !(LOWEST << 7)) ^ ((v & LOWEST) * 0xff);
        Plain {
            ep: add_fields(ends, ep.ep, LOWEST << 7) & f.ends,
            ix: std::array::from_fn(|h| add_fields(indices[h], ix.ix[h], f.tops[h])),
        }
    }
}

/// 2-bit index residuals: one symbol per 2x2 quad.
fn quads(rank: &[u32; 256], s: [u8; 4]) -> u64 {
    let [a, b, c, d] = s.map(|symbol| rank[usize::from(symbol)]);
    u64::from(a | b << 4 | c << 16 | d << 20)
}

/// 3-bit index residuals: one symbol per two pixels in raster order.
fn pairs(rank: &[u8; 64], s: &[u8]) -> u64 {
    s.iter().rev().fold(0, |v, &symbol| {
        v << 6 | u64::from(rank[usize::from(symbol) % 64])
    })
}

/// Indices along the endpoint line to the block's codes, where the second
/// end has code 1 and the steps between follow it: all one up, the last
/// wrapping to 0, then the two ends (the codes below 2) swapped.
fn codes(ix: u64, tops: u64, bits: u32) -> u64 {
    let ones = tops >> (bits - 1);
    let up = add_fields(ix, ones, tops);
    let middle = if bits == 2 {
        up >> 1
    } else {
        up >> 1 | up >> 2
    };
    up ^ (ones & !middle)
}

fn bc1_colour(ep: u64, ix: u64) -> u64 {
    let [r0, g0, b0, r1, g1, b1, ..] = ep.to_le_bytes().map(u64::from);
    let (c0, c1) = (r0 << 11 | g0 << 5 | b0, r1 << 11 | g1 << 5 | b1);
    c0 | c1 << 16 | codes(ix, COLOUR_TOPS, 2) << 32
}

/// The endpoints are kept 128 below their stored value.
fn bc4_alpha(ep: u64, ix: u64) -> u64 {
    (ep & 0xffff) ^ 0x8080 | codes(ix, ALPHA_TOPS, 3) << 16
}

// Indices of BC6H and BC7.

/// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
const NIBBLES: [[u16; 2]; 256] = {
    let mut table = [[0; 2]; 256];
    let mut v = 0;
    while v < 256 {
        let mut k = 0;
        while k < 8 {
            table[v][k % 2] |= ((v >> k & 1) << (k / 2)) as u16;
            k += 1;
        }
        table[v] = [zigzag(table[v][0]), zigzag(table[v][1])];
        v += 1;
    }
    table
};

/// The residuals of two pixels per symbol, at `bits` bits on top of the
/// reference's indices; both [`aligned`].
#[inline(always)]
fn add_indices(symbols: [u8; 8], bits: u32, reference: &[u16; 16]) -> [u16; 16] {
    let mut ix = [0; 16];
    for (k, (pair, symbol)) in ix
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(symbols)
        .enumerate()
    {
        let [even, odd] = NIBBLES[usize::from(symbol)];
        *pair = if k < 6 { [odd, even] } else { [even, odd] };
    }
    let (scale, mask) = field(bits);
    std::array::from_fn(|p| (ix[p].wrapping_mul(scale)).wrapping_add(reference[p]) & mask)
}

/// What aligns a field of `bits` (0 to 16) bits by multiplication, and the
/// bits it then takes. One of no bits stays 0.
const fn field(bits: u32) -> (u16, u16) {
    if bits == 0 {
        (0, 0)
    } else {
        (1 << (16 - bits), 0xffff << (16 - bits))
    }
}

/// Writes 16 indices of `bits` bits, those at `anchors` (ascending) without
/// their top bit.
#[inline(always)]
fn put_indices(w: &mut Bits, ix: &[u16; 16], bits: u32, anchors: &[u8]) {
    let mut v = ix
        .iter()
        .rev()
        .fold(0u64, |v, &ix| v << bits | u64::from(ix) >> (16 - bits));
    for &anchor in anchors.iter().rev() {
        let below = (1u64 << (u32::from(anchor) * bits + bits - 1)) - 1;
        v = v & below | v >> 1 & !below;
    }
    w.put(v, 16 * bits - anchors.len() as u32);
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u32; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

/// Modes whose endpoints share a lowest bit between the channels.
const fn pbits(mode: usize) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// The subsets a control word names; its other fields are the mode (bits
/// 0-2), the rotation (3-4), mode 4's index selector (5) and the partition
/// (8-13).
fn subsets(ctrl: u16) -> u8 {
    (ctrl as u8) >> 6
}

#[derive(Clone, Copy, Default)]
struct Bc7 {
    subsets: u8,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, at the top of their words.
    ep: [[u16; 8]; 3],
    /// Both index sets, [`aligned`].
    ix: [[u16; 16]; 2],
}

/// What a mode and a rotation (the low 5 bits of a control word) make of the
/// endpoints.
struct Bc7Shape {
    /// [`field`] of each of [`Bc7::ep`]'s columns.
    scale: [u16; 8],
    mask: [u16; 8],
    /// Per channel in the block's order: its first column, the shift down to
    /// the bits it stores itself, and their count.
    channels: [(u8, u8, u8); 4],
    /// The shift down to the p-bit, red's lowest.
    pbit: u32,
}

impl Bc7Shape {
    fn new(key: u16) -> Bc7Shape {
        let (mode, rotation) = (usize::from(key & 7), usize::from(key >> 3));
        let shared = u8::from(pbits(mode));
        let stored = BC7_BITS[mode];
        // The channel the rotation swaps alpha with has alpha's precision and
        // place in the block.
        let mut channel = [0, 1, 2, 3];
        if rotation != 0 {
            channel.swap(3, rotation - 1);
        }
        let mut precision = channel.map(|ch| stored[ch]);
        precision[0] += shared;
        let fields = precision.map(|bits| field(bits.into()));
        Bc7Shape {
            scale: std::array::from_fn(|c| fields[c / 2].0),
            mask: std::array::from_fn(|c| fields[c / 2].1),
            channels: std::array::from_fn(|k| (2 * channel[k] as u8, 16 - stored[k], stored[k])),
            pbit: 16 - u32::from(precision[0]),
        }
    }
}

#[inline(always)]
fn bc7(
    t: &Tables,
    s: &[u8; 32],
    ep_ref: &Bc7,
    ix_ref: &Bc7,
    out: &mut [u8; 16],
) -> Result<Bc7, Error> {
    let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
    if ctrl == 0 {
        return Err(Error("unused BC7 control code"));
    }
    let mode = usize::from(ctrl & 7);
    let shape = &t.bc7[usize::from(ctrl % 32)];
    let mut v = Bc7 {
        subsets: subsets(ctrl),
        ..Default::default()
    };
    let rows = usize::from(v.subsets);

    // The third subset takes the place of the first two's alpha.
    let mut stored = [
        [s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]],
        [s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19]],
        [s[20], s[21], s[10], s[11], s[18], s[19], 0, 0],
    ];
    if rows == 3 {
        stored[0][6..].fill(0);
        stored[1][6..].fill(0);
    }
    for (row, (ep, stored)) in v.ep.iter_mut().zip(&stored).take(rows).enumerate() {
        // Rows the reference lacks build on its first row.
        let base = &ep_ref.ep[if row < usize::from(ep_ref.subsets) {
            row
        } else {
            0
        }];
        for c in 0..8 {
            let residual = zigzag(stored[c].into()).wrapping_mul(shape.scale[c]);
            ep[c] = base[c].wrapping_add(residual) & shape.mask[c];
        }
    }
    let bits = BC7_INDEX[mode];
    v.ix[0] = add_indices(
        [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]],
        bits[0],
        &ix_ref.ix[0],
    );
    if bits[1] != 0 {
        v.ix[1] = add_indices(
            [s[12], s[13], s[14], s[15], s[16], s[17], s[20], s[21]],
            bits[1],
            &ix_ref.ix[1],
        );
    }

    let partition = usize::from(ctrl >> 8 & 63);
    let mut w = Bits::default();
    w.put(1 << mode, mode as u32 + 1);
    match mode {
        0 => w.put(partition as u64, 4),
        1 | 2 | 3 | 7 => w.put(partition as u64, 6),
        // The rotation, then mode 4's index selector.
        4 => w.put(u64::from(ctrl >> 3), 3),
        5 => w.put(u64::from(ctrl >> 3), 2),
        _ => {}
    }
    for (column, shift, n) in shape.channels {
        let column = usize::from(column % 8);
        let mut ends = 0;
        for ep in v.ep[..rows].iter().rev() {
            for end in [ep[column | 1], ep[column]] {
                ends = ends << n | u64::from(end) >> shift & ((1 << n) - 1);
            }
        }
        w.put(ends, 2 * rows as u32 * u32::from(n));
    }
    if pbits(mode) {
        for ep in &v.ep[..rows] {
            w.put(u64::from(ep[0]) >> shape.pbit, 1);
            // Mode 1 has one for both ends.
            if mode != 1 {
                w.put(u64::from(ep[1]) >> shape.pbit, 1);
            }
        }
    }
    match rows {
        2 => put_indices(&mut w, &v.ix[0], bits[0], &[0, ANCHOR2[partition]]),
        3 => {
            let (a, b) = (ANCHOR3A[partition], ANCHOR3B[partition]);
            put_indices(&mut w, &v.ix[0], bits[0], &[0, a.min(b), a.max(b)]);
        }
        _ => {
            if mode == 4 {
                put_indices(&mut w, &v.ix[1], bits[1], &[0]);
            }
            put_indices(&mut w, &v.ix[0], bits[0], &[0]);
            if mode == 5 {
                put_indices(&mut w, &v.ix[1], bits[1], &[0]);
            }
        }
    }
    *out = w.block();
    Ok(v)
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

#[derive(Clone, Copy, Default)]
struct Bc6 {
    /// R G B of endpoints 0-3, at the top of their words and biased.
    ep: [u16; 12],
    /// [`aligned`].
    ix: [u16; 16],
}

#[inline(always)]
fn bc6(s: &[u8; 32], ep_ref: &Bc6, ix_ref: &Bc6, out: &mut [u8; 16]) -> Result<Bc6, Error> {
    let mode = usize::from(s[30]) + 1;
    if mode > 14 {
        return Err(Error("BC6H mode out of range"));
    }
    let two = mode < 11;
    let precision = BC6_BITS[mode];
    // Endpoint 0 has the base precision, the others one per channel.
    let precision = |k: usize| u32::from(precision[if k < 3 { 0 } else { 1 + k % 3 }]);
    let mut ep = [0; 12];
    for (k, ep) in ep.iter_mut().enumerate() {
        let residual = match k {
            0..6 => interleave(s[4 + 2 * k], s[5 + 2 * k]),
            // Endpoints 2 and 3 in turn, channel by channel.
            _ => s[16 + 2 * (k % 3) + k / 9].into(),
        };
        // The reference is cut by the mask after the sum.
        let (scale, mask) = field(precision(k));
        *ep = ep_ref.ep[k].wrapping_add(zigzag(residual).wrapping_mul(scale)) & mask;
    }
    if !two {
        // What a later block builds on where this one has nothing.
        for c in 0..3 {
            ep[6 + c] = (ep[c] >> (16 - precision(0))) << (16 - precision(3));
            ep[9 + c] = ep[3 + c];
        }
    }
    let bits = if two { 3 } else { 4 };
    let ix = add_indices(
        [s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29]],
        bits,
        &ix_ref.ix,
    );

    let mut w = Bits::default();
    let (code, n) = BC6_CODE[mode];
    w.put(code, n);
    let partition = s[31] & 31;
    for run in BC6_LAYOUT[mode] {
        if run.ch == 3 {
            w.put(partition.into(), 5);
        } else {
            let k = usize::from(3 * run.ep + run.ch);
            // The working value has its top bit flipped, like the indices.
            let stored = u64::from(ep[k] ^ 0x8000) >> (16 - precision(k));
            w.put(stored >> run.first, run.len.into());
        }
    }
    let flipped = ix.map(|ix| ix ^ 0x8000);
    if two {
        put_indices(
            &mut w,
            &flipped,
            bits,
            &[0, ANCHOR2[usize::from(partition)]],
        );
    } else {
        put_indices(&mut w, &flipped, bits, &[0]);
    }
    *out = w.block();
    Ok(Bc6 { ep, ix })
}

#[cfg(test)]
mod tests;
