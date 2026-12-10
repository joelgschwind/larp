use super::*;

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Each format's lane widths, symbols per lane and block, and block bytes.
const FORMATS: [(u8, &[u8], usize, usize); 6] = [
    (1, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, 8),
    (3, &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2, 16),
    (4, &[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1, 8),
    (5, &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2, 16),
    (6, &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2, 16),
    (7, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, 16),
];

/// A symbol's first slot and frequency, by its bucket's definition.
fn slots(model: &Model, symbol: u8) -> (u32, u32) {
    let b = (u8::BITS - symbol.leading_zeros()) as usize;
    let bucket = &model.buckets[b];
    (
        bucket.start + (u32::from(symbol) - bucket.first) * bucket.freq,
        bucket.freq,
    )
}

/// The header bits of the model that codes `symbols` in the least space: the
/// alphabet's shrinking and the shape.
fn cheapest_model(width: u8, symbols: &[u8]) -> u8 {
    let largest = symbols.iter().copied().max().unwrap_or(0);
    let shrinks = (0..4).filter(|shrink| u32::from(largest) < 2 << (width - shrink));
    let headers = shrinks.flat_map(|shrink| (0..16).map(move |shape| shrink << 6 | shape));
    let cost = |header: u8| {
        let model = model(width, header);
        symbols
            .iter()
            .map(|&symbol| -f64::from(slots(model, symbol).1).log2())
            .sum::<f64>()
    };
    headers
        .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
        .unwrap()
}

fn model(width: u8, header: u8) -> &'static Model {
    &BUILTIN.models[usize::from((width - (header >> 6)) * 16 + (header & 15))]
}

/// Codes `symbols` as one fragment of the `width` lane with the model of
/// `header`, or as two where one would pass through a state of exactly 2^24,
/// which stops a lane.
fn put_fragment(width: u8, header: u8, symbols: &[u8], out: &mut Vec<u8>) {
    let model = model(width, header);
    let mut payload = Vec::new();
    // Decoding runs backwards: the fragment ends at a state below 2^24.
    let mut x = LOW - 1;
    for (k, &symbol) in symbols.iter().rev().enumerate() {
        let (start, freq) = slots(model, symbol);
        while u64::from(x) >= u64::from(freq) << 16 {
            if k > 0 {
                payload.push(x as u8);
            }
            x >>= 8;
        }
        x = ((x / freq) << 16) + x % freq + start;
        if x <= LOW {
            assert!(symbols.len() > 1, "symbol {symbol} has no code");
            let (a, b) = symbols.split_at(symbols.len() / 2);
            put_fragment(width, header, a, out);
            return put_fragment(width, header, b, out);
        }
    }
    payload.extend(x.to_le_bytes());
    payload.reverse();
    let reset = 0x10;
    match payload.len().checked_sub(257) {
        None => out.extend([header | reset, (payload.len() - 1) as u8]),
        Some(long) => {
            out.push(header | reset | 0x20);
            out.extend(u16::try_from(long).unwrap().to_le_bytes());
        }
    }
    out.extend(payload);
}

/// The schedule one lane and one step at a time, as the format defines it:
/// what [`Lanes`] must equal. `fetch` gives the next input byte to a lane.
fn reference_lanes(
    widths: &[u8],
    rows: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
) -> Result<Vec<u8>, Error> {
    #[derive(Clone, Default)]
    struct Lane {
        /// 0 header, 1 length (low byte), 2 length high byte, 3 payload.
        phase: u8,
        long: bool,
        reset: bool,
        model: usize,
        need: bool,
        latch: Option<u8>,
        out: Option<u8>,
        held: bool,
        x: u32,
        left: u32,
    }
    fn step(lane: &mut Lane, width: u8) {
        if lane.phase != 3 {
            let Some(b) = lane.latch.take() else { return };
            lane.need = true;
            (lane.phase, lane.left) = match lane.phase {
                0 => {
                    lane.model = usize::from((width - (b >> 6)) * 16 + (b & 15));
                    lane.reset = b & 0x10 != 0;
                    lane.long = b & 0x20 != 0;
                    (1, 0)
                }
                1 if lane.long => (2, b.into()),
                1 => (3, u32::from(b) + 1),
                _ => (3, (u32::from(b) << 8 | lane.left) + 257),
            };
            return;
        }
        let mut x = lane.x;
        if x < LOW
            && let Some(b) = lane.latch.take()
        {
            lane.left = lane.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        lane.need = lane.left != 0 && lane.latch.is_none();
        if x > LOW {
            let model = &BUILTIN.models[lane.model];
            let slot = x & 0xffff;
            let b = model.buckets[1..]
                .iter()
                .filter(|b| b.start <= slot)
                .count();
            let bucket = &model.buckets[b];
            let (nth, rest) = match b {
                0 => (0, slot.wrapping_sub(1)),
                _ => (
                    (slot - bucket.start) / bucket.freq,
                    (slot - bucket.start) % bucket.freq,
                ),
            };
            lane.x = (x >> 16).wrapping_mul(bucket.freq).wrapping_add(rest);
            lane.out = Some((bucket.first + nth) as u8);
        } else if lane.left != 0 {
            lane.x = x;
        } else {
            lane.phase = 0;
            lane.need = lane.latch.is_none();
            if lane.reset {
                lane.x = 0;
            }
        }
    }
    let mut lanes = vec![
        Lane {
            need: true,
            ..Lane::default()
        };
        widths.len()
    ];
    let mut symbols = Vec::new();
    for _ in 0..rows {
        let mut row = vec![None; widths.len()];
        let mut idle = 0;
        while row.contains(&None) {
            let (mut taken, mut moved) = (0, false);
            for (j, lane) in lanes.iter_mut().enumerate() {
                let before = taken;
                if !lane.held {
                    step(lane, widths[j]);
                }
                let waiting = lane.out.is_some() && row[j].is_some();
                if lane.need
                    && !waiting
                    && taken < ROUND_BYTES
                    && let Some(b) = fetch(j)
                {
                    lane.latch = Some(b);
                    taken += 1;
                }
                lane.held = (lane.need && before >= ROUND_BYTES) || waiting;
                if !lane.held && lane.out.is_some() {
                    row[j] = lane.out.take();
                    moved = true;
                }
            }
            idle = if taken > 0 || moved { 0 } else { idle + 1 };
            if idle > 3 {
                return Err(Error("the stream ends early or is corrupt"));
            }
        }
        symbols.extend(row.into_iter().flatten());
    }
    Ok(symbols)
}

/// A packed stream of `blocks` random blocks. Symbols are spread evenly at
/// `sharpness` 0 and mostly 0 at 7; every `run` symbols of a lane make a fragment.
fn pack(bc: u8, blocks: usize, sharpness: u32, run: usize, rng: &mut Rng) -> Vec<u8> {
    let &(_, widths, per, _) = FORMATS.iter().find(|f| f.0 == bc).unwrap();
    let controls: Vec<usize> = (0..512).filter(|&c| BUILTIN.ctrl7[c] != 0).collect();
    let mut lanes = vec![Vec::new(); widths.len()];
    for _ in 0..blocks {
        for (lane, width) in lanes.iter_mut().zip(widths) {
            lane.extend((0..per).map(|_| {
                let (v, rarity) = (rng.next(), rng.next().leading_zeros());
                (v as u8 & ((2u32 << width) - 1) as u8) >> sharpness.saturating_sub(rarity)
            }));
        }
        // The last lane names the mode and the partition.
        let last = lanes[widths.len() - 1].last_chunk_mut::<2>();
        match (bc, last) {
            (6, Some(last)) => last[0] = rng.below(14) as u8,
            (7, Some(last)) => {
                let control = controls[rng.below(controls.len())];
                *last = [control as u8 & 31, (control >> 5) as u8];
            }
            _ => {}
        }
    }
    let coded: Vec<Vec<u8>> = lanes
        .iter()
        .zip(widths)
        .map(|(symbols, &width)| {
            let mut out = Vec::new();
            for run in symbols.chunks(run) {
                put_fragment(width, cheapest_model(width, run), run, &mut out);
            }
            out
        })
        .collect();
    // Who asks for a byte does not depend on what the others get, so the
    // schedule itself deals the lanes' bytes into one stream. A lane that is
    // through asks on until it holds a symbol, which ones give it.
    let mut at = vec![0; widths.len()];
    let mut stream = Vec::new();
    let symbols = reference_lanes(widths, blocks * per, |j| {
        let byte = coded[j].get(at[j]).copied().unwrap_or(0xff);
        at[j] += 1;
        stream.push(byte);
        Some(byte)
    })
    .unwrap();
    for (j, lane) in lanes.iter().enumerate() {
        assert!(
            symbols.iter().skip(j).step_by(widths.len()).eq(lane),
            "BC{bc} lane {j}"
        );
    }
    stream
}

fn fast_lanes<const N: usize>(widths: &[u8], rows: usize, src: &[u8]) -> Result<Vec<u8>, Error> {
    let mut lanes = Lanes::<N>::new(&BUILTIN.models, widths.try_into().unwrap(), src);
    let mut symbols = Vec::new();
    for _ in 0..rows {
        symbols.extend(lanes.next()?);
    }
    Ok(symbols)
}

/// Every model fills the 65536 slots, and the reciprocals divide exactly: each
/// slot decodes to the symbol whose range holds it.
#[test]
fn models_decode_every_slot() {
    for (m, model) in BUILTIN.models.iter().enumerate() {
        let mut slot = 1;
        for symbol in 0..2u32 << (m / 16) {
            let (start, freq) = slots(model, symbol as u8);
            assert_eq!(start, slot, "model {m} symbol {symbol}");
            for offset in 0..freq {
                let x = 0x1234 << 16 | (start + offset);
                assert_eq!(
                    model.decode(x),
                    (symbol, 0x1234 * freq + offset),
                    "model {m} slot {slot}"
                );
                slot += 1;
            }
        }
        assert_eq!(slot, 1 << 16, "model {m}");
    }
}

/// The subsets, rotation and partition of every control word in use are ones
/// its mode has, which the block writer takes for granted.
#[test]
fn bc7_controls_are_well_formed() {
    for &ctrl in BUILTIN.ctrl7.iter().filter(|&&ctrl| ctrl != 0) {
        let mode = usize::from(ctrl & 7);
        assert_eq!(subsets(ctrl), [3, 2, 3, 2, 1, 1, 1, 2][mode], "{ctrl:#x}");
        assert!(ctrl >> 3 & 3 == 0 || matches!(mode, 4 | 5), "{ctrl:#x}");
        assert!(ctrl >> 5 & 1 == 0 || mode == 4, "{ctrl:#x}");
    }
}

/// Valid streams, the same with damaged bytes or cut short, and noise.
#[test]
fn lanes_match_the_step_by_step_schedule() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut decoded, mut refused) = (0, 0);
    for round in 0..240 {
        let (bc, widths, per, _) = FORMATS[round % FORMATS.len()];
        let blocks = 1 + rng.below(120);
        let (sharpness, run) = (rng.below(8) as u32, [1, 3, 30, 500][rng.below(4)]);
        let mut stream = pack(bc, blocks, sharpness, run, &mut rng);
        for damage in 0..5 {
            let at = rng.below(stream.len());
            match damage {
                0 => {}
                1 | 2 => stream[at] = rng.next() as u8,
                3 => stream.truncate(at + 1),
                _ => stream.iter_mut().for_each(|b| *b = rng.next() as u8),
            }
            let mut input = stream.iter().copied();
            let expected = reference_lanes(widths, blocks * per, |_| input.next());
            let got = match widths.len() {
                12 => fast_lanes::<12>(widths, blocks * per, &stream),
                _ => fast_lanes::<16>(widths, blocks * per, &stream),
            };
            assert!(got == expected, "BC{bc}, round {round}, damage {damage}");
            *if got.is_ok() {
                &mut decoded
            } else {
                &mut refused
            } += 1;
        }
    }
    assert!(
        decoded > 300 && refused > 100,
        "{decoded} decoded, {refused} refused"
    );
}

/// FNV-1a over 40 decoded streams of 1 to 300 blocks: short ones build on the
/// dictionary, long ones mostly on their own blocks.
fn fingerprint(bc: u8, mut decode: impl FnMut(&[u8], &mut [u8])) -> u64 {
    let &(_, _, _, size) = FORMATS.iter().find(|f| f.0 == bc).unwrap();
    let mut rng = Rng(u64::from(bc));
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for k in 0..40 {
        let blocks = if k % 2 == 0 { 1 + rng.below(30) } else { 300 };
        let stream = pack(bc, blocks, k % 8, 200, &mut rng);
        let mut out = vec![0; blocks * size];
        decode(&stream, &mut out);
        for byte in out {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// Taken from the one-lane-at-a-time decoder this one replaced, with the BC7
/// dictionary read as the console's decoder reads it. Another value means that
/// textures come out different.
const PINNED: [(u8, u64); 6] = [
    (1, 0xf5d7_88a5_402f_7b99),
    (3, 0x3a83_48b2_21e5_e16b),
    (4, 0xa8f2_08b8_002b_a65d),
    (5, 0x04ae_2806_b75a_1716),
    (6, 0x1b49_4258_bd69_8269),
    (7, 0x7008_05d9_cba2_bbd2),
];

#[test]
fn blocks_decode_to_their_pinned_bytes() {
    let got = PINNED.map(|(bc, _)| {
        (
            bc,
            fingerprint(bc, |src, dst| decode(bc, src, dst).unwrap()),
        )
    });
    assert_eq!(got, PINNED);
}

#[test]
fn bad_calls_and_streams_are_errors() {
    let mut rng = Rng(5);
    for (bc, _, _, size) in FORMATS {
        let stream = pack(bc, 64, 2, 100, &mut rng);
        let mut out = vec![0; 64 * size];
        assert_eq!(decode(bc, &stream, &mut out), Ok(()));
        for dst in [&mut out[..0], &mut [0; 20][..]] {
            assert!(decode(bc, &stream, dst).is_err(), "BC{bc}");
        }
        assert!(
            decode(bc, &stream[..stream.len() / 2], &mut out).is_err(),
            "BC{bc}"
        );
        assert!(decode(bc, &[], &mut out).is_err(), "BC{bc}");
    }
    for bc in [0, 2, 8] {
        assert!(decode(bc, &[0xff; 64], &mut [0; 16]).is_err(), "BC{bc}");
    }
}

/// cargo test --release -p larp-formats bcpack_throughput -- --ignored --nocapture
#[test]
#[ignore = "benchmark"]
fn bcpack_throughput() {
    for (bc, _, _, size) in FORMATS {
        for sharpness in [7, 6, 5] {
            let mut out = vec![0; 256 << 10];
            let stream = pack(bc, out.len() / size, sharpness, 3000, &mut Rng(1));
            let mut times: Vec<f64> = (0..31)
                .map(|_| {
                    let start = std::time::Instant::now();
                    decode(bc, std::hint::black_box(&stream), &mut out).unwrap();
                    start.elapsed().as_secs_f64()
                })
                .collect();
            times.sort_by(f64::total_cmp);
            let (packed, speed) = (
                stream.len() as f64 / out.len() as f64,
                out.len() as f64 / 1e6 / times[15],
            );
            println!("BC{bc} packed to {packed:.2}: {speed:6.1} MB/s");
        }
    }
}
