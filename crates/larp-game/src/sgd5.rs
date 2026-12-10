//! `SGD5`: the engine's shader file. Each record holds one shader container,
//! deflate-packed. The header tables are not decoded yet, so records are
//! found by their marker and cross-checked by their sizes:
//!
//! ```text
//! u8 name length (with NUL), name, NUL, u8 kind,
//! u32 n, u32 0x000DDCE7, u32 n, u32 unpacked size, raw deflate (n - 12 bytes)
//! ```

pub const MAGIC: &[u8; 4] = b"SGD5";
const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
/// Containers are at most a few MiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: usize = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record<'a> {
    /// Offset of the marker in the file.
    pub offset: usize,
    /// Like `PS_<name>_<hash>_Wrapped`; `None` if the bytes before the
    /// record do not read as one.
    pub name: Option<&'a str>,
    /// Record type, meaning unknown (0x32 most shaders, 0x41 mesh shaders
    /// and some material families, 0x3c compute, 0x40, 0x42).
    pub kind: u8,
    packed: &'a [u8],
    unpacked_size: usize,
}

impl Record<'_> {
    /// The container, or `None` if the stream is corrupt.
    pub fn unpack(&self) -> Option<Vec<u8>> {
        let mut state = zlib_rs::Inflate::new(false, 15);
        let mut out = Vec::new();
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        loop {
            if out_pos == self.unpacked_size {
                let mut extra = [0u8; 1];
                let status = state
                    .decompress(
                        &self.packed[in_pos..],
                        &mut extra,
                        zlib_rs::InflateFlush::NoFlush,
                    )
                    .ok()?;
                return (status == zlib_rs::Status::StreamEnd
                    && state.total_out() as usize == self.unpacked_size)
                    .then_some(out);
            }
            if out_pos == out.len() {
                let next_len = if out.is_empty() {
                    self.unpacked_size
                        .min(self.packed.len().saturating_mul(4).max(4096))
                } else {
                    out.len().saturating_mul(2).min(self.unpacked_size)
                };
                out.resize(next_len, 0);
            }
            let status = state
                .decompress(
                    &self.packed[in_pos..],
                    &mut out[out_pos..],
                    zlib_rs::InflateFlush::NoFlush,
                )
                .ok()?;
            let next_in = state.total_in() as usize;
            let next_out = state.total_out() as usize;
            match status {
                zlib_rs::Status::StreamEnd => {
                    out.truncate(next_out);
                    return (next_out == self.unpacked_size).then_some(out);
                }
                zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                    in_pos = next_in;
                    out_pos = next_out;
                }
                zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
            }
        }
    }
}

/// An SGD5 file, or a file holding one (an archive: records are found by
/// their marker, so no index is needed).
pub fn is_sgd5(file: &[u8]) -> bool {
    memchr::memmem::find(file, MAGIC).is_some()
}

/// Every record in an SGD5 file, in file order.
pub fn records(file: &[u8]) -> impl Iterator<Item = Record<'_>> {
    memchr::memmem::find_iter(file, &MARKER).filter_map(|at| record(file, at))
}

fn record(file: &[u8], at: usize) -> Option<Record<'_>> {
    let u32_at = |o: usize| {
        file.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
    };
    let n = u32_at(at.checked_sub(4)?)?;
    let unpacked_size = u32_at(at + 8)?;
    if u32_at(at + 4)? != n || n < 12 || unpacked_size > MAX_UNPACKED {
        return None;
    }
    let nul = at.checked_sub(6)?;
    Some(Record {
        offset: at,
        name: (file[nul] == 0).then(|| name_before(file, nul)).flatten(),
        kind: file[at - 5],
        packed: file.get(at + 12..at + n)?,
        unpacked_size,
    })
}

/// The printable name that ends at `nul` and follows its length byte.
fn name_before(file: &[u8], nul: usize) -> Option<&str> {
    // The length is a byte, so no name starts further back.
    let first = nul.saturating_sub(usize::from(u8::MAX));
    let run = file[first..nul]
        .iter()
        .rposition(|b| !b.is_ascii_graphic())
        .map_or(first, |p| first + p + 1);
    // From 32 characters on, the length byte is printable too.
    (run.saturating_sub(1).max(first)..nul)
        .find(|&l| usize::from(file[l]) == nul - l)
        .and_then(|l| std::str::from_utf8(&file[l + 1..nul]).ok())
}

#[cfg(test)]
mod tests {
    use super::{MAGIC, MAX_UNPACKED, is_sgd5, records};

    /// `data` as one stored (not compressed) deflate block.
    fn deflated(data: &[u8]) -> Vec<u8> {
        let len = u16::try_from(data.len()).unwrap();
        [&[1], &len.to_le_bytes()[..], &(!len).to_le_bytes(), data].concat()
    }

    /// A record of `name` with `packed`, said to unpack to `unpacked` bytes.
    fn record(name: &str, packed: &[u8], unpacked: usize) -> Vec<u8> {
        let n = u32::try_from(packed.len() + 12).unwrap().to_le_bytes();
        let unpacked = u32::try_from(unpacked).unwrap().to_le_bytes();
        let length = [u8::try_from(name.len() + 1).unwrap()];
        let marker = 0x000D_DCE7_u32.to_le_bytes();
        [&length, name.as_bytes(), &[0, 0x32], &n, &marker, &n, &unpacked, packed].concat()
    }

    #[test]
    fn records_give_their_names_and_containers() {
        // A short name, one whose length byte is printable, the longest.
        let names = ["PS_a", "VS_some_material_family_name_0123456789_Wrapped", &"n".repeat(254)];
        let mut file = MAGIC.to_vec();
        for (i, name) in names.iter().enumerate() {
            let data = vec![i as u8; 100 * i];
            file.extend(record(name, &deflated(&data), data.len()));
        }

        let found: Vec<_> = records(&file).collect();

        assert!(is_sgd5(&file) && !is_sgd5(&file[1..]));
        assert_eq!(found.iter().map(|r| r.name).collect::<Vec<_>>(), names.map(Some));
        for (i, record) in found.iter().enumerate() {
            assert_eq!(record.kind, 0x32);
            assert_eq!(record.unpack(), Some(vec![i as u8; 100 * i]));
        }
    }

    #[test]
    fn a_damaged_record_is_left_out_or_does_not_unpack() {
        let data = [7; 50];
        let packed = deflated(&data);
        for wrong in [49, 51] {
            let file = record("PS_a", &packed, wrong);
            assert_eq!(records(&file).next().unwrap().unpack(), None, "{wrong}");
        }
        let cut = record("PS_a", &packed[..packed.len() - 1], data.len());
        assert_eq!(records(&cut).next().unwrap().unpack(), None);
        // Past the file's end, or absurdly large.
        let whole = record("PS_a", &packed, data.len());
        assert_eq!(records(&whole[..whole.len() - 1]).count(), 0);
        assert_eq!(records(&record("PS_a", &packed, MAX_UNPACKED + 1)).count(), 0);
        // Every way to cut or damage one: no panic.
        for at in 0..whole.len() {
            let mut damaged = whole.clone();
            damaged[at] ^= 0xFF;
            for file in [&whole[..at], &whole[at..], &damaged] {
                records(file).for_each(|r| drop(r.unpack()));
            }
        }
    }
}
