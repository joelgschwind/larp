//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod hooks;
pub mod mips;
pub mod prompts;
pub mod settings;
pub mod sgd5;
pub mod subrender;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
}

/// BLAKE3 of the Series executable of version 1.0.2.1, hex: the build every
/// table here is for.
pub const SERIES_1_0_2_1: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: SERIES_1_0_2_1,
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
        class_lookup: prompts::CodeOffset(0x58f_2b90),
        // push rsi; push rdi; push rbx; sub rsp, 0x60
        class_lookup_entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
    },
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::{KNOWN_BUILDS, hooks, identify, mips};

    /// Title code the layer writes over: its offset and its bytes.
    struct Patched {
        kind: &'static str,
        rva: usize,
        bytes: Vec<u8>,
        rip_relative: Vec<usize>,
    }

    /// The numbers of the list that follows `name` in `text`.
    fn list(text: &str, name: &str) -> Vec<usize> {
        let (_, rest) = text.split_once(name).expect(name);
        let (inside, _) = rest.split_once(']').unwrap();
        inside.split(", ").filter(|n| !n.is_empty()).map(|n| n.parse().unwrap()).collect()
    }

    /// Every [`hooks::Function`], [`mips::CallSite`], [`hooks::Load`] and
    /// [`crate::subrender::Site`] of `table`. They are fields of some forty
    /// structs; the table's `Debug` text reaches all of them, also ones added
    /// later.
    fn patched(table: &impl std::fmt::Debug) -> Vec<Patched> {
        let text = format!("{table:?}");
        let mut found = Vec::new();
        for (kind, bytes) in
            [("Function", "entry: ["), ("CallSite", "bytes: ["), ("Load", "old: ["), ("Site", "old: [")]
        {
            let start = format!("{kind} {{ rva: ");
            for (at, _) in text.match_indices(&start) {
                if text[..at].ends_with(char::is_alphanumeric) {
                    continue;
                }
                let (rva, rest) = text[at + start.len()..].split_once(", ").unwrap();
                found.push(Patched {
                    kind,
                    rva: rva.parse().unwrap(),
                    bytes: list(rest, bytes).into_iter().map(|b| u8::try_from(b).unwrap()).collect(),
                    rip_relative: if kind == "Function" { list(rest, "rip_relative: [") } else { Vec::new() },
                });
            }
        }
        found
    }

    /// The offsets and bytes are typed in from a disassembly. The loader
    /// refuses bytes that do not match the image, but only in the game, and
    /// then the hook is missing: what can be told from the tables alone is
    /// told here.
    #[test]
    fn the_code_written_over_is_well_formed_and_does_not_overlap() {
        for build in KNOWN_BUILDS {
            let hooks = hooks::hooks(build.blake3).unwrap();
            let mut all = patched(hooks);
            all.extend(patched(mips::mips(build.blake3).unwrap()));
            assert!(all.len() > 150, "only {} found in the tables' text", all.len());
            for p in &all {
                let (kind, rva, len) = (p.kind, p.rva, p.bytes.len());
                match kind {
                    // What the loader's detour takes.
                    "Function" => assert!((5..=19).contains(&len), "{rva:#x}: {len} bytes"),
                    "CallSite" => assert_eq!(p.bytes[0], 0xE8, "{rva:#x}: no direct call"),
                    _ => assert_ne!(len, 0, "{kind} {rva:#x}"),
                }
                assert!(p.rip_relative.iter().all(|at| at + 4 <= len), "{rva:#x}: {:?}", p.rip_relative);
            }
            all.sort_by_key(|p| p.rva);
            for pair in all.windows(2) {
                let end = pair[0].rva + pair[0].bytes.len();
                assert!(end <= pair[1].rva, "{:#x} reaches into {:#x}", pair[0].rva, pair[1].rva);
            }
        }
    }

    #[test]
    fn a_build_is_found_by_its_hash_in_either_case() {
        for build in KNOWN_BUILDS {
            assert!(build.blake3.len() == 64 && build.blake3.bytes().all(|b| b.is_ascii_hexdigit()));
            let found = identify(&build.blake3.to_uppercase()).expect("the build");
            assert_eq!(found.label, build.label);
            assert!(hooks::hooks(build.blake3).is_some() && mips::mips(build.blake3).is_some());
        }
        assert!(identify("").is_none() && hooks::hooks("").is_none() && mips::mips("").is_none());
    }
}
