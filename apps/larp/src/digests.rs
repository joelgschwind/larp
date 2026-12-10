//! `larp translate --digests` and `--against`: whether two builds of the
//! translator make the same of every shader.
//!
//! A change to the translator that is meant to keep its output must keep it
//! for the title's own programs, which no test can hold. So one build writes
//! a digest of every translation to a file, and another compares its own with
//! it. The file holds hashes and error texts, nothing of the title.
//!
//! Each container goes through `emit::translate`, as in a run, for the two
//! kinds of host a translation is made for (waves of 64, and NVIDIA's of 32),
//! and a pixel program through `emit::translate_quad_masked` as well. A
//! translation that panics is an outcome like any other.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use larp_shader::emit::{self, HostShader};
use larp_shader::{HwStage, ShaderError};

use crate::shader::{MAX_FILE, Source, sources};

/// The hosts translated for: name, lanes of the widest wave, NVIDIA's.
const HOSTS: [(&str, u32, bool); 2] = [("wave64", 64, false), ("wave32-nvidia", 32, true)];

/// The first line of a file: another format is refused, not compared.
const HEADER: &str = "larp shader digests 1";

/// What became of each translation, by its container's hash (as a run's log
/// names it) and its form.
type Outcomes = BTreeMap<String, String>;

pub fn run(
    paths: Vec<PathBuf>,
    write: Option<&Path>,
    against: Option<&Path>,
    jobs: Option<usize>,
) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    // Read first: a wrong name must not cost a whole run.
    let before = against.map(read).transpose()?;
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let seen = HOSTS.map(|_| Mutex::new(HashSet::new()));
    let mut now = Outcomes::new();
    let mut spent = [0; HOSTS.len()];
    for root in &paths {
        for entry in walkdir::WalkDir::new(root) {
            let entry = entry?;
            if !entry.file_type().is_file() || entry.metadata()?.len() > MAX_FILE {
                continue;
            }
            let data = std::fs::read(entry.path())
                .with_context(|| format!("reading {}", entry.path().display()))?;
            let found = sources(&data);
            for (i, (host, lanes, nvidia)) in HOSTS.into_iter().enumerate() {
                emit::set_host_max_wave(lanes);
                emit::set_host_nvidia(nvidia);
                let (outcomes, nanos) = translate_all(&found, &seen[i], host, threads);
                now.extend(outcomes);
                spent[i] += nanos;
            }
        }
    }
    let containers = seen[0].lock().unwrap_or_else(|e| e.into_inner()).len();
    println!("containers   {containers}");
    let failed = now.values().filter(|o| !o.starts_with("ok ")).count();
    println!("outcomes     {} ({failed} not translated)", now.len());
    for ((host, ..), nanos) in HOSTS.iter().zip(spent) {
        println!("{host:<15}{:.1} s of translation, all threads together", nanos as f64 / 1e9);
    }
    if let Some(file) = write {
        std::fs::write(file, text(&now)).with_context(|| format!("writing {}", file.display()))?;
        println!("written      {}", file.display());
    }
    let Some(before) = before else { return Ok(()) };
    let differences = compare(&before, &now);
    for line in differences.iter().take(50) {
        println!("{line}");
    }
    if !differences.is_empty() {
        bail!("{} translations differ", differences.len());
    }
    println!("the same     all {} outcomes", now.len());
    Ok(())
}

/// Every form of every container not `seen` yet, and the time the
/// translations took. A container is unpacked when its turn comes: all of the
/// title's at once would take gigabytes.
fn translate_all(
    found: &[Source<'_>],
    seen: &Mutex<HashSet<blake3::Hash>>,
    host: &str,
    threads: usize,
) -> (Outcomes, u64) {
    let next = AtomicUsize::new(0);
    let spent = AtomicU64::new(0);
    let all = Mutex::new(Outcomes::new());
    std::thread::scope(|s| {
        for _ in 0..threads.min(found.len()) {
            s.spawn(|| {
                let mut mine = Outcomes::new();
                while let Some(source) = found.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let Some(container) = source.bytes() else {
                        let at = format!("{} {host}", source.label());
                        mine.insert(at, "corrupt record".into());
                        continue;
                    };
                    let hash = blake3::hash(&container);
                    if !seen.lock().unwrap_or_else(|e| e.into_inner()).insert(hash) {
                        continue;
                    }
                    let name = &hash.to_hex()[..16];
                    let start = Instant::now();
                    let shader = attempt(|| emit::translate(&container));
                    let pixel = matches!(&shader, Ok(Ok(s)) if s.stage == HwStage::Ps);
                    let masked = pixel.then(|| attempt(|| emit::translate_quad_masked(&container)));
                    spent.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    mine.insert(format!("{name} {host}"), outcome(shader));
                    if let Some(masked) = masked {
                        mine.insert(format!("{name} {host}-quad-mask"), outcome(masked));
                    }
                }
                all.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
            });
        }
    });
    let all = all.into_inner().unwrap_or_else(|e| e.into_inner());
    (all, spent.into_inner())
}

type Attempt = std::thread::Result<Result<HostShader, ShaderError>>;

fn attempt(translate: impl FnOnce() -> Result<HostShader, ShaderError>) -> Attempt {
    catch_unwind(AssertUnwindSafe(translate))
}

/// `ok`, the stage, the container's size and digest, and the digest of what
/// the host binds; or why there is none.
fn outcome(result: Attempt) -> String {
    match result {
        Ok(Ok(mut shader)) => {
            let dxil = std::mem::take(&mut shader.dxil);
            // Every other field, those added later included.
            let bindings = blake3::hash(format!("{shader:?}").as_bytes());
            format!(
                "ok {:?} {} {} {}",
                shader.stage,
                dxil.len(),
                blake3::hash(&dxil).to_hex(),
                &bindings.to_hex()[..16]
            )
        }
        Ok(Err(e)) => format!("refused: {e}").replace(['\r', '\n'], " "),
        Err(_) => "panicked".into(),
    }
}

fn text(outcomes: &Outcomes) -> String {
    let mut text = format!("{HEADER}\n");
    for (name, outcome) in outcomes {
        text.push_str(&format!("{name}\t{outcome}\n"));
    }
    text
}

fn read(file: &Path) -> Result<Outcomes> {
    let text =
        std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
    parse(&text).with_context(|| format!("{} is no file of --digests", file.display()))
}

fn parse(text: &str) -> Option<Outcomes> {
    let mut lines = text.lines();
    if lines.next()? != HEADER {
        return None;
    }
    lines
        .map(|l| l.split_once('\t').map(|(name, outcome)| (name.into(), outcome.into())))
        .collect()
}

/// A line for every translation that is not the same in both.
fn compare(before: &Outcomes, now: &Outcomes) -> Vec<String> {
    let names: BTreeSet<&String> = before.keys().chain(now.keys()).collect();
    names
        .into_iter()
        .filter(|name| before.get(*name) != now.get(*name))
        .map(|name| {
            let of = |side: &Outcomes| side.get(name).cloned().unwrap_or_else(|| "missing".into());
            format!("{name}\n  before  {}\n  now     {}", of(before), of(now))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcomes(of: &[(&str, &str)]) -> Outcomes {
        of.iter().map(|(n, o)| (n.to_string(), o.to_string())).collect()
    }

    #[test]
    fn a_file_reads_back_as_it_was_written() {
        let all = outcomes(&[("a wave64", "ok Ps 10 ff 00"), ("b wave64", "refused: no DXIL part")]);
        assert_eq!(parse(&text(&all)), Some(all));
        assert_eq!(parse(&text(&Outcomes::new())), Some(Outcomes::new()));
        // Another file, another format, a line cut off.
        for other in ["", "something\n", "larp shader digests 2\n", "larp shader digests 1\na"] {
            assert_eq!(parse(other), None, "{other:?}");
        }
    }

    #[test]
    fn every_kind_of_difference_is_listed() {
        let before = outcomes(&[("a", "ok 1"), ("b", "ok 2"), ("c", "ok 3"), ("d", "ok 4")]);
        assert!(compare(&before, &before).is_empty());
        let now = outcomes(&[("a", "ok 1"), ("b", "ok 9"), ("d", "panicked"), ("e", "ok 5")]);
        let lines = compare(&before, &now);
        let named: Vec<&str> = lines.iter().map(|l| &l[..1]).collect();
        assert_eq!(named, ["b", "c", "d", "e"]);
        assert!(lines[1].ends_with("now     missing"));
    }

    #[test]
    fn what_does_not_translate_is_an_outcome() {
        // Twice the same container: one outcome.
        let source = || Source::Raw { offset: 0, data: b"no container" };
        let seen = Mutex::default();
        let (all, _) = translate_all(&[source(), source()], &seen, "wave64", 4);
        let outcome: Vec<_> = all.values().collect();
        assert_eq!(outcome, ["refused: not a DXBC container"]);
        assert_eq!(super::outcome(attempt(|| panic!("a fault"))), "panicked");
    }
}
