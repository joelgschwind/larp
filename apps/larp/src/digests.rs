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
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};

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

/// Only on the branch `measure/shader-times`: instead of digests, where the time of every third
/// translation for an NVIDIA host goes, and how the shaders that `fix/shader-loop-exchange`
/// changes come out with and without it. Numbers and shader names, nothing else of the title.
pub fn run(
    paths: Vec<PathBuf>,
    write: Option<&Path>,
    _against: Option<&Path>,
    jobs: Option<usize>,
) -> Result<()> {
    use std::fmt::Write as _;
    const CHANGED: [&str; 5] =
        ["1f1fbd86759b3da2", "a09f0c1fae2b5ca3", "aeac9d880daff3ba", "e4a9f58e3acfcf7b", "f38f83439083b9ef"];
    type Steps = BTreeMap<&'static str, (u64, u64)>;
    let paths = crate::default_paths(paths)?;
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    // Half of the logical ones, so that each has a core of its own.
    let threads = jobs.unwrap_or((cores / 2).max(1));
    emit::set_host_max_wave(32);
    emit::set_host_nvidia(true);
    let seen = Mutex::new(HashSet::new());
    let steps = Mutex::new(BTreeMap::<String, (u64, u64, Steps)>::new());
    let slowest = Mutex::new(Vec::<(u64, String, Steps)>::new());
    let changed = Mutex::new(Vec::<String>::new());
    let fix = std::sync::RwLock::new(());
    for root in &paths {
        for entry in walkdir::WalkDir::new(root) {
            let entry = entry?;
            if !entry.file_type().is_file() || entry.metadata()?.len() > MAX_FILE {
                continue;
            }
            let data = std::fs::read(entry.path())
                .with_context(|| format!("reading {}", entry.path().display()))?;
            let found = sources(&data);
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads.min(found.len()) {
                    s.spawn(|| {
                        while let Some(source) = found.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let Some(container) = source.bytes() else { continue };
                            let hash = blake3::hash(&container);
                            if !seen.lock().unwrap().insert(hash) {
                                continue;
                            }
                            let name = hash.to_hex()[..16].to_owned();
                            if CHANGED.contains(&&*name) {
                                let _alone = fix.write().unwrap();
                                for on in [false, true] {
                                    larp_shader::times::LOOP_FIX.store(on, Ordering::Relaxed);
                                    larp_shader::times::take();
                                    let start = Instant::now();
                                    let out = outcome(emit::translate(&container));
                                    let ms = start.elapsed().as_micros() as f64 / 1e3;
                                    let (all, form) = larp_shader::times::take();
                                    let all: Vec<String> = all.iter().filter(|d| d.2 == 0 || d.0.starts_with("forms") || d.0.contains("attempt")).map(|d| format!("{}={}", d.0, d.1)).collect();
                                    changed.lock().unwrap().push(format!("{name} {} fix={on} form={form:?} {ms:.1} ms {out} {}", source.label(), all.join(", ")));
                                }
                                larp_shader::times::LOOP_FIX.store(false, Ordering::Relaxed);
                                continue;
                            }
                            if hash.as_bytes()[0] % 3 != 0 {
                                continue;
                            }
                            let _shared = fix.read().unwrap();
                            larp_shader::times::take();
                            let start = Instant::now();
                            let shader = emit::translate(&container);
                            let ns = start.elapsed().as_nanos() as u64;
                            let (done, form) = larp_shader::times::take();
                            let (stage, size) = shader.as_ref().map_or(("refused".to_owned(), 0), |s| (format!("{:?}", s.stage), s.dxil.len()));
                            let mine: Steps = done.into_iter().map(|(n, c, t)| (n, (c, t))).collect();
                            {
                                let mut steps = steps.lock().unwrap();
                                let all = steps.entry(stage.clone()).or_default();
                                all.0 += 1;
                                all.1 += ns;
                                for (n, (c, t)) in &mine {
                                    let e = all.2.entry(n).or_default();
                                    *e = (e.0 + c, e.1 + t);
                                }
                            }
                            let mut slowest = slowest.lock().unwrap();
                            slowest.push((ns, format!("{name} {} {stage} {size} bytes form={form:?}", source.label()), mine));
                            slowest.sort_by_key(|s| std::cmp::Reverse(s.0));
                            slowest.truncate(60);
                        }
                    });
                }
            });
        }
    }
    let mut out = format!("shader times, {threads} threads of {cores}\n");
    let table = |out: &mut String, all: &Steps, total: u64, most: usize| {
        let mut rows: Vec<_> = all.iter().collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.1));
        for (n, (c, t)) in rows.iter().filter(|r| r.1.1 > 0).take(most) {
            let _ = writeln!(out, "  {:5.1} %  {:10.1} ms  {c:>10}x  {n}", 100.0 * *t as f64 / total.max(1) as f64, *t as f64 / 1e6);
        }
        for (n, (c, _)) in rows.iter().filter(|r| r.1.1 == 0) {
            let _ = writeln!(out, "                        {c:>10}   {n}");
        }
    };
    for (stage, (n, ns, all)) in steps.into_inner().unwrap() {
        let _ = writeln!(out, "\n{stage}: {n} shaders, {:.1} s, {:.2} ms each", ns as f64 / 1e9, ns as f64 / 1e6 / n as f64);
        table(&mut out, &all, ns, 80);
    }
    let _ = writeln!(out, "\nslowest");
    for (ns, what, all) in slowest.into_inner().unwrap() {
        let _ = writeln!(out, "{:.1} ms  {what}", ns as f64 / 1e6);
        table(&mut out, &all, ns, 8);
    }
    let _ = writeln!(out, "\nwith and without the loop fix");
    for line in changed.into_inner().unwrap() {
        let _ = writeln!(out, "{line}");
    }
    println!("{out}");
    if let Some(file) = write {
        std::fs::write(file, out).with_context(|| format!("writing {}", file.display()))?;
    }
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
                    let shader = emit::translate(&container);
                    let pixel = matches!(&shader, Ok(s) if s.stage == HwStage::Ps);
                    let masked = pixel.then(|| emit::translate_quad_masked(&container));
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

/// `ok`, the stage, the container's size and digest, and the digest of what
/// the host binds; or why there is none.
fn outcome(result: Result<HostShader, ShaderError>) -> String {
    match result {
        Ok(mut shader) => {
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
        // Not its text, which names a place in the translator's source.
        Err(ShaderError::Failed(_)) => "panicked".into(),
        Err(e) => format!("refused: {e}").replace(['\r', '\n'], " "),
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

#[cfg(any())]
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
        assert_eq!(super::outcome(Err(ShaderError::Failed("a fault".into()))), "panicked");
    }
}
