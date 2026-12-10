use std::collections::HashSet;
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key(blake3::Hash);

impl Key {
    /// A change here orphans every entry on the users' disks.
    fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        Key(h.finalize())
    }
}

/// Conversion results in a folder of the user's, one file each, named by what
/// they were made from. Processes may share the folder.
#[derive(Debug)]
pub struct Cache {
    root: PathBuf,
    /// What threads of this process are converting now.
    converting: Mutex<HashSet<Key>>,
    /// Told whenever one of those ends.
    ended: Condvar,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache { root, converting: Mutex::default(), ended: Condvar::new() })
    }

    fn path_for(&self, key: Key) -> PathBuf {
        let hex = key.0.to_hex();
        let (dir, name) = hex.split_at(2);
        // Room for both at once: every lookup comes by here.
        let mut path = PathBuf::with_capacity(self.root.as_os_str().len() + hex.len() + 2);
        path.extend([self.root.as_os_str(), dir.as_ref(), name.as_ref()]);
        path
    }

    /// The file that holds the converted `input`, converting it first if there
    /// is none. Of several threads that ask for the same, one converts and the
    /// others wait for it; if it fails, the next one tries.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let looking = larp_tracy::zone!("cache: look up");
        let key = Key::new(converter, input);
        let path = self.path_for(key);
        let found = path.is_file();
        drop(looking);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.0, "cache: hit");
            return Ok(path);
        }
        let _turn = self.turn(key);
        if path.is_file() {
            return Ok(path);
        }
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let _zone = larp_tracy::zone!("cache: write");
        match publish(&path, &output) {
            Ok(()) => Ok(path),
            // Another process has published the same meanwhile, and keeps the
            // file from being replaced.
            Err(_) if path.is_file() => Ok(path),
            Err(e) => Err(e).with_context(|| format!("writing {}", path.display())),
        }
    }

    /// Waits until no other thread converts `key`; none does while the result
    /// lives.
    fn turn(&self, key: Key) -> Turn<'_> {
        let mut converting = self
            .ended
            .wait_while(self.converting(), |converting| converting.contains(&key))
            .unwrap_or_else(PoisonError::into_inner);
        converting.insert(key);
        Turn { cache: self, key }
    }

    fn converting(&self) -> MutexGuard<'_, HashSet<Key>> {
        self.converting.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A thread's turn to convert a key, over when dropped, also by a panic.
struct Turn<'a> {
    cache: &'a Cache,
    key: Key,
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.cache.converting().remove(&self.key);
        self.cache.ended.notify_all();
    }
}

/// Writes `output` to `path`, under another name until it is whole, so that
/// no reader finds a part of it.
fn publish(path: &Path, output: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().expect("an entry lies in a folder of the cache");
    std::fs::create_dir_all(dir)?;
    let (tmp, mut file) = loop {
        let tmp = temporary_in(dir);
        match File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            // Left by a process that died while it wrote.
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    };
    let written = file.write_all(output);
    drop(file);
    let published = written.and_then(|()| std::fs::rename(&tmp, path));
    if published.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    published
}

static TEMPORARIES: AtomicU64 = AtomicU64::new(0);

/// A name no other thread or running process gives.
fn temporary_in(dir: &Path) -> PathBuf {
    let n = TEMPORARIES.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    struct TestDir(Cache);

    impl TestDir {
        fn new() -> Self {
            Self(Cache::open(temporary_in(&std::env::temp_dir())).unwrap())
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.root);
        }
    }

    struct TestConverter<F>(F);

    impl<F: Fn(&[u8]) -> Result<Vec<u8>> + Send + Sync> Converter for TestConverter<F> {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            (self.0)(input)
        }
    }

    #[test]
    fn one_cold_conversion_for_concurrent_requests() {
        const WORKERS: usize = 16;
        let dir = TestDir::new();
        let cache = &dir.0;
        let start = Barrier::new(WORKERS);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            Ok(input.iter().rev().copied().collect())
        });
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"test").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"tset");
                });
            }
        });
        let warm = cache.get_or_convert(&converter, b"test").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"tset");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(cache.converting().is_empty());
    }

    #[test]
    fn different_keys_can_convert_in_parallel() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let entered = (Mutex::new(0usize), Condvar::new());
        let converter = TestConverter(|input: &[u8]| {
            let (count, ready) = &entered;
            let mut count = count.lock().unwrap();
            *count += 1;
            ready.notify_all();
            let (_count, deadline) = ready
                .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 2)
                .unwrap();
            assert!(!deadline.timed_out(), "independent keys were serialized");
            Ok(input.to_vec())
        });
        std::thread::scope(|scope| {
            for input in [b"one", b"two"] {
                let converter = &converter;
                scope.spawn(move || {
                    let path = cache.get_or_convert(converter, input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), input);
                });
            }
        });
    }

    struct KeyHelper;

    impl Converter for KeyHelper {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _input: &[u8]) -> Result<Vec<u8>> {
            unreachable!("KeyHelper only computes cache keys")
        }
    }

    #[test]
    fn concurrent_publisher_final_file_is_accepted() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let published = b"published-by-concurrent-process".to_vec();
        let published_for_closure = published.clone();
        // Stands in for a concurrent process that published the same key and
        // still holds the file open without sharing, so our rename cannot
        // replace it and fails even though the destination exists.
        let holder: Arc<Mutex<Option<std::fs::File>>> = Arc::new(Mutex::new(None));
        #[cfg(windows)]
        let holder_for_closure = Arc::clone(&holder);
        let converter = TestConverter(move |input: &[u8]| {
            let dest = cache.path_for(Key::new(&KeyHelper, input));
            std::fs::create_dir_all(dest.parent().expect("hashed path has a parent")).unwrap();
            std::fs::write(&dest, &published_for_closure).unwrap();
            // Compile-time gate: `std::os::windows` does not exist on other
            // targets, so a runtime `cfg!(windows)` would not compile there.
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .share_mode(0)
                    .open(&dest)
                    .unwrap();
                *holder_for_closure.lock().unwrap() = Some(file);
            }
            Ok(published_for_closure.clone())
        });
        let path = cache.get_or_convert(&converter, b"race").unwrap();
        drop(holder.lock().unwrap().take());
        assert_eq!(std::fs::read(&path).unwrap(), published);
    }

    #[test]
    fn stale_tmp_file_does_not_poison_conversion() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let converter = TestConverter(|input: &[u8]| Ok(input.to_vec()));
        let path = cache.path_for(Key::new(&converter, b"stale-tmp"));
        let out_dir = path.parent().unwrap();
        std::fs::create_dir_all(out_dir).unwrap();
        // Occupy the next batch of temp names this process would generate so
        // the write path is guaranteed to hit a stale `.tmp-*` file.
        let base = TEMPORARIES.load(Ordering::Relaxed);
        for i in base..base + 64 {
            let stale = out_dir.join(format!(".tmp-{}-{i}", std::process::id()));
            std::fs::write(&stale, b"junk").unwrap();
        }
        let published = cache
            .get_or_convert(&converter, b"stale-tmp")
            .expect("stale .tmp file must not fail the conversion");
        assert_eq!(std::fs::read(&published).unwrap(), b"stale-tmp");
    }

    #[test]
    fn failed_conversion_can_be_retried() {
        let dir = TestDir::new();
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            anyhow::ensure!(calls.fetch_add(1, Ordering::Relaxed) != 0, "first attempt");
            Ok(input.to_vec())
        });
        assert!(dir.0.get_or_convert(&converter, b"retry").is_err());
        let path = dir.0.get_or_convert(&converter, b"retry").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"retry");
        assert!(dir.0.converting().is_empty());
    }

    /// Where an entry lies, taken from the version before this test: another
    /// place for the same input means that every user's entries are made anew.
    #[test]
    fn entries_stay_where_earlier_versions_put_them() {
        let dir = TestDir::new();
        let path = dir.0.path_for(Key::new(&KeyHelper, b"an input"));
        let entry = path.strip_prefix(&dir.0.root).unwrap();
        assert_eq!(entry, Path::new("44").join("443c2f4c3fa06c09662702a8836d5ab2fe041c64b270416f06d9cde365c3b8"));
    }

    #[test]
    fn a_thread_waiting_for_a_conversion_that_panics_converts_itself() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let (started, calls) = (Barrier::new(2), AtomicUsize::new(0));
        let converter = TestConverter(|input: &[u8]| {
            if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                started.wait();
                std::thread::sleep(Duration::from_millis(50));
                panic!("the first conversion");
            }
            Ok(input.to_vec())
        });
        std::thread::scope(|scope| {
            let first = scope.spawn(|| cache.get_or_convert(&converter, b"input"));
            started.wait();
            let path = cache.get_or_convert(&converter, b"input").unwrap();
            assert_eq!(std::fs::read(path).unwrap(), b"input");
            assert!(first.join().is_err());
        });
        assert!(cache.converting().is_empty());
    }

    #[test]
    fn a_result_that_cannot_be_written_is_an_error_that_names_the_file() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let converter = TestConverter(|input: &[u8]| Ok(input.to_vec()));
        let path = cache.path_for(Key::new(&converter, b"input"));
        // A folder in the entry's place: the rename onto it fails.
        std::fs::create_dir_all(path.join("in the way")).unwrap();
        let error = cache.get_or_convert(&converter, b"input").unwrap_err();
        assert!(format!("{error:#}").contains(&path.display().to_string()), "{error:#}");
        // The temporary file is gone, and the entry can be made once it fits.
        assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
        std::fs::remove_dir_all(&path).unwrap();
        assert_eq!(cache.get_or_convert(&converter, b"input").unwrap(), path);
    }
}
