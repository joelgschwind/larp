//! A table that only grows, for what the title's render threads look up in
//! the middle of their work.
//!
//! Looking up takes no lock and writes nothing shared, so threads do not
//! wait for each other. Adding is one exchange of a pointer: there is never
//! a moment in which the whole table is moved to a larger place, which for a
//! hash map of a hundred thousand entries stops every thread for
//! milliseconds. What makes it this simple is that an entry stays, at its
//! address, for the life of the process.

use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, Ordering};

/// Values by keys of `K` words, in `N` lists (a power of two, of the order
/// of the entries expected: more make the lists longer, not wrong).
pub struct Kept<V: 'static, const K: usize, const N: usize> {
    lists: [AtomicPtr<Entry<V, K>>; N],
}

struct Entry<V: 'static, const K: usize> {
    key: [usize; K],
    value: V,
    /// The entries that were in the list before this one.
    next: Option<&'static Entry<V, K>>,
}

// `lists` alone would make every `Kept` shareable: it hands out `&V` to all
// threads, and takes a `V` made on any.
impl<V: Default + Send + Sync + 'static, const K: usize, const N: usize> Kept<V, K, N> {
    pub const fn new() -> Self {
        const { assert!(N.is_power_of_two() && N > 1) };
        Kept { lists: [const { AtomicPtr::new(null_mut()) }; N] }
    }

    fn list(&self, key: &[usize; K]) -> &AtomicPtr<Entry<V, K>> {
        // The keys are addresses and small numbers: the product's high bits
        // depend on all of a word's.
        let hash = key.iter().fold(0u64, |hash, &word| (hash.rotate_left(29) ^ word as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        &self.lists[(hash >> (64 - N.trailing_zeros())) as usize]
    }

    /// The first entry of a list, as another thread may just have put it.
    fn first(list: &AtomicPtr<Entry<V, K>>) -> Option<&'static Entry<V, K>> {
        // SAFETY: null, or an entry `get_or_add` leaked, complete before it
        // was released into the list.
        unsafe { list.load(Ordering::Acquire).as_ref() }
    }

    fn find(mut entry: Option<&'static Entry<V, K>>, key: &[usize; K]) -> Option<&'static V> {
        while let Some(e) = entry {
            if e.key == *key {
                return Some(&e.value);
            }
            entry = e.next;
        }
        None
    }

    /// The value of `key`, if it has one.
    pub fn get(&self, key: [usize; K]) -> Option<&'static V> {
        Self::find(Self::first(self.list(&key)), &key)
    }

    /// The value of `key`: the same one for every thread that asks, a
    /// default one at first.
    pub fn get_or_add(&self, key: [usize; K]) -> &'static V {
        let list = self.list(&key);
        let mut first = Self::first(list);
        if let Some(value) = Self::find(first, &key) {
            return value;
        }
        let new = Box::into_raw(Box::new(Entry { key, value: V::default(), next: first }));
        loop {
            let old = first.map_or(null_mut(), |e| std::ptr::from_ref(e).cast_mut());
            if list.compare_exchange(old, new, Ordering::Release, Ordering::Relaxed).is_ok() {
                // SAFETY: leaked above, and only read from now on.
                return unsafe { &(*new).value };
            }
            // Another thread added to the list, perhaps this key.
            first = Self::first(list);
            if let Some(value) = Self::find(first, &key) {
                // SAFETY: made above and never in the list.
                drop(unsafe { Box::from_raw(new) });
                return value;
            }
            // SAFETY: not in the list yet, so this thread's alone.
            unsafe { (*new).next = first };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn a_key_keeps_its_value_and_its_place() {
        // Two lists, so that most entries share one.
        static TABLE: Kept<AtomicU64, 2, 2> = Kept::new();
        assert!(TABLE.get([1, 2]).is_none());
        let values: Vec<_> = (0..100).map(|i| TABLE.get_or_add([i, i / 2])).collect();
        for (i, value) in values.iter().enumerate() {
            value.store(i as u64, Ordering::Relaxed);
        }
        for (i, value) in values.iter().enumerate() {
            assert!(std::ptr::eq(TABLE.get([i, i / 2]).unwrap(), *value));
            assert!(std::ptr::eq(TABLE.get_or_add([i, i / 2]), *value));
            assert_eq!(value.load(Ordering::Relaxed), i as u64);
        }
        // The words of a key in another order are another key.
        assert!(TABLE.get([2, 4]).is_none());
    }

    #[test]
    fn threads_that_add_the_same_keys_get_the_same_values() {
        const KEYS: usize = 2000;
        const THREADS: usize = 8;
        static TABLE: Kept<AtomicU64, 1, 16> = Kept::new();
        let start = std::sync::Barrier::new(THREADS);
        std::thread::scope(|threads| {
            for _ in 0..THREADS {
                threads.spawn(|| {
                    start.wait();
                    for key in 0..KEYS {
                        TABLE.get_or_add([key * 64]).fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        // A value lost to another thread's would have lost its count.
        for key in 0..KEYS {
            assert_eq!(TABLE.get([key * 64]).unwrap().load(Ordering::Relaxed), THREADS as u64);
        }
    }
}
