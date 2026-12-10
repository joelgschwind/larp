//! Tables for the translator's own small keys (value and block numbers).
//!
//! A table most of a program's values are in is a [`PerValue`]: they are numbered from zero.
//! The others are hash tables. The standard ones hash with SipHash under random keys, against senders who pick keys that
//! collide. Nothing here comes from such a sender. FxHash's multiply and rotate translates a
//! shader in 7 to 15 % less time (synthetic compute programs; most for a console wave of 64 on
//! a host with waves of 32). It has no random keys either, so a table has the same order in
//! every run, and nothing that goes through one can make the same shader come out differently.

use std::hash::{BuildHasherDefault, Hasher};

use crate::ir::{NONE, Value};

pub type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<FxHasher>>;

#[derive(Default)]
pub struct FxHasher(u64);

impl Hasher for FxHasher {
    /// The product's high bits are the good ones; the tables also use the low ones.
    #[inline]
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.write_u64(u64::from_le_bytes(*word));
        }
        if !rest.is_empty() {
            let mut word = [0; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }

    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.write_u64(u64::from(n));
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// Something for each of many of a program's values. Used as a `HashMap<Value, T>`, but a list
/// by the value's number; it has no order to iterate in by design.
#[derive(Debug, Clone)]
pub(crate) struct PerValue<T>(Vec<Option<T>>);

impl<T> Default for PerValue<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> PerValue<T> {
    #[inline]
    pub fn get(&self, v: &Value) -> Option<&T> {
        self.0.get(v.0 as usize)?.as_ref()
    }

    #[inline]
    pub fn contains_key(&self, v: &Value) -> bool {
        self.get(v).is_some()
    }

    #[inline]
    pub fn insert(&mut self, v: Value, x: T) -> Option<T> {
        // (a list that long would end the process, a panic ends one translation)
        assert_ne!(v, NONE, "a value that was never made");
        let n = v.0 as usize;
        if n >= self.0.len() {
            self.0.resize_with(n + 1, || None);
        }
        self.0[n].replace(x)
    }

    #[inline]
    pub fn remove(&mut self, v: &Value) -> Option<T> {
        self.0.get_mut(v.0 as usize)?.take()
    }
}

impl<T> std::ops::Index<&Value> for PerValue<T> {
    type Output = T;

    fn index(&self, v: &Value) -> &T {
        self.get(v).expect("the value is in the table")
    }
}

impl<T> Extend<(Value, T)> for PerValue<T> {
    fn extend<I: IntoIterator<Item = (Value, T)>>(&mut self, all: I) {
        for (v, x) in all {
            self.insert(v, x);
        }
    }
}

impl<T> FromIterator<(Value, T)> for PerValue<T> {
    fn from_iter<I: IntoIterator<Item = (Value, T)>>(all: I) -> Self {
        let mut table = Self::default();
        table.extend(all);
        table
    }
}

/// A list for each of a program's values, all in one piece of memory.
#[derive(Debug, Default)]
pub(crate) struct Lists<T> {
    /// Where each value's list ends, by its number; it begins where the one before ends.
    ends: Vec<u32>,
    all: Vec<T>,
}

impl<T: Copy> Lists<T> {
    /// The lists of `entries`, each in the order its entries come in.
    pub fn of(entries: impl Iterator<Item = (Value, T)> + Clone) -> Self {
        // How long each list is, then where it begins, then, as it fills, where it ends.
        let mut ends: Vec<u32> = Vec::new();
        let mut first = None;
        for (v, x) in entries.clone() {
            assert_ne!(v, NONE, "a value that was never made");
            let n = v.0 as usize;
            if n >= ends.len() {
                ends.resize(n + 1, 0);
            }
            ends[n] += 1;
            first.get_or_insert(x);
        }
        let mut begin = 0;
        for end in &mut ends {
            begin += std::mem::replace(end, begin);
        }
        let mut all = first.map_or(Vec::new(), |x| vec![x; begin as usize]);
        for (v, x) in entries {
            let end = &mut ends[v.0 as usize];
            all[*end as usize] = x;
            *end += 1;
        }
        Self { ends, all }
    }

    /// The list of `v`, empty if nothing was entered for it.
    pub fn get(&self, v: Value) -> &[T] {
        let n = v.0 as usize;
        let Some(&end) = self.ends.get(n) else {
            return &[];
        };
        let begin = if n == 0 { 0 } else { self.ends[n - 1] };
        &self.all[begin as usize..end as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_per_value_table_is_a_map() {
        let mut table: PerValue<u8> = [(Value(3), 1), (Value(0), 2), (Value(3), 3)]
            .into_iter()
            .collect();
        assert_eq!([0, 1, 3, 4].map(|n| table.get(&Value(n)).copied()), [Some(2), None, Some(3), None]);
        assert_eq!(table.insert(Value(7), 4), None);
        assert_eq!((table.remove(&Value(0)), table.remove(&Value(9))), (Some(2), None));
        assert!(!table.contains_key(&Value(0)) && table[&Value(7)] == 4);
    }

    #[test]
    fn lists_keep_the_order_of_their_entries() {
        let entries = [(2, 'a'), (0, 'b'), (2, 'c'), (5, 'd'), (2, 'e')].map(|(v, x)| (Value(v), x));
        let lists = Lists::of(entries.into_iter());
        let all: Vec<String> = (0..7).map(|v| lists.get(Value(v)).iter().collect()).collect();
        assert_eq!(all, ["b", "", "ace", "", "", "d", ""]);
        assert!(Lists::<u8>::of([].into_iter()).get(Value(0)).is_empty());
    }
}
