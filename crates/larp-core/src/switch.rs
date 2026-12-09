//! On/off switches, and variables that take one of a few words, read from
//! the environment.
//!
//! The switch words: `1`, `on`, `true` and `yes` turn a switch on; `0`,
//! `off`, `false`, `no` and an empty value turn it off. Any other value turns
//! the switch on, with a warning. A word variable ([`word`]) takes one of the
//! words its reader lists. Both ignore case, and surrounding whitespace,
//! which cmd keeps: `set LARP_X=0 && ...` stores `"0 "`.

use std::ffi::OsStr;

/// Read the switch `name` from the environment: off when unset or an off
/// word, on for an on word, and on with a warning for any other value. Each
/// call reads the variable again and warns again, so a caller that needs a
/// fixed answer caches it.
pub fn on(name: &str) -> bool {
    value_on(name, std::env::var_os(name).as_deref())
}

/// Read a switch from a value already read, as [`on`] does; `name` is only
/// for the warning.
fn value_on(name: &str, value: Option<&OsStr>) -> bool {
    let Some(raw) = value else {
        return false;
    };
    switch_word(raw.to_string_lossy().trim()).unwrap_or_else(|| {
        tracing::warn!("{name}: {raw:?} is not a switch word, read as on; use 1 or 0");
        true
    })
}

/// What a switch word says, `None` for any other word.
fn switch_word(word: &str) -> Option<bool> {
    let is = |words: &[&str]| words.iter().any(|w| w.eq_ignore_ascii_case(word));
    if is(&["1", "on", "true", "yes"]) {
        Some(true)
    } else if is(&["", "0", "off", "false", "no"]) {
        Some(false)
    } else {
        None
    }
}

/// Read the word variable `name` from the environment: the one of `words`
/// it is set to, `None` when unset or empty, and `None` with a warning for
/// any other value (the caller decides what `None` means). Each call reads
/// the variable again and warns again, so a caller that needs a fixed answer
/// caches it.
pub fn word<'a>(name: &str, words: &[&'a str]) -> Option<&'a str> {
    word_in(name, std::env::var_os(name).as_deref(), words)
}

/// Read a word variable from a value already read, as [`word`] does; `name`
/// is only for the warning. For a reader that keeps its own value parser.
pub fn word_in<'a>(name: &str, value: Option<&OsStr>, words: &[&'a str]) -> Option<&'a str> {
    let raw = value?;
    let lossy = raw.to_string_lossy();
    let said = lossy.trim();
    if said.is_empty() {
        return None;
    }
    let found = words.iter().copied().find(|w| w.eq_ignore_ascii_case(said));
    if found.is_none() {
        let list = words.join(", ");
        tracing::warn!("{name}: {raw:?} is none of {list}; ignored");
    }
    found
}

#[cfg(test)]
mod tests {
    use super::{switch_word, value_on, word_in};
    use std::ffi::OsStr;

    fn on(value: &str) -> bool {
        value_on("LARP_TEST", Some(OsStr::new(value)))
    }

    #[test]
    fn unset_and_off_words_are_off() {
        assert!(!value_on("LARP_TEST", None), "unset");
        for value in ["0", "", "off", "OFF", "false", "No", " 0", "0 ", "0\r", " off "] {
            assert!(!on(value), "{value:?} should be an off word");
        }
    }

    #[test]
    fn on_words_are_on() {
        for value in ["1", "on", "yes", "TRUE", " 1 "] {
            assert!(on(value), "{value:?} should be on");
            assert_eq!(switch_word(value.trim()), Some(true), "{value:?} should be an on word");
        }
    }

    #[test]
    fn any_other_value_is_no_switch_word_and_reads_as_on() {
        for value in ["2", "00", "offline", "disabled", "\"0\""] {
            assert_eq!(switch_word(value), None, "{value:?} should not be a switch word");
            assert!(on(value), "{value:?} should read as on");
        }
    }

    const WORDS: &[&str] = &["fast", "title", "free"];

    fn word_str(value: &str) -> Option<&'static str> {
        word_in("LARP_TEST", Some(OsStr::new(value)), WORDS)
    }

    #[test]
    fn word_unset_and_empty_are_none() {
        assert_eq!(word_in("LARP_TEST", None, WORDS), None, "unset");
        for value in ["", " ", "\r\n"] {
            assert_eq!(word_str(value), None, "{value:?} reads as unset");
        }
    }

    #[test]
    fn word_finds_each_listed_word_whatever_its_case_and_padding() {
        for (value, word) in [
            ("fast", "fast"),
            ("title", "title"),
            ("free", "free"),
            ("FREE", "free"),
            ("FAST", "fast"),
            ("Title", "title"),
            (" free ", "free"),
            ("free\r", "free"),
        ] {
            assert_eq!(word_str(value), Some(word), "{value:?} should be {word:?}");
        }
    }

    #[test]
    fn word_reads_other_values_as_unset() {
        // `fre` and `freely` are near the word `free`; `1` is a switch word,
        // not one of these.
        for value in ["fre", "freely", "fast title", "\"free\"", "1", "0"] {
            assert_eq!(word_str(value), None, "{value:?} should not be a word");
        }
    }

    #[cfg(unix)]
    #[test]
    fn word_reads_a_value_that_is_not_utf8_as_unset() {
        use std::os::unix::ffi::OsStrExt;
        let value = OsStr::from_bytes(b"fre\xffe");
        assert_eq!(word_in("LARP_TEST", Some(value), WORDS), None);
    }

    #[cfg(windows)]
    #[test]
    fn word_reads_a_value_that_is_not_utf16_text_as_unset() {
        use std::os::windows::ffi::OsStringExt;
        // `free` with a lone surrogate in it.
        let value = std::ffi::OsString::from_wide(&[0x66, 0x72, 0xD800, 0x65, 0x65]);
        assert_eq!(word_in("LARP_TEST", Some(&value), WORDS), None);
    }

    #[test]
    fn word_with_no_words_reads_everything_as_unset() {
        assert_eq!(word_in("LARP_TEST", Some(OsStr::new("fast")), &[]), None);
    }
}
