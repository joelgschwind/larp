//! The display language and its messages. Protocol text and saved option
//! values stay English.
//!
//! The catalogs are `locales/*.json`, made into static tables by `build.rs`:
//! every language has its texts in the order of the one sorted list of keys,
//! so a lookup is one search whatever the language, and allocates nothing.

use std::fmt::Display;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const LANGUAGE: &str = "LARP_LANGUAGE";

struct Catalog {
    tag: &'static str,
    name: &'static str,
    aliases: &'static [&'static str],
    /// The texts of [`KEYS`], in its order; the English one where the
    /// language has none.
    messages: &'static [&'static str; MESSAGES],
}

include!(concat!(env!("OUT_DIR"), "/locales.rs"));

/// The language in use, an index of [`CATALOGS`]. Only the index is shared
/// (the tables are static), so it needs no ordering.
static SELECTED: AtomicUsize = AtomicUsize::new(ENGLISH);

/// The catalog for a language tag: its own, or that of the tag with its last
/// subtags left out (`de-AT` is `de`). Takes POSIX locale names too
/// (`pt_BR.UTF-8`).
fn find_index(tag: &str) -> Option<usize> {
    let tag = tag.trim().split(['.', '@']).next().unwrap_or_default().replace('_', "-");
    let mut candidate = tag.as_str();
    loop {
        let found = CATALOGS.iter().position(|locale| {
            std::iter::once(&locale.tag)
                .chain(locale.aliases)
                .any(|name| name.eq_ignore_ascii_case(candidate))
        });
        if found.is_some() {
            return found;
        }
        (candidate, _) = candidate.rsplit_once('-')?;
    }
}

pub fn language_tag(tag: &str) -> Option<&'static str> {
    find_index(tag).map(|index| CATALOGS[index].tag)
}

pub fn language_name(tag: &str) -> Option<&'static str> {
    find_index(tag).map(|index| CATALOGS[index].name)
}

/// The catalog for what was asked for. Nothing, an empty value, `auto` and
/// `system` ask for the first of the system's languages there is a catalog
/// for; a language there is none for is English, with a warning.
fn select_index(asked: Option<&str>, system: impl FnOnce() -> Vec<String>) -> usize {
    let asked = asked.map(str::trim).filter(|tag| {
        !tag.is_empty() && !tag.eq_ignore_ascii_case("auto") && !tag.eq_ignore_ascii_case("system")
    });
    let found = match asked {
        Some(tag) => {
            let found = find_index(tag);
            if found.is_none() {
                tracing::warn!("language: there is no {tag:?}, English is used");
            }
            found
        }
        None => system().iter().find_map(|tag| find_index(tag)),
    };
    found.unwrap_or(ENGLISH)
}

/// Picks the language at the start: `explicit` (the command line's), else
/// `LARP_LANGUAGE`, else the system's.
pub fn initialize(explicit: Option<&str>) {
    match explicit.filter(|tag| !tag.trim().is_empty()) {
        Some(tag) => set_language(Some(tag)),
        None => set_language(std::env::var(LANGUAGE).ok().as_deref()),
    }
}

/// Switches the language while running (the settings menu); `None` and
/// `auto` are the system's.
pub fn set_language(tag: Option<&str>) {
    SELECTED.store(select_index(tag, system_languages), Ordering::Relaxed);
}

#[cfg(windows)]
fn system_languages() -> Vec<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserPreferredUILanguages(flags: u32, count: *mut u32, names: *mut u16, size: *mut u32) -> i32;
    }

    const MUI_LANGUAGE_NAME: u32 = 8;
    let (mut count, mut size) = (0, 0);
    // SAFETY: a null buffer queries the required count of UTF-16 units.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, std::ptr::null_mut(), &mut size) } == 0 {
        return Vec::new();
    }
    let mut names = vec![0; size as usize];
    // SAFETY: the UTF-16 output buffer contains size units.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, names.as_mut_ptr(), &mut size) } == 0 {
        return Vec::new();
    }
    names
        .split(|&unit| unit == 0)
        .take_while(|tag| !tag.is_empty())
        .map(String::from_utf16_lossy)
        .collect()
}

#[cfg(not(windows))]
fn system_languages() -> Vec<String> {
    ["LC_ALL", "LC_MESSAGES", "LANG"]
        .into_iter()
        .find_map(|key| std::env::var(key).ok().filter(|tag| !tag.is_empty()))
        .into_iter()
        .collect()
}

fn current_catalog() -> &'static Catalog {
    &CATALOGS[SELECTED.load(Ordering::Relaxed)]
}

pub fn language() -> &'static str {
    current_catalog().tag
}

/// The message `key` names, `None` if there is no such key.
pub fn lookup(key: &str) -> Option<&'static str> {
    let index = KEYS.binary_search_by(|&k| k.cmp(key)).ok()?;
    Some(current_catalog().messages[index])
}

/// The message `key` names, or `key` itself if there is no such key.
pub fn text(key: &str) -> &str {
    lookup(key).unwrap_or(key)
}

/// `message` with each `{n}` replaced by argument `n`; any other brace stays.
fn format_template(mut message: &str, args: &[&dyn Display]) -> String {
    use std::fmt::Write;

    let mut out = String::with_capacity(message.len());
    while let Some((before, rest)) = message.split_once('{') {
        out.push_str(before);
        if let Some((index, after)) = rest.split_once('}')
            && let Ok(index) = index.parse::<usize>()
            && let Some(value) = args.get(index)
        {
            let _ = write!(out, "{value}");
            message = after;
        } else {
            out.push('{');
            message = rest;
        }
    }
    out.push_str(message);
    out
}

/// [`text`], with each `{n}` in it replaced by argument `n`.
pub fn format(key: &str, args: &[&dyn Display]) -> String {
    format_template(text(key), args)
}

/// Terminal / overlay column width of a single Unicode scalar value:
/// 2 for CJK / full-width characters, 1 for ASCII and European Latin.
pub fn char_width(c: char) -> usize {
    let cp = c as u32;
    // Nearly all text: below every double-width range.
    if cp < 0x1100 {
        return 1;
    }
    if matches!(
        cp,
        0x1100..=0x115F
            | 0x2E80..=0x303E
            | 0x3040..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE6F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x2FFFD
    ) {
        2
    } else {
        1
    }
}

/// Total overlay column width of `text`.
pub fn display_width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn tags_normalise_separators_encodings_aliases_and_subtags() {
        assert_eq!(language_tag("en"), Some("en"));
        assert_eq!(language_tag("en-GB"), Some("en"));
        assert_eq!(language_tag("en_US.UTF-8"), Some("en"));
        assert_eq!(language_tag("de-AT"), Some("de"));
        assert_eq!(language_tag("fr-CA"), Some("fr"));
        assert_eq!(language_tag("es-ES"), Some("es"));
        assert_eq!(language_tag("es_MX.UTF-8"), Some("es"));
        assert_eq!(language_tag("pl-PL"), Some("pl"));
        assert_eq!(language_tag("pt"), Some("pt-BR"));
        assert_eq!(language_tag("pt-BR"), Some("pt-BR"));
        assert_eq!(language_tag("pt_BR.UTF-8"), Some("pt-BR"));
        assert_eq!(language_tag("ru"), Some("ru"));
        assert_eq!(language_tag("ru-RU"), Some("ru"));
        assert_eq!(language_tag("ru_RU.UTF-8"), Some("ru"));
        assert_eq!(language_tag("tr-TR"), Some("tr"));
        assert_eq!(language_tag("ZH_cn.UTF-8@Hans"), Some("zh-CN"));
        assert_eq!(language_tag("zh-Hant-TW"), Some("zh-TW"));
        assert_eq!(language_tag("zh-HK"), Some("zh-TW"));
        assert_eq!(language_tag("  zh-CN  "), Some("zh-CN"));
        assert_eq!(language_tag(""), None);
        assert_eq!(language_tag("xx-YY"), None);
    }

    #[test]
    fn a_named_language_is_taken_and_auto_or_nothing_is_the_systems() {
        let select = |asked, system: &[&str]| {
            CATALOGS[select_index(asked, || system.iter().map(|&s| s.to_owned()).collect())].tag
        };
        for asked in [None, Some(""), Some("   "), Some("auto"), Some("SYSTEM")] {
            assert_eq!(select(asked, &["xx_YY.UTF-8", "zh_CN.UTF-8", "de"]), "zh-CN", "{asked:?}");
            assert_eq!(select(asked, &[]), "en", "{asked:?}");
        }
        // An unknown language is English, not the system's.
        assert_eq!(select(Some("xx-YY"), &["zh-CN"]), "en");
        // The system is not asked when a language is named.
        assert_eq!(CATALOGS[select_index(Some("de"), || unreachable!())].tag, "de");
    }

    #[test]
    fn templates_replace_numbered_arguments_and_keep_other_braces_literal() {
        assert_eq!(
            format_template("{1} of {0} ({0} again)", &[&"two", &1]),
            "1 of two (two again)"
        );
        assert_eq!(
            format_template("missing {2}, named {name}, trailing {", &[&"a"]),
            "missing {2}, named {name}, trailing {"
        );
    }

    #[test]
    fn display_width_counts_cjk_double_and_latin_single() {
        assert_eq!(display_width("Settings"), 8);
        assert_eq!(display_width("Français / Türkçe / Łódź"), 24);
        assert_eq!(display_width("设置 Settings"), 13);
        assert_eq!(display_width("繁體中文"), 8);
    }

    fn placeholders(text: &str) -> BTreeSet<&str> {
        let mut set = BTreeSet::new();
        let mut rest = text;
        while let Some((_, after_open)) = rest.split_once('{') {
            if let Some((token, after_close)) = after_open.split_once('}') {
                set.insert(token);
                rest = after_close;
            } else {
                break;
            }
        }
        set
    }

    /// The one test that changes the language of the process.
    #[test]
    fn a_lookup_follows_the_language_and_an_unknown_key_is_itself() {
        for catalog in &CATALOGS {
            set_language(Some(catalog.tag));
            assert_eq!(language(), catalog.tag);
            for (key, message) in KEYS.iter().zip(catalog.messages) {
                assert_eq!(lookup(key), Some(*message), "{}: {key}", catalog.tag);
            }
        }
        for unknown in ["", "menu", "menu.no_such_key", "zzz.zzz"] {
            assert_eq!(lookup(unknown), None);
            assert_eq!(text(unknown), unknown);
        }
        set_language(Some("en"));
    }

    #[test]
    fn every_language_is_complete_and_keeps_english_placeholders() {
        assert_eq!(CATALOGS.len(), 11, "expected 11 bundled languages");
        assert!(UNTRANSLATED.is_empty(), "messages without a translation: {UNTRANSLATED:?}");
        assert!(KEYS.is_sorted(), "a lookup searches them by halves");
        let mut seen = BTreeSet::new();
        for catalog in &CATALOGS {
            for id in std::iter::once(&catalog.tag).chain(catalog.aliases) {
                assert!(seen.insert(id.to_ascii_lowercase()), "duplicate locale tag or alias {id:?}");
            }
            for ((key, message), base) in KEYS.iter().zip(catalog.messages).zip(CATALOGS[ENGLISH].messages) {
                assert_eq!(
                    placeholders(message),
                    placeholders(base),
                    "{}: placeholder mismatch on {key:?}",
                    catalog.tag
                );
            }
        }
    }
}
