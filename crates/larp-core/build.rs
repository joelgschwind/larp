//! Turns `locales/*.json` into the static tables `src/i18n.rs` includes: one
//! sorted list of message keys, and per language its texts in that order.
//!
//! The catalogs need only a small part of JSON (strings, and arrays and
//! objects of them), read here so that the crate has no build dependency.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

struct Locale {
    tag: String,
    name: String,
    aliases: Vec<String>,
    messages: BTreeMap<String, String>,
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src: src.strip_prefix('\u{feff}').unwrap_or(src), pos: 0 }
    }

    /// The next byte that is not whitespace, not consumed.
    fn peek(&mut self) -> Option<u8> {
        let rest = &self.src.as_bytes()[self.pos..];
        self.pos += rest.iter().take_while(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n')).count();
        self.src.as_bytes().get(self.pos).copied()
    }

    fn expect(&mut self, expected: u8) -> Result<(), String> {
        let found = self.peek();
        if found != Some(expected) {
            return Err(self.unexpected(&format!("{:?}", expected as char), found));
        }
        self.pos += 1;
        Ok(())
    }

    fn unexpected(&self, wanted: &str, found: Option<u8>) -> String {
        let found = found.map_or("the end".to_owned(), |b| format!("{:?}", b as char));
        format!("expected {wanted} at byte {}, got {found}", self.pos)
    }

    /// `open`, comma-separated items each read by `item`, `close`.
    fn sequence(
        &mut self,
        open: u8,
        close: u8,
        mut item: impl FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        self.expect(open)?;
        if self.peek() == Some(close) {
            self.pos += 1;
            return Ok(());
        }
        loop {
            item(self)?;
            let found = self.peek();
            match found {
                Some(b',') => self.pos += 1,
                Some(b) if b == close => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(self.unexpected(&format!("',' or {:?}", close as char), found)),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            // The run up to the next byte with a meaning is copied whole. Such
            // a byte is ASCII, so the run ends on a character's boundary.
            let rest = &self.src[self.pos..];
            let run = rest
                .bytes()
                .position(|b| matches!(b, b'"' | b'\\' | 0..0x20))
                .ok_or("unterminated string")?;
            out.push_str(&rest[..run]);
            self.pos += run + 1;
            match rest.as_bytes()[run] {
                b'"' => return Ok(out),
                b'\\' => out.push(self.escape()?),
                control => return Err(format!("unescaped control byte {control:#04x} in string")),
            }
        }
    }

    /// The character an escape stands for, read from behind its backslash.
    fn escape(&mut self) -> Result<char, String> {
        let kind = *self.src.as_bytes().get(self.pos).ok_or("unexpected end after \\")?;
        self.pos += 1;
        Ok(match kind {
            b'"' | b'\\' | b'/' => kind as char,
            b'b' => '\u{0008}',
            b'f' => '\u{000c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let mut units = vec![self.hex4()?];
                if (0xD800..0xDC00).contains(&units[0]) && self.src[self.pos..].starts_with("\\u") {
                    self.pos += 2;
                    units.push(self.hex4()?);
                }
                let text = String::from_utf16(&units).map_err(|_| "unpaired surrogate in \\u escape")?;
                text.chars().next().ok_or("empty \\u escape")?
            }
            _ => return Err(format!("unsupported escape at byte {}", self.pos - 1)),
        })
    }

    fn hex4(&mut self) -> Result<u16, String> {
        let digits = self
            .src
            .get(self.pos..self.pos + 4)
            .filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| format!("expected four hex digits at byte {}", self.pos))?;
        self.pos += 4;
        u16::from_str_radix(digits, 16).map_err(|e| e.to_string())
    }

    fn strings(&mut self) -> Result<Vec<String>, String> {
        let mut items = Vec::new();
        self.sequence(b'[', b']', |p| {
            items.push(p.string()?);
            Ok(())
        })?;
        Ok(items)
    }

    fn messages(&mut self) -> Result<BTreeMap<String, String>, String> {
        let mut map = BTreeMap::new();
        self.sequence(b'{', b'}', |p| {
            let key = p.string()?;
            p.expect(b':')?;
            let text = p.string()?;
            if map.contains_key(&key) {
                return Err(format!("duplicate message key {key:?}"));
            }
            map.insert(key, text);
            Ok(())
        })?;
        Ok(map)
    }

    fn locale(mut self) -> Result<Locale, String> {
        let (mut tag, mut name, mut aliases, mut messages) = (None, None, Vec::new(), None);
        self.sequence(b'{', b'}', |p| {
            let field = p.string()?;
            p.expect(b':')?;
            match field.as_str() {
                "tag" => tag = Some(p.string()?),
                "name" => name = Some(p.string()?),
                "aliases" => aliases = p.strings()?,
                "messages" => messages = Some(p.messages()?),
                _ => return Err(format!("unknown top-level field {field:?}")),
            }
            Ok(())
        })?;
        if self.peek().is_some() {
            return Err(format!("trailing content at byte {}", self.pos));
        }
        let named = |value: Option<String>, field: &str| {
            value.filter(|v| !v.trim().is_empty()).ok_or(format!("missing {field:?}"))
        };
        Ok(Locale {
            tag: named(tag, "tag")?,
            name: named(name, "name")?,
            aliases,
            messages: messages.ok_or("missing \"messages\"")?,
        })
    }
}

/// Keys are lower-case words joined by dots, at least two.
fn is_key(key: &str) -> bool {
    let word = |part: &str| {
        !part.is_empty() && part.bytes().all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_'))
    };
    key.contains('.') && key.split('.').all(word)
}

fn read(path: &Path) -> Result<Locale, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let locale = Parser::new(&text).locale()?;
    match locale.messages.keys().find(|key| !is_key(key)) {
        Some(key) => Err(format!("invalid message key {key:?}")),
        None => Ok(locale),
    }
}

/// The generated source. A message a language lacks gets the English text,
/// and is listed in `UNTRANSLATED` for the test that asks for all of them.
fn tables(locales: &[Locale]) -> Result<String, String> {
    let english = locales.iter().position(|l| l.tag == "en").ok_or("missing English catalog")?;
    let base = &locales[english].messages;
    let keys: Vec<&String> = base.keys().collect();
    let mut untranslated = Vec::new();
    let mut catalogs = String::new();
    for (i, locale) in locales.iter().enumerate() {
        let Locale { tag, name, aliases, messages } = locale;
        if locales[..i].iter().any(|other| other.tag.eq_ignore_ascii_case(tag)) {
            return Err(format!("duplicate language tag {tag:?}"));
        }
        if let Some(key) = messages.keys().find(|key| !base.contains_key(*key)) {
            return Err(format!("{tag}: message key {key:?} has no English text"));
        }
        untranslated.extend(keys.iter().filter(|key| !messages.contains_key(**key)).map(|key| (tag, *key)));
        let texts: Vec<&String> = base.iter().map(|(key, text)| messages.get(key).unwrap_or(text)).collect();
        writeln!(
            catalogs,
            "Catalog {{ tag: {tag:?}, name: {name:?}, aliases: &{aliases:?}, messages: &{texts:#?} }},"
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(format!(
        "const ENGLISH: usize = {english};\n\
         const MESSAGES: usize = {};\n\
         static KEYS: [&str; MESSAGES] = {keys:#?};\n\
         static CATALOGS: [Catalog; {}] = [\n{catalogs}];\n\
         #[cfg(test)]\n\
         static UNTRANSLATED: &[(&str, &str)] = &{untranslated:?};\n",
        keys.len(),
        locales.len(),
    ))
}

fn main() {
    let dir = Path::new("../../locales");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.expect("a folder entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "json"))
        .collect();
    files.sort();
    let locales: Vec<Locale> = files
        .iter()
        .map(|path| read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .collect();
    let tables = tables(&locales).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let out = std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR");
    std::fs::write(Path::new(&out).join("locales.rs"), tables).expect("writing the tables");
}
