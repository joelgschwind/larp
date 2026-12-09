//! COFF import libraries (`.lib`): which DLL provides each function a title
//! linked with the library may import (`larp lib-exports`).

use object::read::archive::ArchiveFile;
use object::read::coff::{ImportFile, ImportName};

use crate::image::utf8;
use crate::{ImportSymbol, PeError};

/// One `dll!export` pair described by an import library.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LibImport {
    pub dll: String,
    pub export: ImportSymbol,
}

impl From<ImportFile<'_>> for LibImport {
    fn from(import: ImportFile<'_>) -> Self {
        LibImport {
            dll: utf8(import.dll()),
            export: match import.import() {
                ImportName::Name(name) => ImportSymbol::Name { name: utf8(name) },
                ImportName::Ordinal(ordinal) => ImportSymbol::Ordinal(ordinal),
            },
        }
    }
}

/// Result of reading an import library.
#[derive(Debug, Default)]
pub struct ImportLibrary {
    /// Sorted, each pair once.
    pub imports: Vec<LibImport>,
    /// Members that are not short-format import objects (regular objects,
    /// long-format import descriptors, members cut short). Counted so nothing
    /// is silently lost.
    pub other_members: usize,
}

impl ImportLibrary {
    pub fn parse(data: &[u8]) -> Result<Self, PeError> {
        let mut lib = ImportLibrary::default();
        for member in ArchiveFile::parse(data)?.members() {
            match member?.data(data).and_then(ImportFile::parse) {
                Ok(import) => lib.imports.push(import.into()),
                Err(_) => lib.other_members += 1,
            }
        }
        lib.imports.sort_unstable();
        lib.imports.dedup();
        Ok(lib)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Standard Unix archive member header: 60 bytes, decimal size at 48..58,
    /// fmag "`\n" at 58..60.
    fn member_header(size: usize) -> [u8; 60] {
        let mut header = [0u8; 60];
        let size_field = format!("{:<10}", size);
        header[48..58].copy_from_slice(size_field.as_bytes());
        header[58] = b'`';
        header[59] = b'\n';
        header
    }

    /// `!<arch>\n` plus one 4-byte junk member that fails `ImportFile::parse`.
    fn junk_archive() -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(b"!<arch>\n");
        data.extend_from_slice(&member_header(4));
        data.extend_from_slice(b"junk");
        data
    }

    /// A short-format import object of `dll!name`.
    fn import_object(name: &str, dll: &str) -> Vec<u8> {
        let strings = format!("{name}\0{dll}\0");
        let mut data = Vec::new();
        // Signature (0, 0xFFFF), version, machine.
        for field in [0, 0xFFFF, 0, crate::MACHINE_AMD64] {
            data.extend(field.to_le_bytes());
        }
        data.extend(0u32.to_le_bytes()); // time stamp
        data.extend((strings.len() as u32).to_le_bytes());
        data.extend(0u16.to_le_bytes()); // ordinal or hint
        data.extend((1u16 << 2).to_le_bytes()); // code, imported by its name
        data.extend(strings.as_bytes());
        data
    }

    #[test]
    fn imports_are_sorted_and_listed_once() {
        let mut data = b"!<arch>\n".to_vec();
        for name in ["g", "f", "g"] {
            let object = import_object(name, "a.dll");
            data.extend(member_header(object.len()));
            data.extend(&object);
            data.resize(data.len().next_multiple_of(2), b'\n');
        }
        let lib = ImportLibrary::parse(&data).expect("a valid library");
        let named: Vec<_> = lib.imports.iter().map(|i| format!("{}!{}", i.dll, i.export)).collect();
        assert_eq!((named, lib.other_members), (vec!["a.dll!f".to_owned(), "a.dll!g".to_owned()], 0));
    }

    #[test]
    fn oversized_member_is_counted_not_fatal() {
        let mut data = junk_archive();
        data.extend_from_slice(&member_header(0x100));
        // Header declares 256 bytes but only 8 remain in the file.
        data.extend_from_slice(b"12345678");
        let lib =
            ImportLibrary::parse(&data).expect("oversized member must not fail the whole parse");
        assert!(lib.imports.is_empty());
        assert_eq!(lib.other_members, 2);
    }

    #[test]
    fn single_junk_member_unchanged() {
        let lib = ImportLibrary::parse(&junk_archive()).expect("junk member is parseable");
        assert!(lib.imports.is_empty());
        assert_eq!(lib.other_members, 1);
    }
}
