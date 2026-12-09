//! Rule #1, enforced at runtime: game-derived data never lands in the repo.
//!
//! Everything larp produces from the user's files (converted assets,
//! prepared images, shader caches, crash dumps) is as much "from the game"
//! as the files themselves. Every tool that writes such output must call
//! [`ensure_outside_repo`] on the destination first.

use std::path::{Component, Path, PathBuf};

/// Marker file at the root of the source tree.
pub const ROOT_MARKER: &str = ".larp-root";

#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    #[error(
        "refusing to use {path} for game-derived data: it is inside the larp source tree \
         ({root}). Keep game files, caches and outputs outside the repository"
    )]
    InsideRepo { path: PathBuf, root: PathBuf },
    #[error("cannot resolve {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Returns `Ok` only if `path`, which need not exist yet, is outside every
/// larp source tree: no folder above it holds the [`ROOT_MARKER`] file. That
/// covers the tree this binary was built from and any other copy.
pub fn ensure_outside_repo(path: &Path) -> Result<(), PolicyError> {
    let resolved = resolve(path).map_err(|source| PolicyError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    match resolved.ancestors().find(|dir| dir.join(ROOT_MARKER).is_file()) {
        Some(root) => Err(PolicyError::InsideRepo {
            path: path.to_path_buf(),
            root: root.to_path_buf(),
        }),
        None => Ok(()),
    }
}

/// `path` with links resolved in the longest part of it that exists, so that
/// a link into a source tree is seen before anything is made behind it.
fn resolve(path: &Path) -> std::io::Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let mut existing = absolute.as_path();
    loop {
        match std::fs::canonicalize(existing) {
            Ok(real) => {
                let missing = absolute.strip_prefix(existing).unwrap_or(Path::new(""));
                return Ok(normalize(&real.join(missing)));
            }
            Err(e) => existing = existing.parent().ok_or(e)?,
        }
    }
}

/// Removes `.` and resolves `..` by name alone, which is right only for the
/// part that does not exist: it holds no links.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_parent_dir_in_nonexistent_outside_path() {
        let path = std::env::temp_dir()
            .join("larp-policy-nonexistent-a")
            .join("larp-policy-nonexistent-b")
            .join("..")
            .join("cache");
        assert!(
            ensure_outside_repo(&path).is_ok(),
            "expected non-existing outside path with `..` to be allowed: {path:?}"
        );
    }

    #[test]
    fn rejects_parent_dir_resolving_inside_repo() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("larp-policy-nonexistent-a")
            .join("larp-policy-nonexistent-b")
            .join("..")
            .join("inside");
        assert!(
            matches!(ensure_outside_repo(&path), Err(PolicyError::InsideRepo { .. })),
            "expected non-existing path resolving inside repo to return InsideRepo: {path:?}"
        );
    }

    /// A folder of this test's own with a copy's marker in `tree`.
    fn copy_of_the_tree(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-policy-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tree").join("sub")).expect("the scratch folder");
        std::fs::write(dir.join("tree").join(ROOT_MARKER), b"").expect("the marker");
        dir
    }

    #[test]
    fn another_copy_of_the_tree_is_refused_and_its_neighbours_are_not() {
        let dir = copy_of_the_tree("copy");
        for inside in ["tree", "tree/sub", "tree/new/cache", "beside/../tree/new"] {
            assert!(
                matches!(ensure_outside_repo(&dir.join(inside)), Err(PolicyError::InsideRepo { .. })),
                "{inside}"
            );
        }
        for outside in ["", "beside", "tree/../beside", "tree-2/cache"] {
            assert!(ensure_outside_repo(&dir.join(outside)).is_ok(), "{outside}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_into_the_tree_is_refused() {
        let dir = copy_of_the_tree("link");
        std::os::unix::fs::symlink(dir.join("tree").join("sub"), dir.join("link")).expect("a link");
        assert!(matches!(
            ensure_outside_repo(&dir.join("link").join("new").join("cache")),
            Err(PolicyError::InsideRepo { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
