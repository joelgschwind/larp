//! Where the user's files live: each from its environment variable, else
//! the default.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::policy::ensure_outside_repo;

/// The user's folders, as absolute paths: the title may change the process's
/// current folder.
#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title (`LARP_GAME_DIR`).
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data (`LARP_CACHE_DIR`). Always outside the
    /// repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep, persistent local storage
    /// (`LARP_DATA_DIR`). Never inside the cache, which may be deleted at
    /// any time.
    pub data_dir: PathBuf,
}

impl Config {
    /// Loads configuration from the environment.
    pub fn load() -> Result<Self> {
        Self::from_vars(|name| std::env::var_os(name))
    }

    fn from_vars(var: impl Fn(&str) -> Option<OsString>) -> Result<Self> {
        let asked = |name: &str| {
            let dir = var(name).as_deref().and_then(env_path_value);
            dir.map(|dir| std::path::absolute(&dir).with_context(|| format!("resolving {name}"))).transpose()
        };
        Ok(Config {
            game_dir: asked("LARP_GAME_DIR")?,
            cache_dir: asked("LARP_CACHE_DIR")?.map_or_else(|| default_cache_dir(&var), Ok)?,
            data_dir: asked("LARP_DATA_DIR")?.map_or_else(|| default_data_dir(&var), Ok)?,
        })
    }

    /// Returns `<cache>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        cache_dir_at(&self.cache_dir.join(sub))
    }

    /// Returns `<data>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        cache_dir_at(&self.data_dir.join(sub))
    }
}

/// What asked for a pipelines folder other than `<cache>/pipelines`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelinesFrom {
    /// `LARP_PIPELINE_CACHE_DIR`.
    Env,
    /// `pipeline_cache_dir` in the title's settings file.
    Settings,
}

/// The pipelines folder asked for and what asked: the environment's
/// (`LARP_PIPELINE_CACHE_DIR`) before the settings file's
/// (`pipeline_cache_dir`). An empty value, or `default` in the file, asks
/// for none: `<cache>/pipelines` is then the folder.
pub fn pipelines_override(env: Option<&OsStr>, setting: Option<&str>) -> Option<(PathBuf, PipelinesFrom)> {
    if let Some(dir) = env.and_then(env_path_value) {
        return Some((dir, PipelinesFrom::Env));
    }
    let dir = setting
        .map(unquoted)
        .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("default"))?;
    Some((PathBuf::from(dir), PipelinesFrom::Settings))
}

fn unquoted(value: &str) -> &str {
    value.trim().trim_matches('"').trim()
}

/// The path variable `name` as [`Config::load`] reads it:
/// `None` when unset, or empty once its spaces and quotes are gone.
pub fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).and_then(|v| env_path_value(&v))
}

/// An environment value as a path: surrounding spaces and quotes go, as cmd
/// keeps them (`set LARP_CACHE_DIR="D:\my cache"`); a value that is no
/// Unicode is taken as it is. Empty after that, as unset.
fn env_path_value(v: &OsStr) -> Option<PathBuf> {
    let v = v.to_str().map_or(v, |s| OsStr::new(unquoted(s)));
    if v.is_empty() { None } else { Some(PathBuf::from(v)) }
}

/// Returns `dir` as an absolute path, creating it, after checking that it is
/// outside the source tree: for a folder game-derived data goes into.
pub fn cache_dir_at(dir: &Path) -> Result<PathBuf> {
    let dir = std::path::absolute(dir).with_context(|| format!("resolving {}", dir.display()))?;
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

fn default_cache_dir(var: &impl Fn(&str) -> Option<OsString>) -> Result<PathBuf> {
    Ok(user_dir(var, "XDG_CACHE_HOME", ".cache")?.join("cache"))
}

/// Saves are no cache: off Windows they have a folder of their own. They used
/// to lie beside the cache there, and are still used where they are found so.
fn default_data_dir(var: &impl Fn(&str) -> Option<OsString>) -> Result<PathBuf> {
    let dir = user_dir(var, "XDG_DATA_HOME", ".local/share")?.join("data");
    if !dir.exists()
        && let Ok(earlier) = user_dir(var, "XDG_CACHE_HOME", ".cache").map(|d| d.join("data"))
        && earlier.is_dir()
    {
        return Ok(earlier);
    }
    Ok(dir)
}

/// The `larp` folder under `%LOCALAPPDATA%`, else under the XDG base folder
/// `xdg` names, else under its default `in_home`. An empty or relative value
/// is as unset, as XDG asks: it would name a folder in the current one.
fn user_dir(var: &impl Fn(&str) -> Option<OsString>, xdg: &str, in_home: &str) -> Result<PathBuf> {
    let base = |name: &str| var(name).map(PathBuf::from).filter(|dir| dir.is_absolute());
    let dir = base("LOCALAPPDATA")
        .or_else(|| base(xdg))
        .or_else(|| base("HOME").map(|home| home.join(in_home)))
        .context("cannot determine a user directory; set LARP_CACHE_DIR and LARP_DATA_DIR")?;
    Ok(dir.join("larp"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(v: &str) -> Option<&OsStr> {
        Some(OsStr::new(v))
    }

    #[test]
    fn neither_asks_for_no_pipelines_folder() {
        assert_eq!(pipelines_override(None, None), None);
    }

    #[test]
    fn the_environment_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), None),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(None, Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"E:\larp\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn the_environment_wins_over_the_settings_file() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn an_empty_environment_value_is_as_unset() {
        assert_eq!(pipelines_override(env(""), None), None);
        assert_eq!(
            pipelines_override(env(""), Some(r"E:\larp\pipelines")),
            Some((PathBuf::from(r"E:\larp\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn default_or_nothing_in_the_settings_file_is_as_unset() {
        for nothing in ["", "   ", "default", "Default", " default ", "\"\""] {
            assert_eq!(pipelines_override(None, Some(nothing)), None, "{nothing:?}");
        }
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some("default")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_value_is_trimmed_and_unquoted() {
        assert_eq!(
            pipelines_override(None, Some("  \"E:\\my cache\\pipelines\" ")),
            Some((PathBuf::from(r"E:\my cache\pipelines"), PipelinesFrom::Settings))
        );
    }

    /// cmd keeps the quotes of `set LARP_PIPELINE_CACHE_DIR="D:\my pso"` and
    /// the space before `&&`; the variable is read as the file's value is.
    #[test]
    fn the_environment_value_is_trimmed_and_unquoted() {
        for value in ["\"D:\\my pso\"", "D:\\my pso ", " \"D:\\my pso\" "] {
            assert_eq!(
                pipelines_override(env(value), None),
                Some((PathBuf::from(r"D:\my pso"), PipelinesFrom::Env)),
                "{value:?}"
            );
        }
        // Quotes alone are as unset.
        assert_eq!(pipelines_override(env("\"\""), None), None);
    }

    /// A plain, unquoted value passes through byte-identical.
    #[test]
    fn a_plain_environment_value_is_taken_as_it_is() {
        assert_eq!(env_path_value(OsStr::new(r"D:\pso")), Some(PathBuf::from(r"D:\pso")));
    }

    /// cmd keeps the quotes of `set LARP_CACHE_DIR="D:\my pso"`; the value is
    /// read as `pipelines_override` reads it, and quotes alone are as unset.
    #[test]
    fn an_environment_path_value_is_trimmed_and_unquoted() {
        assert_eq!(
            env_path_value(OsStr::new("\"D:\\my pso\"")),
            Some(PathBuf::from(r"D:\my pso"))
        );
        assert_eq!(env_path_value(OsStr::new("\"\"")), None);
    }

    /// A folder of this test's own under the system's temporary folder.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-core-config-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_cache_folder_elsewhere_is_created_and_absolute() {
        let root = scratch("made");
        let made = cache_dir_at(&root.join("a").join("pipelines")).expect("a folder under the temporary folder");
        assert!(made.is_absolute());
        assert!(made.is_dir());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cache_folder_that_cannot_be_made_is_refused() {
        let root = scratch("refused");
        std::fs::create_dir_all(&root).expect("the scratch folder");
        let file = root.join("a-file");
        std::fs::write(&file, b"").expect("the scratch file");
        assert!(cache_dir_at(&file.join("pipelines")).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cache_folder_inside_the_source_tree_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("pipelines-never-made");
        assert!(cache_dir_at(&inside).is_err());
        assert!(!inside.exists());
    }

    /// A configuration from these variables alone.
    fn load(vars: &[(&str, &Path)]) -> Result<Config> {
        Config::from_vars(|name| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| v.into()))
    }

    #[test]
    fn local_app_data_holds_both_folders() {
        let root = scratch("local");
        let config = load(&[("LOCALAPPDATA", &root), ("XDG_DATA_HOME", &root.join("x")), ("HOME", &root.join("h"))])
            .expect("a user folder");
        assert_eq!(config.game_dir, None);
        assert_eq!(config.cache_dir, root.join("larp").join("cache"));
        assert_eq!(config.data_dir, root.join("larp").join("data"));
    }

    #[test]
    fn without_it_saves_are_not_under_the_cache_folder() {
        let root = scratch("xdg");
        let home = load(&[("HOME", &root)]).expect("a user folder");
        assert_eq!(home.cache_dir, root.join(".cache").join("larp").join("cache"));
        assert_eq!(home.data_dir, root.join(".local/share").join("larp").join("data"));
        let (cache, data) = (root.join("c"), root.join("d"));
        let xdg = load(&[("HOME", &root), ("XDG_CACHE_HOME", &cache), ("XDG_DATA_HOME", &data)]).expect("a user folder");
        assert_eq!(xdg.cache_dir, cache.join("larp").join("cache"));
        assert_eq!(xdg.data_dir, data.join("larp").join("data"));
    }

    #[test]
    fn saves_made_beside_the_cache_are_still_found_until_the_new_folder_exists() {
        let root = scratch("earlier");
        let earlier = root.join(".cache").join("larp").join("data");
        std::fs::create_dir_all(&earlier).expect("the earlier folder");
        assert_eq!(load(&[("HOME", &root)]).expect("a user folder").data_dir, earlier);
        let now = root.join(".local/share").join("larp").join("data");
        std::fs::create_dir_all(&now).expect("the new folder");
        assert_eq!(load(&[("HOME", &root)]).expect("a user folder").data_dir, now);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_empty_or_relative_user_folder_is_as_unset() {
        let root = scratch("relative");
        for bad in ["", "relative"] {
            let bad = Path::new(bad);
            let config = load(&[("LOCALAPPDATA", bad), ("XDG_CACHE_HOME", bad), ("HOME", &root)]).expect("HOME is left");
            assert_eq!(config.cache_dir, root.join(".cache").join("larp").join("cache"));
            assert!(load(&[("LOCALAPPDATA", bad), ("HOME", bad)]).is_err());
        }
    }

    #[test]
    fn folders_asked_for_are_absolute_and_need_no_user_folder() {
        let config = load(&[
            ("LARP_GAME_DIR", Path::new("game")),
            ("LARP_CACHE_DIR", Path::new("\"my cache\" ")),
            ("LARP_DATA_DIR", Path::new("data")),
        ])
        .expect("no default is needed");
        let here = std::env::current_dir().expect("a current folder");
        assert_eq!(config.game_dir, Some(here.join("game")));
        assert_eq!(config.cache_dir, here.join("my cache"));
        assert_eq!(config.data_dir, here.join("data"));
    }
}
