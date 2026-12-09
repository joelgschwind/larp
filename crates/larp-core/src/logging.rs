//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too. A filter that does not parse is said and not used.
//!
//! Lines are written by the thread that logs them, with no buffer and no
//! writer thread: a run often ends by a crash or `TerminateProcess`, and the
//! last lines are the ones a report needs. They are coloured only on a
//! terminal (and not with `NO_COLOR` set), so a saved log is plain text.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use std::io::IsTerminal;

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

/// The filter the first of `asked` (variable, value) that is not empty gives,
/// else [`DEFAULT`]; and what to say if that value is no filter.
fn filter<const N: usize>(asked: [(&str, Option<String>); N]) -> (EnvFilter, Option<String>) {
    // (an empty filter would parse, and hide everything below an error)
    let asked = asked.into_iter().find_map(|(name, value)| {
        let value = value?.trim().to_owned();
        (!value.is_empty()).then_some((name, value))
    });
    let default = || EnvFilter::new(DEFAULT);
    match asked {
        None => (default(), None),
        Some((name, value)) => match EnvFilter::try_new(&value) {
            Ok(filter) => (filter, None),
            Err(e) => (default(), Some(format!("log filter: {name}={value:?} is not used ({e}); {DEFAULT:?} is"))),
        },
    }
}

/// Starts logging to the standard error. A second call changes nothing.
pub fn init() {
    let (filter, refused) = filter(["LARP_LOG", "RUST_LOG"].map(|name| (name, std::env::var(name).ok())));
    let colour = std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty());
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(colour)
                .with_writer(std::io::stderr),
        )
        .try_init();
    if let Some(refused) = refused {
        tracing::warn!("{refused}");
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT, filter};
    use tracing_subscriber::EnvFilter;

    fn picked(larp: Option<&str>, rust: Option<&str>) -> (String, bool) {
        let (filter, refused) = filter([("LARP_LOG", larp.map(str::to_owned)), ("RUST_LOG", rust.map(str::to_owned))]);
        (filter.to_string(), refused.is_some())
    }

    #[test]
    fn the_first_filter_set_is_used() {
        assert_eq!(picked(Some(" warn "), Some("trace")), ("warn".to_owned(), false));
        assert_eq!(picked(None, Some("trace")), ("trace".to_owned(), false));
    }

    #[test]
    fn nothing_or_an_empty_value_is_the_default() {
        let default = EnvFilter::new(DEFAULT).to_string();
        for (larp, rust) in [(None, None), (Some(""), None), (Some("  "), Some(""))] {
            assert_eq!(picked(larp, rust), (default.clone(), false));
        }
        assert_eq!(picked(Some(""), Some("error")), ("error".to_owned(), false));
    }

    #[test]
    fn a_value_that_is_no_filter_is_said_and_the_default_used() {
        assert_eq!(picked(Some("larp=loud"), Some("trace")), (EnvFilter::new(DEFAULT).to_string(), true));
    }
}
