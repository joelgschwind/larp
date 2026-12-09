//! Instrumentation for the Tracy profiler, in one place.
//!
//! With the `tracy` feature (`larp`'s `tracy`, which turns this crate's
//! on) the process is a Tracy client: it listens on 127.0.0.1 (port 8086,
//! or the next free one; `TRACY_PORT` to name it) and gathers nothing until
//! a profiler (`tracy-profiler`, `tracy-capture -a 127.0.0.1`) connects.
//! Without the feature every macro and function here compiles to nothing.
//! In both, the arguments of a macro are type-checked, and evaluated only
//! for something that is recorded.
//!
//! - [`zone!`]: a timed zone until the value is dropped, with a static name
//!   and optionally a text (`zone!("translate", "{stage} {hash}")`).
//! - [`zone_fine!`]: the same in paths that run thousands of times a frame
//!   (a list call, a draw's tables): recorded only with
//!   `LARP_TRACY_FINE=1`.
//! - [`location!`] and [`Zone::at`]: a zone whose name is picked at run time
//!   from a fixed set (one `location!` per name, in a `match`);
//!   [`Zone::named`]: one whose name is made at run time.
//! - [`frame_mark`], [`frame_mark_named!`]: the end of a frame (the
//!   present) and of other periodic work.
//! - [`plot!`]: a value over time.
//! - [`CardRow`]: zones timed by the graphics card's clock, a row per queue.
//! - [`thread_name`]: names this thread in the profiler;
//!   [`title_thread_name`] only if it has no name yet.
//!
//! What is here is the same in both builds. What differs is the back end
//! under it, `client.rs` with the feature and `off.rs` without: the same
//! items, the latter's types without a value, so that the compiler drops
//! whatever would need one.

use std::marker::PhantomData;

#[cfg(feature = "tracy")]
mod client;
#[cfg(not(feature = "tracy"))]
#[path = "off.rs"]
mod client;

#[cfg(feature = "tracy")]
#[doc(hidden)]
pub use tracy_client as __client;

/// A zone's name, file and line ([`location!`]).
pub use client::Location;

/// Whether this build is a Tracy client: code that gathers figures only for
/// a plot is put under `if larp_tracy::ON`.
pub const ON: bool = cfg!(feature = "tracy");

/// Whether a profiler is connected now (always false without the feature).
#[inline(always)]
pub fn connected() -> bool {
    client::connected()
}

/// With `LARP_TRACY_WAIT=<seconds>`, waits until a profiler connects or
/// that long has passed: nothing is gathered before a connection, so a
/// short program (the offline translator) or the start of a run is
/// recorded only if the profiler is there first. Says so on stderr.
pub fn wait_for_profiler() {
    use std::time::{Duration, Instant};

    if !ON {
        return;
    }
    let Some(asked) = std::env::var_os("LARP_TRACY_WAIT") else {
        return;
    };
    let Some(longest) = seconds(&asked.to_string_lossy()) else {
        eprintln!("tracy: LARP_TRACY_WAIT={asked:?} is not a number of seconds; not waiting");
        return;
    };
    let started = Instant::now();
    eprintln!("tracy: waiting up to {} s for a profiler on 127.0.0.1 (LARP_TRACY_WAIT)", longest.as_secs_f64());
    while !connected() && started.elapsed() < longest {
        std::thread::sleep(Duration::from_millis(10));
    }
    eprintln!(
        "tracy: {} after {:.1} s",
        if connected() { "profiler connected" } else { "no profiler" },
        started.elapsed().as_secs_f64()
    );
}

/// `value` as a time in seconds. Spaces around it go: cmd keeps the one in
/// `set LARP_TRACY_WAIT=10 && larp ...`.
fn seconds(value: &str) -> Option<std::time::Duration> {
    std::time::Duration::try_from_secs_f64(value.trim().parse().ok()?).ok()
}

/// Whether the zones in the hottest paths are recorded
/// (`LARP_TRACY_FINE=1`, read once).
#[inline(always)]
pub fn fine() -> bool {
    use std::sync::LazyLock;
    static FINE: LazyLock<bool> =
        LazyLock::new(|| std::env::var("LARP_TRACY_FINE").is_ok_and(|v| v.trim() == "1"));
    ON && *FINE
}

/// A timed zone: from its making to its drop, on the thread that made it.
#[must_use = "a zone ends when it is dropped"]
pub struct Zone {
    span: Option<client::Span>,
    /// Not `Send` in either build: code that moves a zone to another thread
    /// would otherwise compile until the feature is turned on.
    _thread: PhantomData<*mut ()>,
}

impl Zone {
    #[inline(always)]
    fn of(span: Option<client::Span>) -> Zone {
        Zone { span, _thread: PhantomData }
    }

    /// A zone that records nothing.
    #[inline(always)]
    pub fn off() -> Zone {
        Zone::of(None)
    }

    /// A zone at `location` if a profiler is connected.
    #[inline(always)]
    pub fn at(location: &'static Location) -> Zone {
        Zone::of(client::span(location))
    }

    /// A zone whose name is made at run time, if a profiler is connected:
    /// for a set of names not known when this is compiled. The profiler
    /// keeps a copy of the name with every such zone.
    #[inline(always)]
    pub fn named(name: &str) -> Zone {
        Zone::of(client::span_named(name))
    }

    /// Whether the zone is being recorded (a text for it is worth making).
    #[inline(always)]
    pub fn on(&self) -> bool {
        self.span.is_some()
    }

    /// Adds `text` to the zone (formatted only if it is recorded; at most
    /// 255 bytes are kept).
    #[inline(always)]
    pub fn text(&self, text: std::fmt::Arguments<'_>) {
        if let Some(span) = &self.span {
            client::text(span, text);
        }
    }
}

/// A [`Zone`] named `$name` (a string literal), with an optional text in
/// `format!` form, recorded while a profiler is connected.
#[macro_export]
macro_rules! zone {
    ($name:literal) => {
        // (asked first: a location is made at its first use)
        if $crate::connected() { $crate::Zone::at($crate::location!($name)) } else { $crate::Zone::off() }
    };
    ($name:literal, $($text:tt)+) => {{
        let zone = $crate::zone!($name);
        if zone.on() {
            zone.text(format_args!($($text)+));
        }
        zone
    }};
}

/// [`zone!`] in a path that runs thousands of times a frame: recorded only
/// with `LARP_TRACY_FINE=1`.
#[macro_export]
macro_rules! zone_fine {
    ($($zone:tt)+) => {
        if $crate::fine() { $crate::zone!($($zone)+) } else { $crate::Zone::off() }
    };
}

/// The end of a frame: the main frame mark (the present).
#[inline(always)]
pub fn frame_mark() {
    client::frame_mark();
}

/// The end of one round of other periodic work, a frame set of its own
/// named `$name` (a string literal).
#[macro_export]
macro_rules! frame_mark_named {
    ($name:literal) => {
        if $crate::connected() {
            $crate::__frame_mark_named!($name);
        }
    };
}

/// Adds `$value` (any number, taken `as f64`) to the plot named `$name` (a
/// string literal).
#[macro_export]
macro_rules! plot {
    ($name:literal, $value:expr) => {
        if $crate::connected() {
            $crate::__plot!($name, ($value) as f64);
        }
    };
}

/// Names this thread in the profiler (and, as Tracy does on Windows, in its
/// description). For threads the layer starts. `name` holds no NUL.
#[inline(always)]
pub fn thread_name(name: &str) {
    client::thread_name(name);
}

/// Names this thread in the profiler as [`thread_name`] does, but only the
/// first time it is asked on the thread and only if the thread has no
/// description yet: for the title's threads, which the layer's calls run
/// on, so a name the title gave its thread stays.
#[inline(always)]
pub fn title_thread_name(name: &str) {
    client::title_thread_name(name);
}

/// A row of zones timed by a clock that is not this process's: a queue of
/// the graphics card. Zones are given whole, with their start and end by
/// that clock, once both are known; a zone begun inside another's begin
/// and end is drawn inside it.
///
/// The profiler keeps the open zones of the thread that gives them, so
/// one flight's zones are given by one thread without a break, in the
/// order the card ran them: it takes a time more than two seconds before
/// the last one given for a clock that wrapped.
pub struct CardRow(client::Row);

impl CardRow {
    /// A row named `name` for a clock that reads `now` at this call and
    /// ticks every `tick_ns` nanoseconds. Made once for the run: a profiler
    /// that connects later is told of it. None without the feature, or when
    /// the process has made 255 rows.
    pub fn new(name: &str, now: i64, tick_ns: f32) -> Option<CardRow> {
        client::Row::new(name, now, tick_ns).map(CardRow)
    }

    /// Tells the profiler the clock reads `now` at this call: the two
    /// clocks drift apart otherwise.
    #[inline(always)]
    pub fn sync(&self, now: i64) {
        self.0.sync(now);
    }

    /// A zone named `name` that the card began at `at` by its clock.
    #[inline(always)]
    pub fn begin(&self, name: &str, at: i64) {
        self.0.begin(name, at);
    }

    /// The zone begun last and not ended ended at `at`.
    #[inline(always)]
    pub fn end(&self, at: i64) {
        self.0.end(at);
    }
}

#[cfg(test)]
mod tests {
    use super::{ON, Zone, seconds};
    use std::time::Duration;

    #[test]
    fn a_wait_is_a_number_of_seconds() {
        assert_eq!(seconds("10"), Some(Duration::from_secs(10)));
        assert_eq!(seconds(" 0.5 "), Some(Duration::from_millis(500)));
        for no_time in ["", "ten", "-1", "nan", "inf", "1e30"] {
            assert_eq!(seconds(no_time), None, "{no_time:?}");
        }
    }

    #[test]
    fn without_the_feature_a_zone_is_nothing() {
        if !ON {
            assert_eq!(size_of::<Zone>(), 0);
            assert!(!std::mem::needs_drop::<Zone>());
        }
    }
}
