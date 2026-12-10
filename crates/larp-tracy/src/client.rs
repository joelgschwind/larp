//! The back end of a build that is a Tracy client (see the crate's notes).
//!
//! Tracy starts with the process, before `main`, so a [`Client`] is always
//! to be had. A profiler may come and go at any time: a zone begun in one
//! connection is not ended in another, which Tracy sees to itself.

use std::cell::Cell;
use std::fmt::{Arguments, Write};
use std::sync::atomic::{AtomicU16, Ordering};

use tracy_client::{Client, GpuContext, GpuContextType};

pub use tracy_client::{Span, SpanLocation as Location};

/// A `&'static Location` for a zone named `$name` (a string literal).
#[macro_export]
macro_rules! location {
    ($name:literal) => {
        $crate::__client::span_location!($name)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __frame_mark_named {
    ($name:literal) => {
        $crate::__client::secondary_frame_mark!($name)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __plot {
    ($name:literal, $value:expr) => {
        $crate::__client::plot!($name, $value)
    };
}

#[inline(always)]
pub fn connected() -> bool {
    Client::is_connected()
}

#[inline(always)]
pub fn span(location: &'static Location) -> Option<Span> {
    connected().then(|| Client::start().span(location, 0))
}

#[inline(always)]
pub fn span_named(name: &str) -> Option<Span> {
    connected().then(|| Client::start().span_alloc(Some(name), "", "", 0, 0))
}

pub fn text(span: &Span, text: Arguments<'_>) {
    let mut buffer = Text::default();
    // (an error is a text cut short)
    let _ = buffer.write_fmt(text);
    span.emit_text(buffer.as_str());
}

/// A zone's text, formatted on the stack; what does not fit is left out.
struct Text {
    bytes: [u8; 255],
    len: usize,
}

impl Default for Text {
    fn default() -> Self {
        Text { bytes: [0; 255], len: 0 }
    }
}

impl Text {
    fn as_str(&self) -> &str {
        // Only whole characters are put in (`write_str`).
        std::str::from_utf8(&self.bytes[..self.len]).unwrap_or_default()
    }
}

impl Write for Text {
    /// An error once something is left out, so that nothing is formatted
    /// after it, or put behind the gap.
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let mut take = s.len().min(self.bytes.len() - self.len);
        while !s.is_char_boundary(take) {
            take -= 1;
        }
        self.bytes[self.len..][..take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        if take == s.len() { Ok(()) } else { Err(std::fmt::Error) }
    }
}

#[inline(always)]
pub fn frame_mark() {
    // (counted without a profiler too: one that connects is told how many
    // frames there were)
    Client::start().frame_mark();
}

pub fn thread_name(name: &str) {
    Client::start().set_thread_name(name);
}

pub fn title_thread_name(name: &str) {
    thread_local! {
        static ASKED: Cell<bool> = const { Cell::new(false) };
    }
    if !ASKED.replace(true) && !described() {
        thread_name(name);
    }
}

/// Whether this thread has a description (a name) already.
#[cfg(windows)]
fn described() -> bool {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadDescription};
    let mut text = std::ptr::null_mut();
    // SAFETY: this thread; the system allocates the text, freed below.
    unsafe {
        if GetThreadDescription(GetCurrentThread(), &mut text) < 0 || text.is_null() {
            return false;
        }
        let named = *text != 0;
        LocalFree(text.cast());
        named
    }
}

/// Only Windows runs a title.
#[cfg(not(windows))]
fn described() -> bool {
    false
}

pub struct Row {
    context: GpuContext,
    next: AtomicU16,
}

impl Row {
    pub fn new(name: &str, now: i64, tick_ns: f32) -> Option<Row> {
        let context = Client::start().new_gpu_context(Some(name), GpuContextType::Direct3D12, now, tick_ns).ok()?;
        Some(Row { context, next: AtomicU16::new(0) })
    }

    pub fn sync(&self, now: i64) {
        self.context.sync_gpu_time(now);
    }

    pub fn begin(&self, name: &str, at: i64) {
        let id = self.id();
        self.context.begin_span_alloc(name, "", "", 0, id);
        self.context.upload_gpu_timestamp(id, at);
    }

    pub fn end(&self, at: i64) {
        let id = self.id();
        self.context.end_span(id);
        self.context.upload_gpu_timestamp(id, at);
    }

    /// The profiler's name for one end of a zone: taken up by the time
    /// given right after it, so none is ever open.
    fn id(&self) -> u16 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::Text;
    use std::fmt::Write;

    #[test]
    fn a_text_is_cut_at_a_character_and_nothing_follows_the_cut() {
        let mut text = Text::default();
        // 254 bytes, then a character of two, then one that would still fit.
        let (full, two) = ("a".repeat(254), 'é');
        assert!(write!(text, "{full}{two}b").is_err());
        assert_eq!(text.as_str(), full);
    }

    #[test]
    fn a_text_that_fits_is_whole() {
        let mut text = Text::default();
        assert!(write!(text, "é {}", "a".repeat(252)).is_ok());
        assert_eq!(text.as_str().len(), 255);
        assert!(text.write_str("").is_ok(), "nothing is left out of nothing");
    }
}
