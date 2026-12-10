//! The back end of a build that is no Tracy client: what `client.rs` has,
//! doing nothing. There is no [`Span`] and no [`Row`], so a zone is always
//! off and takes no room.

use std::fmt::Arguments;

pub struct Location;

pub enum Span {}

pub enum Row {}

/// A `&'static Location` for a zone named `$name` (a string literal).
#[macro_export]
macro_rules! location {
    ($name:literal) => {
        &$crate::Location
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __frame_mark_named {
    ($name:literal) => {};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __plot {
    ($name:literal, $value:expr) => {{
        let _: f64 = $value;
    }};
}

#[inline(always)]
pub fn connected() -> bool {
    false
}

#[inline(always)]
pub fn span(_: &'static Location) -> Option<Span> {
    None
}

#[inline(always)]
pub fn span_named(_: &str) -> Option<Span> {
    None
}

#[inline(always)]
pub fn text(span: &Span, _: Arguments<'_>) {
    match *span {}
}

#[inline(always)]
pub fn frame_mark() {}

#[inline(always)]
pub fn thread_name(_: &str) {}

#[inline(always)]
pub fn title_thread_name(_: &str) {}

impl Row {
    #[inline(always)]
    pub fn new(_: &str, _: i64, _: f32) -> Option<Row> {
        None
    }

    #[inline(always)]
    pub fn sync(&self, _: i64) {
        match *self {}
    }

    #[inline(always)]
    pub fn begin(&self, _: &str, _: i64) {
        match *self {}
    }

    #[inline(always)]
    pub fn end(&self, _: i64) {
        match *self {}
    }
}
