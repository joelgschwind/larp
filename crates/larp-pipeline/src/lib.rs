//! Converted game data, kept on disk so that it is converted once.
//!
//! The unit of work is a [`Converter`]: bytes in, bytes out, deterministic.
//! The [`Cache`] keeps each result in a file named by the converter's id, its
//! version and the input bytes, so a game update or a changed converter only
//! redoes what it changes. It is used while the title runs: `larp-gpu` keeps
//! the translated shaders in one (`shader_cache.rs`), looked up by the threads
//! that make pipelines.
//!
//! Everything here reads the user's files and writes into the user's cache.
//! Nothing produced here is ever committed: derived data is still game data.

mod cache;

pub use cache::Cache;

/// A deterministic transformation of one input into one output.
pub trait Converter: Send + Sync {
    /// Stable identifier, e.g. `"shader.dxil"`. Part of the cache key.
    fn id(&self) -> &'static str;
    /// Bump whenever the output for a given input changes.
    fn version(&self) -> u32;
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>>;
}
