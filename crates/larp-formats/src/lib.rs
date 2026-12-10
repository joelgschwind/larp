//! Platform-level data formats, shared by every Xbox Series title.
//!
//! Each module is pure (bytes in, bytes out, no I/O) and free of `unsafe`:
//!
//! - [`texture`]: the GPU's tiled texture layouts, and copies to and from
//!   linear rows.
//! - [`bcpack`]: BCPack, the packing of BC1-BC7 textures that the console's
//!   DirectStorage hardware undoes.
//! - [`xma`]: XMA2, the console's hardware audio codec.
//! - [`gfx`]: Scaleform GFx movies, the title's menus and prompts: read, and
//!   copied with other shapes and sprites.
//! - [`abc`]: a writer of the ActionScript bytecode such a copy needs.
//!
//! The decoders run while the title streams and plays. Each has a benchmark
//! among its tests (`--ignored`), to time a change against.

#![forbid(unsafe_code)]

pub mod abc;
pub mod bcpack;
pub mod gfx;
pub mod texture;
pub mod xma;
