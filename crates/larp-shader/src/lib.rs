//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.
//!
//! # From container to host shader
//!
//! [`emit::translate`] takes these steps:
//!
//! 1. [`native`] unpacks the GFX10 program and what the console compiler noted about its inputs,
//!    root signature and resources; [`gfx10`] decodes the instructions.
//! 2. [`ir`] gives every register write a value of its own (SSA), one instruction for one
//!    ([`spill`] first puts back user data a compute program reads from a table).
//! 3. [`structure`] turns the lane masks into a condition per lane: the program as one lane runs
//!    it, which is how DXIL is written.
//! 4. [`resource`] finds where each descriptor comes from, [`io`] what inputs and exports mean.
//! 5. [`emit`] writes the DXIL: `lower.rs` one instruction after another, `bitcode.rs` and its
//!    clean-up `bitcode/opt.rs` the module, `container.rs` what is around it.
//!
//! A program can need several attempts. `lower.rs` starts over when a value that has no host
//! form turns out to be read. A console wave of 64 lanes on a host with waves of 32 (NVIDIA) is
//! tried in several forms, exact ones first, until one fits (`emit_forms` in `emit/mod.rs`).
//! What applies to single programs of the title is in `emit/by_hash`.
//!
//! # What has to hold
//!
//! - The same container gives the same bytes on the same kind of host. Drivers keep pipelines by
//!   them, and `larp translate --digests` and `--against` compare two builds by them. So nothing
//!   may follow the order of a hash table, or what was translated before.
//! - A shader that cannot be translated is an error, never a guess. Known exceptions are marked
//!   `shortcut:` where they are made.
//! - Every file here is in one of the lists below, which the shader cache keys on.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod hash;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;
pub mod times;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
    /// The translator broke one of its own rules (a panic, [`caught`]).
    #[error("the translator failed: {0}")]
    Failed(String),
}

/// Runs a translation; a panic in it is an error of that one shader. The panic hook has
/// reported it by then, with its place. `f` may be given up half-way: what it changes is its
/// own, but for this thread's settings, which [`scoped`] puts back.
pub(crate) fn caught<R>(f: impl FnOnce() -> Result<R, ShaderError>) -> Result<R, ShaderError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|panic| {
        let what = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied());
        Err(ShaderError::Failed(what.unwrap_or("a panic").to_owned()))
    })
}

/// Runs `f` with this thread's `setting` at `value`. The one before is back when `f` returns or
/// unwinds, so a program that fails does not change the translation of the next.
pub(crate) fn scoped<T: Copy + 'static, R>(
    setting: &'static std::thread::LocalKey<std::cell::Cell<T>>,
    value: T,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore<T: Copy + 'static>(&'static std::thread::LocalKey<std::cell::Cell<T>>, T);
    impl<T: Copy> Drop for Restore<T> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _restore = Restore(setting, setting.replace(value));
    f()
}

/// Subsystem sources included per-program via [`emit::rules_for`] rather than
/// hashing them into every shader's global key (`emit/rayquery.rs` and
/// `emit/sites/plan.rs` for inline ray-query sites, `emit/alike.rs` for
/// `by_hash::ALIKE`, `emit/own_bits.rs` for wave64 CS > 32 threads on wave32
/// hosts, `emit/bitcode/pairs.rs` for `Rule::LanePairs`, `emit/intersect.rs`
/// for BVH ray-intersection opcodes, `emit/lower/perm.rs` for `v_perm_b32` /
/// `v_movrel*`, and `emit/counted.rs` for shaders with backward branches).
pub(crate) const SCOPED_ALIKE: &str = include_str!("emit/alike.rs");
pub(crate) const SCOPED_OWN_BITS: &str = include_str!("emit/own_bits.rs");
pub(crate) const SCOPED_RAYQUERY: &str = include_str!("emit/rayquery.rs");
pub(crate) const SCOPED_SITES_PLAN: &str = include_str!("emit/sites/plan.rs");
pub(crate) const SCOPED_PAIRS: &str = include_str!("emit/bitcode/pairs.rs");
pub(crate) const SCOPED_INTERSECT: &str = include_str!("emit/intersect.rs");
pub(crate) const SCOPED_PERM: &str = include_str!("emit/lower/perm.rs");
pub(crate) const SCOPED_COUNTED: &str = include_str!("emit/counted.rs");

/// The translator's core sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): a
/// rebuild that changed no file here keeps them (the fork larp-amd,
/// 4436f8f1).
///
/// Excluded here (all verified in `tests/sources.rs`):
/// - Data files of rules by hash (`emit/by_hash/*.rs`, `emit/sites/table.rs`):
///   keyed per program via [`emit::rules_for`].
/// - Scoped subsystem implementations ([`scoped_sources`]): keyed per matching
///   program inside [`emit::rules_for`].
/// - Auxiliary/test/non-translator sources ([`aux_sources`]): never executed
///   by [`emit::translate`] or [`emit::translate_quad_masked`].
pub fn sources() -> &'static [&'static str] {
    &[
        include_str!("bvh.rs"),
        include_str!("dxbc.rs"),
        include_str!("dxil.rs"),
        include_str!("emit/bitcode.rs"),
        include_str!("emit/bitcode/opt.rs"),
        include_str!("emit/by_hash.rs"),
        include_str!("emit/container.rs"),
        include_str!("emit/halves.rs"),
        include_str!("emit/lower.rs"),
        include_str!("emit/made.rs"),
        include_str!("emit/mod.rs"),
        include_str!("emit/sampler.rs"),
        include_str!("emit/shader.rs"),
        include_str!("emit/sites.rs"),
        include_str!("emit/threading.rs"),
        include_str!("emit/wave.rs"),
        include_str!("gfx10/fields.rs"),
        include_str!("gfx10/mod.rs"),
        include_str!("gfx10/opcodes.rs"),
        include_str!("gfx10/sp3.rs"),
        include_str!("hash.rs"),
        include_str!("io.rs"),
        include_str!("ir.rs"),
        include_str!("lib.rs"),
        include_str!("native.rs"),
        include_str!("resource.rs"),
        include_str!("spill.rs"),
        include_str!("structure.rs"),
        include_str!("times.rs"),
    ]
}

/// Optional translation subsystems hashed per-program in [`emit::rules_for`]
/// rather than globally in [`sources`].
pub fn scoped_sources() -> &'static [&'static str] {
    &[
        SCOPED_ALIKE,
        SCOPED_OWN_BITS,
        SCOPED_RAYQUERY,
        SCOPED_SITES_PLAN,
        SCOPED_PAIRS,
        SCOPED_INTERSECT,
        SCOPED_PERM,
        SCOPED_COUNTED,
    ]
}

/// Crate source files outside shader translation (`emit::translate` /
/// `emit::translate_quad_masked`): offline tests, host D3D12 test runner,
/// DXIL validator wrapper, the synthetic geometry shader `rect_list_gs`, and
/// `ir.rs`'s tests (`ir/tests.rs`, compiled by tests only).
pub fn aux_sources() -> &'static [&'static str] {
    &[
        include_str!("emit/buffer_tests.rs"),
        include_str!("emit/host.rs"),
        include_str!("emit/rect.rs"),
        include_str!("emit/validator.rs"),
        include_str!("ir/tests.rs"),
    ]
}

/// The switches the translation of a shader reads (`LARP_...`): part of
/// what a kept translation was made with.
pub const SWITCHES: &[&str] = &[
    "LARP_LOOP_REPORT",
    "LARP_MESH_EDGE_FLAGS",
    "LARP_SHADER_LOOP_LIMIT",
    "LARP_SHADER_OPT",
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A panic is an error of the shader it happened to, and the settings it was translated
    /// with do not stay for the next one.
    #[test]
    fn a_panic_is_an_error_and_leaves_no_setting_behind() {
        thread_local!(static SETTING: Cell<u32> = const { Cell::new(1) });
        let failed = caught::<()>(|| {
            scoped(&SETTING, 2, || {
                scoped(&SETTING, 3, || panic!("rule {} broken", SETTING.get()))
            })
        });
        assert_eq!(failed, Err(ShaderError::Failed("rule 3 broken".to_owned())));
        assert_eq!(SETTING.get(), 1);
        assert_eq!(caught(|| Ok(scoped(&SETTING, 4, || SETTING.get()))), Ok(4));
        assert_eq!(SETTING.get(), 1);
    }
}
