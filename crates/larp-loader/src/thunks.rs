//! Stubs for imports nobody implements yet.
//!
//! Each unresolved import gets a stub that loads its [`ImportSite`] into
//! rcx and jumps to [`unimplemented_import`].
//!
//! The jump keeps the title's return address on the stack, so the handler
//! returns straight to the caller. Bring-up then shows exactly which API to
//! implement next, rather than failing at load time.

use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::{DebugBreak, IsDebuggerPresent};

use crate::code::{self, Load, POOL};
use crate::detour::DetourError;

/// What an unimplemented import does when called.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnimplementedPolicy {
    /// Log, break into an attached debugger, then abort. The default:
    /// silently continuing usually crashes later and further from the cause.
    #[default]
    Trap,
    /// Log once per import and return 0. Useful to push through bring-up.
    ReturnZero,
}

/// Identifies one unresolved import. Leaked: title code may hold its stub's
/// address for the life of the process.
#[derive(Debug)]
struct ImportSite {
    dll: String,
    symbol: String,
    policy: UnimplementedPolicy,
    calls: AtomicU64,
}

/// The address of a stub for `dll!symbol`, imported by the image at `image`.
pub(crate) fn stub(
    image: usize,
    dll: &str,
    symbol: &str,
    policy: UnimplementedPolicy,
) -> Result<usize, DetourError> {
    let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
        dll: dll.to_owned(),
        symbol: symbol.to_owned(),
        policy,
        calls: AtomicU64::new(0),
    }));
    let handler = unimplemented_import as extern "system" fn(&'static ImportSite) -> u64;
    let code = code::jump_with(
        Load::Rcx,
        std::ptr::from_ref(site) as usize,
        handler as *const () as usize,
    );
    POOL.place(image, &code)
}

extern "system" fn unimplemented_import(site: &'static ImportSite) -> u64 {
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    match site.policy {
        UnimplementedPolicy::ReturnZero => {
            if previous == 0 {
                tracing::warn!(dll = %site.dll, symbol = %site.symbol, "unimplemented import: called, returning 0");
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(dll = %site.dll, symbol = %site.symbol, "unimplemented import: called");
            // Into the crash log too: `abort` ends the process without
            // running the handlers that write it.
            let (dll, symbol) = (&site.dll, &site.symbol);
            let text = format!("larp: unimplemented import {dll}!{symbol} called");
            crate::log_crash(&text);
            // SAFETY: plain Win32 calls without preconditions.
            unsafe {
                if IsDebuggerPresent() != 0 {
                    DebugBreak();
                }
            }
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stub_returns_zero_every_time() {
        let at = stub(
            stub as *const () as usize,
            "some.dll",
            "Function",
            UnimplementedPolicy::ReturnZero,
        )
        .unwrap();
        // SAFETY: the stub, which takes any arguments.
        let f: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(at) };
        assert_eq!((f(1, 2), f(3, 4)), (0, 0));
    }
}
