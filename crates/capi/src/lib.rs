//! C ABI over the hotset runtime.
//!
//! An engine opens a handle from a model, its expert pack and a plan, points
//! each stacked expert tensor at the slots [`hotset_find_tensor`] names, and
//! before every expert matmul calls [`hotset_route`] to make the routed
//! experts resident and swap their ids for slot indices. Weights and outputs
//! stay those of the model; only where experts live changes. The C header is
//! `include/hotset.h`.
//!
//! No call unwinds into C: errors and panics return a failure value and set
//! [`hotset_last_error`].

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;

mod recorder;
mod session;

pub use session::{Error, Session, Stats, Tensor};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static CHECK_WARNING: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(message: &str) {
    let message = CString::new(message.replace('\0', " ")).expect("NULs were replaced");
    LAST_ERROR.with(|e| *e.borrow_mut() = message);
}

/// Runs `f`, turning an error or a panic into `failed` and the thread's
/// last error.
fn guard<T>(failed: T, f: impl FnOnce() -> Result<T, Error>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => {
            set_error(&e.to_string());
            failed
        }
        Err(panic) => {
            let what = panic
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("unknown panic");
            set_error(&format!("internal error: {what}"));
            failed
        }
    }
}

/// A UTF-8 path from C, or an error naming `what`.
///
/// # Safety
/// `p` is NULL or a NUL-terminated string valid for the call.
unsafe fn path<'a>(p: *const c_char, what: &str) -> Result<&'a Path, Error> {
    if p.is_null() {
        return Err(Error::Invalid(format!("the {what} path is NULL")));
    }
    // SAFETY: non-NULL and NUL-terminated per the caller's contract.
    let s = unsafe { CStr::from_ptr(p) };
    s.to_str()
        .map(Path::new)
        .map_err(|_| Error::Invalid(format!("the {what} path is not UTF-8")))
}

/// The message of the last failed call on this thread; empty when none
/// failed. Valid until the next failing call on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn hotset_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Opens a runtime for `model` with experts from `pack` placed as `plan`
/// says; NULL on failure.
///
/// `hw` is a hardware profile or NULL; with one, reads go through the
/// backend it measures fastest on its `ssd` tier. `depth` is the
/// number of reads in flight, 0 for the default. `context` is the engine's
/// context size in tokens, which the memory warning sizes the KV cache
/// for; 0 for 4096.
///
/// # Safety
/// Each path is NULL or a NUL-terminated string valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_open(
    model: *const c_char,
    pack: *const c_char,
    plan: *const c_char,
    hw: *const c_char,
    depth: usize,
    context: usize,
) -> *mut Session {
    guard(ptr::null_mut(), || {
        // SAFETY: the caller passes NULL or NUL-terminated strings.
        let (model, pack, plan) = unsafe {
            (
                path(model, "model")?,
                path(pack, "pack")?,
                path(plan, "plan")?,
            )
        };
        let hw = if hw.is_null() {
            None
        } else {
            // SAFETY: as above.
            Some(unsafe { path(hw, "hardware profile")? })
        };
        let depth = if depth == 0 {
            hotset_runtime::Config::default().depth
        } else {
            depth
        };
        let session = Session::open(model, pack, plan, hw, depth, tokens(context))?;
        Ok(Box::into_raw(Box::new(session)))
    })
}

/// The context size an engine passed, 0 meaning the default.
fn tokens(context: usize) -> u64 {
    match context {
        0 => hotset_runtime::DEFAULT_CONTEXT,
        n => n as u64,
    }
}

/// Sets `*warning` to what [`hotset_warning`] would report for a
/// [`hotset_open`] with the same arguments, or NULL, without allocating the
/// slots: 0 on success, -1 on failure. With `mtp` nonzero the memory warning
/// also counts the model's MTP blocks, which an engine drafting with them
/// keeps resident.
///
/// An engine calls it first so a plan too large for the machine is reported
/// before its slots exhaust memory.
///
/// # Safety
/// `model`, `pack` and `plan` are NULL or NUL-terminated strings valid for
/// the call, and `warning` is valid for a write. The text stays valid until
/// the next `hotset_check` on this thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_check(
    model: *const c_char,
    pack: *const c_char,
    plan: *const c_char,
    context: usize,
    mtp: c_int,
    warning: *mut *const c_char,
) -> c_int {
    guard(-1, || {
        if warning.is_null() {
            return Err(Error::Invalid("hotset_check got a NULL warning".into()));
        }
        // SAFETY: the caller passes NULL or NUL-terminated strings.
        let (model, pack, plan) = unsafe {
            (
                path(model, "model")?,
                path(pack, "pack")?,
                path(plan, "plan")?,
            )
        };
        let found = session::check(model, pack, plan, tokens(context), mtp != 0)?;
        let text = CHECK_WARNING.with(|w| {
            let mut w = w.borrow_mut();
            *w = found;
            w.as_deref().map_or(ptr::null(), CStr::as_ptr)
        });
        // SAFETY: checked non-NULL, valid for a write per the contract.
        unsafe { *warning = text };
        Ok(0)
    })
}

/// Closes a handle from [`hotset_open`]; NULL is ignored.
///
/// # Safety
/// `h` is NULL or a handle from [`hotset_open`] not closed before, and no
/// tensor still points at its slots when the engine computes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_close(h: *mut Session) {
    if !h.is_null() {
        // SAFETY: an open handle is a leaked box, closed once.
        drop(unsafe { Box::from_raw(h) });
    }
}

/// Fills `out` with the slots of the stacked expert tensor `name`: 1 when
/// it is one, 0 when not, -1 on bad arguments.
///
/// # Safety
/// `h` is an open handle, `name` a NUL-terminated string and `out` valid
/// for a write, each for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_find_tensor(
    h: *const Session,
    name: *const c_char,
    out: *mut Tensor,
) -> c_int {
    guard(-1, || {
        if h.is_null() || name.is_null() || out.is_null() {
            return Err(Error::Invalid(
                "hotset_find_tensor got a NULL argument".into(),
            ));
        }
        // SAFETY: an open handle and a NUL-terminated name per the contract.
        let (session, name) = unsafe { (&*h, CStr::from_ptr(name)) };
        let Some(t) = name.to_str().ok().and_then(|n| session.tensor(n)) else {
            return Ok(0);
        };
        // SAFETY: `out` is valid for a write per the contract.
        unsafe { out.write(t) };
        Ok(1)
    })
}

/// Makes the experts block `block` routed resident and writes the slot of
/// each id to `slots`: 0 on success, -1 on failure.
///
/// `ids` holds `k` expert ids for each of `n_tokens` tokens, token-major;
/// `slots` has room for as many. The slots stay valid until the next
/// `hotset_route`, so the engine computes the block's experts before then.
///
/// # Safety
/// `h` is an open handle not used by another thread during the call, `ids`
/// is readable and `slots` writable for `k * n_tokens` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_route(
    h: *mut Session,
    block: u32,
    ids: *const i32,
    k: usize,
    n_tokens: usize,
    slots: *mut i32,
) -> c_int {
    guard(-1, || {
        let n = k
            .checked_mul(n_tokens)
            .ok_or_else(|| Error::Invalid("k * n_tokens overflows".into()))?;
        if h.is_null() || ids.is_null() || slots.is_null() || n == 0 {
            return Err(Error::Invalid(
                "hotset_route got a NULL argument or no ids".into(),
            ));
        }
        // SAFETY: an open, unshared handle and buffers of `n` values per
        // the contract.
        let (session, ids, slots) = unsafe {
            (
                &mut *h,
                std::slice::from_raw_parts(ids, n),
                std::slice::from_raw_parts_mut(slots, n),
            )
        };
        session.route(block, ids, k, slots)?;
        Ok(0)
    })
}

/// Starts reading the experts `ids` of block `block` that are not resident,
/// so its next [`hotset_route`] finds them: 0 on success, -1 on failure.
///
/// Returns before the reads finish; the next route for any block waits for
/// them. Slots handed out by earlier routes stay valid. Duplicates and ids
/// the plan keeps resident are fine; at most the plan's staging count is
/// read.
///
/// # Safety
/// `h` is an open handle not used by another thread during the call and
/// `ids` is readable for `n` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_prefetch(
    h: *mut Session,
    block: u32,
    ids: *const i32,
    n: usize,
) -> c_int {
    guard(-1, || {
        if h.is_null() || (ids.is_null() && n > 0) {
            return Err(Error::Invalid("hotset_prefetch got a NULL argument".into()));
        }
        // SAFETY: an open, unshared handle and `n` readable values per the
        // contract.
        let (session, ids) = unsafe {
            (
                &mut *h,
                if n == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(ids, n)
                },
            )
        };
        session.prefetch(block, ids)?;
        Ok(0)
    })
}

/// Why decode may run slowly, such as too little memory beside the plan's
/// slots, staging, dense weights and KV cache or a plan scored for another
/// engine, one line per finding, or NULL when nothing was found at open.
///
/// # Safety
/// `h` is NULL or an open handle; the text lives as long as the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_warning(h: *const Session) -> *const c_char {
    if h.is_null() {
        return ptr::null();
    }
    // SAFETY: an open handle per the contract.
    unsafe { &*h }.warning().map_or(ptr::null(), CStr::as_ptr)
}

/// Fills `out` with the counters since open: 0 on success, -1 on NULL.
///
/// # Safety
/// `h` is an open handle and `out` valid for a write, each for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_read_stats(h: *const Session, out: *mut Stats) -> c_int {
    guard(-1, || {
        if h.is_null() || out.is_null() {
            return Err(Error::Invalid(
                "hotset_read_stats got a NULL argument".into(),
            ));
        }
        // SAFETY: an open handle per the contract.
        let stats = unsafe { &*h }.stats();
        // SAFETY: `out` is valid for a write per the contract.
        unsafe { out.write(stats) };
        Ok(0)
    })
}

/// Writes the tokens routed since open as an `.hst` trace to `file`, once
/// 65536 were routed only the newest 32768 or more: 0 on success, -1 on
/// failure. Call it between decode calls, since it ends the
/// current micro-batch.
///
/// # Safety
/// `h` is an open handle not used by another thread during the call and
/// `file` a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hotset_trace_write(h: *mut Session, file: *const c_char) -> c_int {
    guard(-1, || {
        if h.is_null() {
            return Err(Error::Invalid(
                "hotset_trace_write got a NULL handle".into(),
            ));
        }
        // SAFETY: an open, unshared handle and a NUL-terminated path.
        let (session, file) = unsafe { (&mut *h, path(file, "trace")?) };
        session.write_trace(file)?;
        Ok(0)
    })
}
