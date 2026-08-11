//! Narrow in-process ABI for the mature Python target plus Native DSpark.
//!
//! Python remains the sole token authority. This module owns only the optional
//! DSpark state machine, its provider session, and target-certified tap rows.

use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::path::PathBuf;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde_json::json;

use crate::dspark_provider::NativeDSparkBackend;
use crate::dspark_runtime::{DSparkRuntime, DraftLease, DraftProposal, TargetCache};
use crate::engine::build_python_dspark_components;
use crate::provider::NativeProviderSession;

const TARGET_CONTEXT_COLUMNS: usize = 5 * 7_168;
const MAX_DRAFTS: usize = 7;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ProposalReportV1 {
    token_count: u32,
    reserved0: u32,
    token_ids: [u32; MAX_DRAFTS],
    proposal_seconds: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ResolveReportV1 {
    proposals_enabled: u32,
    state_aligned: u32,
    qualified: u32,
    next_width: u32,
}

struct Bridge {
    provider: NativeProviderSession,
    runtime: DSparkRuntime<NativeDSparkBackend>,
    lease: Option<DraftLease>,
    proposal: Option<DraftProposal>,
}

fn finish_after_abort(
    abort_result: std::result::Result<(), String>,
    finish: impl FnOnce() -> std::result::Result<(), String>,
) -> (std::result::Result<(), String>, bool) {
    let finish_result = finish();
    let request_finished = finish_result.is_ok();
    let result = match (abort_result, finish_result) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(abort_error), Ok(())) => Err(abort_error),
        (Ok(()), Err(finish_error)) => Err(format!("finish DSpark request: {finish_error}")),
        (Err(abort_error), Err(finish_error)) => Err(format!(
            "{abort_error}; additionally failed to finish DSpark request: {finish_error}"
        )),
    };
    (result, request_finished)
}

impl Bridge {
    fn finish(&mut self) -> std::result::Result<(), String> {
        let Some(lease) = self.lease.as_ref() else {
            self.proposal = None;
            return Ok(());
        };
        let abort_result = if let Some(proposal) = self.proposal.as_ref() {
            self.runtime
                .abort_proposal(lease, Some(proposal))
                .map(|_| ())
                .map_err(|error| format!("abort active DSpark proposal: {error}"))
        } else {
            Ok(())
        };
        self.proposal = None;
        let (result, request_finished) = finish_after_abort(abort_result, || {
            self.runtime
                .finish_request(lease)
                .map_err(|error| error.to_string())
        });
        if request_finished {
            self.lease = None;
        }
        result
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

static BRIDGES: OnceLock<Mutex<HashMap<u64, Bridge>>> = OnceLock::new();
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

fn bridges() -> &'static Mutex<HashMap<u64, Bridge>> {
    BRIDGES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn with_bridge_mut<T>(
    handle: u64,
    operation: impl FnOnce(&mut Bridge) -> std::result::Result<T, String>,
) -> std::result::Result<T, String> {
    if handle == 0 {
        return Err("DSpark bridge handle is zero".to_owned());
    }
    let mut registry = bridges()
        .lock()
        .map_err(|_| "DSpark bridge registry is poisoned".to_owned())?;
    let bridge = registry
        .get_mut(&handle)
        .ok_or_else(|| format!("unknown DSpark bridge handle {handle}"))?;
    operation(bridge)
}

fn write_message(destination: *mut c_char, capacity: usize, message: &str) {
    if destination.is_null() || capacity == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let count = bytes.len().min(capacity - 1);
    // SAFETY: the caller promises a writable C buffer of `capacity` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination.cast::<u8>(), count);
        destination.add(count).write(0);
    }
}

fn finish_status(
    result: std::result::Result<(), String>,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    match result {
        Ok(()) => {
            write_message(error, error_capacity, "");
            0
        }
        Err(message) => {
            write_message(error, error_capacity, &message);
            1
        }
    }
}

unsafe fn required_path(
    pointer: *const c_char,
    label: &str,
) -> std::result::Result<PathBuf, String> {
    if pointer.is_null() {
        return Err(format!("{label} pointer is null"));
    }
    // SAFETY: non-null pointer is required to reference a NUL-terminated path.
    let value = unsafe { CStr::from_ptr(pointer) }
        .to_str()
        .map_err(|error| format!("{label} is not UTF-8: {error}"))?;
    if value.is_empty() {
        return Err(format!("{label} is empty"));
    }
    Ok(PathBuf::from(value))
}

unsafe fn required_u32_slice<'a>(
    pointer: *const u32,
    count: u64,
    label: &str,
) -> std::result::Result<&'a [u32], String> {
    let count = usize::try_from(count).map_err(|_| format!("{label} count exceeds usize"))?;
    if count == 0 {
        return Err(format!("{label} must not be empty"));
    }
    if pointer.is_null() {
        return Err(format!("{label} pointer is null"));
    }
    // SAFETY: caller supplies `count` readable u32 values for this call.
    Ok(unsafe { slice::from_raw_parts(pointer, count) })
}

unsafe fn required_bytes<'a>(
    pointer: *const u8,
    byte_length: u64,
    expected: usize,
    label: &str,
) -> std::result::Result<&'a [u8], String> {
    let length =
        usize::try_from(byte_length).map_err(|_| format!("{label} byte length exceeds usize"))?;
    if length != expected {
        return Err(format!("{label} needs {expected} bytes; got {length}"));
    }
    if pointer.is_null() {
        return Err(format!("{label} pointer is null"));
    }
    // SAFETY: caller supplies `length` readable bytes for this synchronous call.
    Ok(unsafe { slice::from_raw_parts(pointer, length) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn deltafin_python_dspark_create_v1(
    model_root: *const c_char,
    dspark_root: *const c_char,
    device_index: u32,
    max_context_tokens: u64,
    output_handle: *mut u64,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = (|| {
        if output_handle.is_null() {
            return Err("DSpark output handle pointer is null".to_owned());
        }
        // SAFETY: checked non-null output belongs to the caller.
        unsafe { output_handle.write(0) };
        let device_index = u16::try_from(device_index)
            .map_err(|_| "DSpark CUDA device index exceeds u16".to_owned())?;
        let max_context_tokens = usize::try_from(max_context_tokens)
            .map_err(|_| "DSpark max context exceeds usize".to_owned())?;
        if max_context_tokens == 0 {
            return Err("DSpark max context must be positive".to_owned());
        }
        // SAFETY: path pointers are validated before conversion.
        let model_root = unsafe { required_path(model_root, "model root") }?;
        // SAFETY: path pointers are validated before conversion.
        let dspark_root = unsafe { required_path(dspark_root, "DSpark root") }?;
        let components = build_python_dspark_components(
            &model_root,
            &dspark_root,
            device_index,
            max_context_tokens,
        )
        .map_err(|error| format!("bootstrap Python DSpark bridge: {error}"))?;
        let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
        if handle == 0 {
            return Err("DSpark bridge handle space exhausted".to_owned());
        }
        let bridge = Bridge {
            provider: components.provider,
            runtime: components.runtime,
            lease: None,
            proposal: None,
        };
        bridges()
            .lock()
            .map_err(|_| "DSpark bridge registry is poisoned".to_owned())?
            .insert(handle, bridge);
        // SAFETY: checked non-null output belongs to the caller.
        unsafe { output_handle.write(handle) };
        Ok(())
    })();
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
pub extern "C" fn deltafin_python_dspark_destroy_v1(
    handle: u64,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = (|| {
        let bridge = bridges()
            .lock()
            .map_err(|_| "DSpark bridge registry is poisoned".to_owned())?
            .remove(&handle)
            .ok_or_else(|| format!("unknown DSpark bridge handle {handle}"))?;
        drop(bridge);
        Ok(())
    })();
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn deltafin_python_dspark_begin_request_v1(
    handle: u64,
    prompt_ids: *const u32,
    prompt_count: u64,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = (|| {
        // SAFETY: prompt pointer and count are validated as a borrowed slice.
        let prompt = unsafe { required_u32_slice(prompt_ids, prompt_count, "prompt IDs") }?;
        with_bridge_mut(handle, |bridge| {
            if bridge.lease.is_some() {
                return Err("another Python DSpark request is active".to_owned());
            }
            let lease = bridge
                .runtime
                .begin_request(prompt, TargetCache::Miss, true)
                .map_err(|error| format!("begin DSpark request: {error}"))?;
            if !lease.enabled() {
                return Err(format!(
                    "DSpark request was not enabled: {}",
                    lease.reason().unwrap_or("no reason reported")
                ));
            }
            bridge.lease = Some(lease);
            Ok(())
        })
    })();
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn deltafin_python_dspark_append_v1(
    handle: u64,
    token_ids: *const u32,
    token_count: u64,
    target_context_bf16: *const u8,
    target_context_bytes: u64,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = (|| {
        // SAFETY: token pointer and count are validated as a borrowed slice.
        let ids = unsafe { required_u32_slice(token_ids, token_count, "committed token IDs") }?;
        let expected = ids
            .len()
            .checked_mul(TARGET_CONTEXT_COLUMNS)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| "DSpark target-context byte length overflowed".to_owned())?;
        // SAFETY: BF16 pointer and exact geometry are validated synchronously.
        let bytes = unsafe {
            required_bytes(
                target_context_bf16,
                target_context_bytes,
                expected,
                "target context",
            )
        }?;
        with_bridge_mut(handle, |bridge| {
            if bridge.proposal.is_some() {
                return Err("cannot append target rows during a DSpark proposal".to_owned());
            }
            let lease = bridge
                .lease
                .as_ref()
                .ok_or_else(|| "no active Python DSpark request".to_owned())?;
            let tensor = bridge
                .provider
                .upload_bf16(ids.len(), TARGET_CONTEXT_COLUMNS, bytes)
                .map_err(|error| format!("upload target context: {error}"))?;
            let committed = bridge
                .runtime
                .commit_target_rows(lease, &tensor, ids)
                .map_err(|error| format!("commit DSpark target rows: {error}"))?;
            if !committed {
                return Err("DSpark rejected target-certified rows".to_owned());
            }
            Ok(())
        })
    })();
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn deltafin_python_dspark_propose_v1(
    handle: u64,
    pending_token_id: u32,
    max_drafts: u32,
    report: *mut ProposalReportV1,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = (|| {
        if report.is_null() {
            return Err("DSpark proposal report pointer is null".to_owned());
        }
        let max_drafts =
            u8::try_from(max_drafts).map_err(|_| "DSpark proposal width exceeds u8".to_owned())?;
        if !(1..=7).contains(&max_drafts) {
            return Err("DSpark proposal width must be in [1,7]".to_owned());
        }
        let value = with_bridge_mut(handle, |bridge| {
            if bridge.proposal.is_some() {
                return Err("a Python DSpark proposal is already active".to_owned());
            }
            let lease = bridge
                .lease
                .as_ref()
                .ok_or_else(|| "no active Python DSpark request".to_owned())?;
            let proposal = bridge
                .runtime
                .propose(lease, pending_token_id, Some(max_drafts))
                .map_err(|error| format!("propose DSpark tokens: {error}"))?
                .ok_or_else(|| "DSpark proposals are disabled for this request".to_owned())?;
            let mut value = ProposalReportV1 {
                token_count: u32::try_from(proposal.token_ids().len())
                    .map_err(|_| "DSpark proposal length exceeds u32".to_owned())?,
                proposal_seconds: proposal.seconds(),
                ..ProposalReportV1::default()
            };
            value.token_ids[..proposal.token_ids().len()].copy_from_slice(proposal.token_ids());
            bridge.proposal = Some(proposal);
            Ok(value)
        })?;
        // SAFETY: checked non-null report belongs to the caller.
        unsafe { report.write(value) };
        Ok(())
    })();
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn deltafin_python_dspark_resolve_v1(
    handle: u64,
    accepted_drafts: u32,
    draft_ids: *const u32,
    draft_count: u32,
    emitted_ids: *const u32,
    emitted_count: u32,
    committed_input_ids: *const u32,
    committed_count: u32,
    target_context_bf16: *const u8,
    target_context_bytes: u64,
    verifier_nanoseconds: u64,
    report: *mut ResolveReportV1,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = (|| {
        if report.is_null() {
            return Err("DSpark resolve report pointer is null".to_owned());
        }
        // SAFETY: all token pointers and counts are validated as borrowed slices.
        let drafts =
            unsafe { required_u32_slice(draft_ids, u64::from(draft_count), "draft token IDs") }?;
        // SAFETY: emitted target IDs are required to be non-empty.
        let emitted = unsafe {
            required_u32_slice(emitted_ids, u64::from(emitted_count), "emitted token IDs")
        }?;
        // SAFETY: committed input IDs are required to be non-empty.
        let committed = unsafe {
            required_u32_slice(
                committed_input_ids,
                u64::from(committed_count),
                "committed input IDs",
            )
        }?;
        if emitted.len() != committed.len() {
            return Err("emitted and committed target row counts differ".to_owned());
        }
        let expected = committed
            .len()
            .checked_mul(TARGET_CONTEXT_COLUMNS)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| "DSpark verified-context byte length overflowed".to_owned())?;
        // SAFETY: BF16 pointer and exact geometry are validated synchronously.
        let bytes = unsafe {
            required_bytes(
                target_context_bf16,
                target_context_bytes,
                expected,
                "verified target context",
            )
        }?;
        let value = with_bridge_mut(handle, |bridge| {
            let lease = bridge
                .lease
                .as_ref()
                .ok_or_else(|| "no active Python DSpark request".to_owned())?;
            let proposal = bridge
                .proposal
                .as_ref()
                .ok_or_else(|| "no active Python DSpark proposal".to_owned())?;
            if proposal.token_ids() != drafts {
                return Err("Python draft IDs differ from the active native proposal".to_owned());
            }
            if committed.first() != Some(&proposal.pending_token_id())
                || committed.get(1..) != emitted.get(..emitted.len().saturating_sub(1))
            {
                return Err(
                    "Python committed-input rows violate target autoregressive order".to_owned(),
                );
            }
            let tensor = bridge
                .provider
                .upload_bf16(committed.len(), TARGET_CONTEXT_COLUMNS, bytes)
                .map_err(|error| format!("upload verified target context: {error}"))?;
            let decision = bridge
                .runtime
                .resolve(
                    lease,
                    proposal,
                    usize::try_from(accepted_drafts)
                        .map_err(|_| "accepted draft count exceeds usize".to_owned())?,
                    emitted,
                    &tensor,
                    Duration::from_nanos(verifier_nanoseconds),
                )
                .map_err(|error| format!("resolve DSpark proposal: {error}"))?;
            bridge.proposal = None;
            Ok(ResolveReportV1 {
                proposals_enabled: u32::from(decision.proposals_enabled()),
                state_aligned: u32::from(decision.state_aligned()),
                qualified: u32::from(decision.qualified()),
                next_width: u32::from(decision.next_width()),
            })
        })?;
        // SAFETY: checked non-null report belongs to the caller.
        unsafe { report.write(value) };
        Ok(())
    })();
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
pub extern "C" fn deltafin_python_dspark_abort_v1(
    handle: u64,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = with_bridge_mut(handle, |bridge| {
        let lease = bridge
            .lease
            .as_ref()
            .ok_or_else(|| "no active Python DSpark request".to_owned())?;
        let proposal = bridge.proposal.as_ref();
        bridge
            .runtime
            .abort_proposal(lease, proposal)
            .map_err(|error| format!("abort DSpark proposal: {error}"))?;
        bridge.proposal = None;
        Ok(())
    });
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
pub extern "C" fn deltafin_python_dspark_finish_request_v1(
    handle: u64,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = with_bridge_mut(handle, Bridge::finish);
    finish_status(result, error, error_capacity)
}

#[unsafe(no_mangle)]
pub extern "C" fn deltafin_python_dspark_status_json_v1(
    handle: u64,
    output: *mut c_char,
    output_capacity: usize,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let result = (|| {
        if output.is_null() || output_capacity == 0 {
            return Err("DSpark status output buffer is invalid".to_owned());
        }
        let value = with_bridge_mut(handle, |bridge| {
            let metrics = bridge.runtime.metrics();
            let ledger_tokens = match bridge.lease.as_ref() {
                Some(lease) => bridge.runtime.current_ledger(lease).map_or(0, <[u32]>::len),
                None => 0,
            };
            Ok(json!({
                "request_active": bridge.lease.is_some(),
                "proposal_active": bridge.proposal.is_some(),
                "ledger_tokens": ledger_tokens,
                "sessions": metrics.sessions,
                "enabled_sessions": metrics.enabled_sessions,
                "runtime_disables": metrics.runtime_disables,
                "proposals": metrics.proposals,
                "generated_drafts": metrics.generated_drafts,
                "submitted_drafts": metrics.submitted_drafts,
                "accepted_drafts": metrics.accepted_drafts,
                "emitted_tokens": metrics.emitted_tokens,
                "full_matches": metrics.full_matches,
                "partial_matches": metrics.partial_matches,
                "misses": metrics.misses,
                "state_failures": metrics.state_failures,
                "proposal_aborts": metrics.proposal_aborts,
                "verifier_seconds": metrics.verifier_seconds,
            }))
        })?;
        let serialized = serde_json::to_string(&value)
            .map_err(|error| format!("serialize DSpark status: {error}"))?;
        if serialized.len() + 1 > output_capacity {
            return Err(format!(
                "DSpark status needs {} output bytes; capacity is {output_capacity}",
                serialized.len() + 1
            ));
        }
        write_message(output, output_capacity, &serialized);
        Ok(())
    })();
    finish_status(result, error, error_capacity)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::finish_after_abort;

    #[test]
    fn finish_is_attempted_after_abort_failure() {
        let finish_calls = Cell::new(0);
        let (result, request_finished) =
            finish_after_abort(Err("synthetic proposal abort failure".to_owned()), || {
                finish_calls.set(finish_calls.get() + 1);
                Ok(())
            });

        assert_eq!(finish_calls.get(), 1);
        assert!(request_finished);
        assert_eq!(result.unwrap_err(), "synthetic proposal abort failure");
    }

    #[test]
    fn abort_and_finish_failures_are_both_reported() {
        let finish_calls = Cell::new(0);
        let (result, request_finished) =
            finish_after_abort(Err("synthetic proposal abort failure".to_owned()), || {
                finish_calls.set(finish_calls.get() + 1);
                Err("synthetic request finish failure".to_owned())
            });

        assert_eq!(finish_calls.get(), 1);
        assert!(!request_finished);
        assert_eq!(
            result.unwrap_err(),
            "synthetic proposal abort failure; additionally failed to finish DSpark request: \
             synthetic request finish failure"
        );
    }
}
