#!/usr/bin/env python3
"""Target-authoritative Native DSpark adapter for the mature Python runtime.

DSpark proposes untrusted token IDs.  The Python structural68 target remains
the only authority that may emit tokens.  This module advances assistant state
only with post-layer rows from target passes that the exact verifier committed.
"""
from __future__ import annotations

import ctypes
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch


TARGET_TAP_LAYER_IDS = (2, 23, 47, 71, 89)
DEFAULT_HIDDEN_SIZE = 7168
MAX_DRAFTS = 7
_ERROR_CAPACITY = 4096


@dataclass(frozen=True)
class TapRows:
    """One contiguous CPU BF16 matrix with physical-tap order preserved."""

    tensor: torch.Tensor
    rows: int
    columns: int

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.columns <= 0:
            raise ValueError("DSpark tap geometry must be positive")
        if self.tensor.device.type != "cpu":
            raise ValueError("DSpark tap rows must be staged on CPU")
        if self.tensor.dtype != torch.bfloat16 or not self.tensor.is_contiguous():
            raise ValueError("DSpark tap rows must be contiguous CPU BF16")
        if tuple(self.tensor.shape) != (self.rows, self.columns):
            raise ValueError("DSpark tap tensor shape disagrees with its contract")

    @property
    def byte_length(self) -> int:
        return self.rows * self.columns * 2

    @property
    def pointer(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(self.tensor.data_ptr())


class TargetTapCapture:
    """Capture five post-layer target activations into one device buffer."""

    layer_ids = TARGET_TAP_LAYER_IDS

    def __init__(self, rows: int, *, hidden_size: int = DEFAULT_HIDDEN_SIZE):
        if type(rows) is not int or rows <= 0:
            raise ValueError("DSpark capture rows must be a positive integer")
        if type(hidden_size) is not int or hidden_size <= 0:
            raise ValueError("DSpark hidden size must be a positive integer")
        self.rows = rows
        self.hidden_size = hidden_size
        self.columns = hidden_size * len(TARGET_TAP_LAYER_IDS)
        self._next = 0
        self._buffer = None
        self._finalized = False

    def capture(self, physical_layer: int, hidden: torch.Tensor) -> None:
        if self._finalized:
            raise RuntimeError("DSpark tap capture is already finalized")
        if self._next >= len(TARGET_TAP_LAYER_IDS):
            raise RuntimeError("DSpark tap capture received an extra layer")
        expected = TARGET_TAP_LAYER_IDS[self._next]
        if int(physical_layer) != expected:
            raise RuntimeError(
                f"DSpark tap expected physical layer {expected}, got {physical_layer}"
            )
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size:
            raise RuntimeError("DSpark target hidden has the wrong [B,T,H] shape")
        flattened = hidden.detach().reshape(-1, self.hidden_size)
        if flattened.shape[0] != self.rows:
            raise RuntimeError("DSpark target hidden row count changed within a pass")
        if self._buffer is None:
            self._buffer = torch.empty(
                (self.rows, self.columns),
                device=flattened.device,
                dtype=torch.bfloat16,
            )
        elif self._buffer.device != flattened.device:
            raise RuntimeError("DSpark tap device changed within a target pass")
        start = self._next * self.hidden_size
        self._buffer[:, start:start + self.hidden_size].copy_(flattened)
        self._next += 1

    def finalize(self) -> TapRows:
        if self._finalized:
            raise RuntimeError("DSpark tap capture was finalized twice")
        self._finalized = True
        if self._next != len(TARGET_TAP_LAYER_IDS) or self._buffer is None:
            missing = TARGET_TAP_LAYER_IDS[self._next:]
            raise RuntimeError(f"DSpark tap capture is missing physical layers {missing}")
        # Exactly one device-to-host handoff per authoritative target pass.
        cpu = self._buffer.to(device="cpu", dtype=torch.bfloat16).contiguous()
        self._buffer = None
        return TapRows(cpu, self.rows, self.columns)

    def discard(self) -> None:
        self._buffer = None
        self._finalized = True


@dataclass(frozen=True)
class Proposal:
    token_ids: tuple[int, ...]
    target_token_count: int
    seconds: float
    confidence_stopped: bool = False


@dataclass
class _StagedVerification:
    accepted: int
    drafts: tuple[int, ...]
    emitted: tuple[int, ...]
    committed_input_ids: tuple[int, ...]
    rows: TapRows
    verifier_seconds: float


class _ProposalReport(ctypes.Structure):
    _fields_ = [
        ("token_count", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("token_ids", ctypes.c_uint32 * MAX_DRAFTS),
        ("proposal_seconds", ctypes.c_double),
    ]


class _ResolveReport(ctypes.Structure):
    _fields_ = [
        ("proposals_enabled", ctypes.c_uint32),
        ("state_aligned", ctypes.c_uint32),
        ("qualified", ctypes.c_uint32),
        ("next_width", ctypes.c_uint32),
    ]


def _u32_array(values: Sequence[int]):
    checked = []
    for value in values:
        value = int(value)
        if value < 0 or value >= 2**32:
            raise ValueError("token ID is outside uint32")
        checked.append(value)
    array_type = ctypes.c_uint32 * len(checked)
    return array_type(*checked)


class CtypesDSparkBridge:
    """Lifetime-safe Python owner for the narrow Rust cdylib facade."""

    def __init__(
        self,
        library: os.PathLike[str] | str,
        model_root: os.PathLike[str] | str,
        dspark_root: os.PathLike[str] | str,
        *,
        device_index: int = 0,
        max_context: int = 8192,
    ):
        library = Path(library).expanduser().resolve(strict=True)
        model_root = Path(model_root).expanduser().resolve(strict=True)
        dspark_root = Path(dspark_root).expanduser().resolve(strict=True)
        if not library.is_file() or not model_root.is_dir() or not dspark_root.is_dir():
            raise ValueError("DSpark bridge/model/checkpoint paths are invalid")
        self._lib = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)
        self._configure_signatures()
        self._handle = ctypes.c_uint64()
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        status = self._lib.deltafin_python_dspark_create_v1(
            os.fsencode(model_root),
            os.fsencode(dspark_root),
            ctypes.c_uint32(device_index),
            ctypes.c_uint64(max_context),
            ctypes.byref(self._handle),
            error,
            len(error),
        )
        self._check(status, error, "create")
        if self._handle.value == 0:
            raise RuntimeError("Native DSpark bridge returned a null handle")
        self._closed = False

    def _configure_signatures(self) -> None:
        lib = self._lib
        u32p = ctypes.POINTER(ctypes.c_uint32)
        voidp = ctypes.c_void_p
        size = ctypes.c_size_t
        lib.deltafin_python_dspark_create_v1.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            voidp,
            size,
        ]
        lib.deltafin_python_dspark_create_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_destroy_v1.argtypes = [ctypes.c_uint64, voidp, size]
        lib.deltafin_python_dspark_destroy_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_begin_request_v1.argtypes = [
            ctypes.c_uint64,
            u32p,
            ctypes.c_uint64,
            voidp,
            size,
        ]
        lib.deltafin_python_dspark_begin_request_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_append_v1.argtypes = [
            ctypes.c_uint64,
            u32p,
            ctypes.c_uint64,
            voidp,
            ctypes.c_uint64,
            voidp,
            size,
        ]
        lib.deltafin_python_dspark_append_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_propose_v1.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_ProposalReport),
            voidp,
            size,
        ]
        lib.deltafin_python_dspark_propose_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_resolve_v1.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint32,
            u32p,
            ctypes.c_uint32,
            u32p,
            ctypes.c_uint32,
            u32p,
            ctypes.c_uint32,
            voidp,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(_ResolveReport),
            voidp,
            size,
        ]
        lib.deltafin_python_dspark_resolve_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_abort_v1.argtypes = [ctypes.c_uint64, voidp, size]
        lib.deltafin_python_dspark_abort_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_finish_request_v1.argtypes = [
            ctypes.c_uint64,
            voidp,
            size,
        ]
        lib.deltafin_python_dspark_finish_request_v1.restype = ctypes.c_int32
        lib.deltafin_python_dspark_status_json_v1.argtypes = [
            ctypes.c_uint64,
            voidp,
            size,
            voidp,
            size,
        ]
        lib.deltafin_python_dspark_status_json_v1.restype = ctypes.c_int32

    @staticmethod
    def _check(status: int, error, operation: str) -> None:
        if status == 0:
            return
        detail = error.value.decode("utf-8", errors="replace")
        raise RuntimeError(f"Native DSpark {operation} failed: {detail}")

    def _call(self, name: str, *arguments) -> None:
        if self._closed:
            raise RuntimeError("Native DSpark bridge is closed")
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        status = getattr(self._lib, name)(
            self._handle, *arguments, error, len(error)
        )
        self._check(status, error, name)

    def begin_request(self, prompt_ids: Sequence[int]) -> None:
        ids = _u32_array(prompt_ids)
        self._call(
            "deltafin_python_dspark_begin_request_v1",
            ids,
            ctypes.c_uint64(len(ids)),
        )

    def append_committed(self, token_ids: Sequence[int], rows: TapRows) -> None:
        ids = _u32_array(token_ids)
        if len(ids) != rows.rows:
            raise ValueError("DSpark append token and row counts differ")
        self._call(
            "deltafin_python_dspark_append_v1",
            ids,
            ctypes.c_uint64(len(ids)),
            rows.pointer,
            ctypes.c_uint64(rows.byte_length),
        )

    def propose(self, pending: int, width: int):
        if width < 1 or width > MAX_DRAFTS:
            raise ValueError("DSpark proposal width must be in [1,7]")
        report = _ProposalReport()
        started = time.perf_counter()
        self._call(
            "deltafin_python_dspark_propose_v1",
            ctypes.c_uint32(pending),
            ctypes.c_uint32(width),
            ctypes.byref(report),
        )
        elapsed = time.perf_counter() - started
        if report.token_count < 1 or report.token_count > width:
            raise RuntimeError("Native DSpark proposal report has an invalid width")
        tokens = tuple(int(report.token_ids[i]) for i in range(report.token_count))
        return tokens, {
            "proposal_seconds": float(report.proposal_seconds),
            "bridge_seconds": elapsed,
            "generated_drafts": int(report.token_count),
        }

    def resolve(
        self,
        accepted: int,
        drafts: Sequence[int],
        emitted: Sequence[int],
        committed_ids: Sequence[int],
        rows: TapRows,
        verifier_seconds: float,
    ) -> dict[str, Any]:
        drafts_array = _u32_array(drafts)
        emitted_array = _u32_array(emitted)
        committed_array = _u32_array(committed_ids)
        if len(committed_array) != rows.rows:
            raise ValueError("DSpark resolve token and row counts differ")
        report = _ResolveReport()
        self._call(
            "deltafin_python_dspark_resolve_v1",
            ctypes.c_uint32(accepted),
            drafts_array,
            ctypes.c_uint32(len(drafts_array)),
            emitted_array,
            ctypes.c_uint32(len(emitted_array)),
            committed_array,
            ctypes.c_uint32(len(committed_array)),
            rows.pointer,
            ctypes.c_uint64(rows.byte_length),
            ctypes.c_uint64(max(0, int(verifier_seconds * 1_000_000_000))),
            ctypes.byref(report),
        )
        return {
            "proposals_enabled": bool(report.proposals_enabled),
            "state_aligned": bool(report.state_aligned),
            "qualified": bool(report.qualified),
            "next_width": int(report.next_width),
        }

    def abort_proposal(self) -> None:
        self._call("deltafin_python_dspark_abort_v1")

    def finish_request(self) -> None:
        self._call("deltafin_python_dspark_finish_request_v1")

    def status(self) -> dict[str, Any]:
        if self._closed:
            return {"closed": True}
        output = ctypes.create_string_buffer(16384)
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        status = self._lib.deltafin_python_dspark_status_json_v1(
            self._handle,
            output,
            len(output),
            error,
            len(error),
        )
        self._check(status, error, "status")
        return json.loads(output.value)

    def close(self) -> None:
        if self._closed:
            return
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        status = self._lib.deltafin_python_dspark_destroy_v1(
            self._handle, error, len(error)
        )
        self._closed = True
        self._handle = ctypes.c_uint64()
        self._check(status, error, "destroy")


class NativeDSparkDrafter:
    """Universal-drafter protocol backed by transactional Native DSpark."""

    source = "native-dspark"
    is_self_draft = False

    def __init__(
        self,
        bridge,
        *,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        target_commit_mode: str = "sequential",
    ):
        if target_commit_mode not in {"replay", "sequential", "row-exact-T"}:
            raise ValueError(
                "DSpark target commit mode must be replay, sequential or "
                "row-exact-T"
            )
        self.bridge = bridge
        self.hidden_size = hidden_size
        self.target_commit_mode = target_commit_mode
        self.failures = 0
        self._request_active = False
        self._proposal = None
        self._staged = None
        self._last_proposal_evidence = None
        self._last_decision = None
        self._proposal_seconds_total = 0.0

    @classmethod
    def from_environment(cls, model_root: os.PathLike[str] | str):
        library = os.environ.get("K3_DSPARK_BRIDGE", "").strip()
        checkpoint = os.environ.get("K3_DSPARK_ROOT", "").strip()
        if not library or not checkpoint:
            raise ValueError(
                "K3_DSPARK_BRIDGE and K3_DSPARK_ROOT are required for native-dspark"
            )
        max_context = int(os.environ.get("K3_DSPARK_MAX_CONTEXT", "8192"))
        bridge = CtypesDSparkBridge(
            library,
            model_root,
            checkpoint,
            device_index=0,
            max_context=max_context,
        )
        return cls(
            bridge,
            target_commit_mode=os.environ.get(
                "K3_DSPARK_TARGET_COMMIT", "sequential"
            ).strip(),
        )

    def new_target_capture(self, rows: int) -> TargetTapCapture:
        return TargetTapCapture(rows, hidden_size=self.hidden_size)

    def combine_target_captures(
        self, captures: Sequence[TargetTapCapture | TapRows]
    ) -> TapRows:
        rows = [
            capture.finalize()
            if isinstance(capture, TargetTapCapture) else capture
            for capture in captures
        ]
        if not rows:
            raise ValueError("DSpark target capture list cannot be empty")
        columns = rows[0].columns
        if any(row.columns != columns for row in rows):
            raise ValueError("DSpark target captures have different widths")
        tensor = torch.cat([row.tensor for row in rows], dim=0).contiguous()
        return TapRows(tensor, sum(row.rows for row in rows), columns)

    def prefix_target_capture(
        self, capture: TargetTapCapture | TapRows, rows: int
    ) -> TapRows:
        result = (
            capture.finalize()
            if isinstance(capture, TargetTapCapture) else capture
        )
        if type(rows) is not int or rows <= 0 or rows > result.rows:
            raise ValueError("DSpark target capture prefix is invalid")
        return TapRows(
            result.tensor[:rows].contiguous(), rows, result.columns
        )

    def prime_target_context(
        self, prompt_ids: Sequence[int], capture: TargetTapCapture | TapRows
    ) -> None:
        if self._request_active:
            raise RuntimeError("Native DSpark request is already active")
        rows = capture.finalize() if isinstance(capture, TargetTapCapture) else capture
        if len(prompt_ids) != rows.rows:
            raise ValueError("DSpark prompt token and tap row counts differ")
        self.bridge.begin_request(prompt_ids)
        try:
            self.bridge.append_committed(prompt_ids, rows)
        except BaseException:
            try:
                self.bridge.finish_request()
            finally:
                raise
        self._request_active = True

    def propose(self, history: Sequence[int], width: int) -> Proposal:
        if not self._request_active:
            raise RuntimeError("Native DSpark was not primed from target prefill")
        if self._proposal is not None:
            raise RuntimeError("Native DSpark already has an active proposal")
        if not history:
            raise ValueError("Native DSpark requires target history")
        tokens, evidence = self.bridge.propose(int(history[-1]), int(width))
        self._proposal = tuple(tokens)
        self._last_proposal_evidence = dict(evidence)
        proposal_seconds = float(evidence.get("proposal_seconds", 0.0))
        self._proposal_seconds_total += proposal_seconds
        return Proposal(self._proposal, len(self._proposal), proposal_seconds)

    def last_proposal_evidence(self):
        return None if self._last_proposal_evidence is None else dict(self._last_proposal_evidence)

    def stage_verified_target(
        self,
        *,
        accepted: int,
        drafts: Sequence[int],
        emitted: Sequence[int],
        committed_input_ids: Sequence[int],
        rows: TargetTapCapture | TapRows,
        verifier_seconds: float,
    ) -> None:
        if self._proposal is None or tuple(drafts) != self._proposal:
            raise RuntimeError("DSpark staged verifier result has no matching proposal")
        rows = rows.finalize() if isinstance(rows, TargetTapCapture) else rows
        committed_input_ids = tuple(int(value) for value in committed_input_ids)
        emitted = tuple(int(value) for value in emitted)
        if rows.rows != len(committed_input_ids) or len(emitted) != rows.rows:
            raise ValueError("DSpark committed input row count differs from verifier output")
        self._staged = _StagedVerification(
            int(accepted),
            tuple(int(value) for value in drafts),
            emitted,
            committed_input_ids,
            rows,
            float(verifier_seconds),
        )

    def commit_verified(
        self, accepted: int, drafts: Sequence[int], emitted: Sequence[int]
    ) -> dict[str, Any]:
        staged = self._staged
        if staged is None or (
            staged.accepted != int(accepted)
            or staged.drafts != tuple(drafts)
            or staged.emitted != tuple(emitted)
        ):
            raise RuntimeError("DSpark staged verifier result does not match commit")
        self._last_decision = self.bridge.resolve(
            staged.accepted,
            staged.drafts,
            staged.emitted,
            staged.committed_input_ids,
            staged.rows,
            staged.verifier_seconds,
        )
        self._proposal = None
        self._staged = None
        return dict(self._last_decision)

    def abort_proposal(self) -> None:
        if self._proposal is not None:
            try:
                self.bridge.abort_proposal()
            finally:
                self._proposal = None
                self._staged = None

    def record_failure(self) -> None:
        self.failures += 1

    def finish_request(self) -> None:
        if not self._request_active:
            return
        try:
            try:
                self.abort_proposal()
            finally:
                # The Native request owns more state than the current proposal.
                # Even a failed abort must not prevent the request from ending.
                self.bridge.finish_request()
        finally:
            self._request_active = False
            self._proposal = None
            self._staged = None

    def close(self) -> None:
        try:
            self.finish_request()
        finally:
            self.bridge.close()

    def status(self) -> dict[str, Any]:
        result = dict(self.bridge.status())
        # ``kimi_run.py`` prints the established universal-draft counters at
        # shutdown.  Preserve those names while retaining the richer native
        # metrics so P0/P1 evidence uses one reporting path.
        result.setdefault("proposals", 0)
        result.setdefault("emitted_tokens", 0)
        result.setdefault("accepted_drafts", 0)
        result.setdefault("submitted_drafts", 0)
        result.setdefault("generated_drafts", 0)
        result["target_drafts"] = int(result["submitted_drafts"])
        result["assistant_tokens"] = int(result["generated_drafts"])
        result["seconds"] = self._proposal_seconds_total
        result.update(
            {
                "source": self.source,
                "request_active": self._request_active,
                "proposal_active": self._proposal is not None,
                "failures": self.failures,
                "last_decision": self._last_decision,
                "last_proposal_evidence": self._last_proposal_evidence,
            }
        )
        return result
