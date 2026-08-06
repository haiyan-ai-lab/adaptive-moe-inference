"""Safe, capability-gated CUDA MXFP4 MoE bridge.

The native library is intentionally stateless: PyTorch owns all device memory,
the current stream is passed explicitly, and every tensor exposed to ctypes is
recorded on that stream.  Expert residency is keyed by
``(model, device, layer, expert)`` and divided into stable per-layer quotas, so
a forward traversal cannot turn a small cache into a cyclic whole-cache flush.
Route-order accumulation combines independent expert outputs deterministically;
the native kernels never use floating-point atomics for routing.

Nothing is loaded at import time.  ``available(device)`` accepts the backend
only after an ABI/shape handshake and deterministic on-device known-answer
tests.  Callers should retain their established CPU fallback for any exception.
"""
from __future__ import annotations

import collections
import ctypes
import hashlib
import math
import numbers
import os
from pathlib import Path
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Hashable, Iterable, Mapping, Sequence

import numpy as np
import torch


ABI_VERSION = 2
POINTER_LAYOUT = 1
HIDDEN = 3584
INTERMEDIATE = 3072
PACKED_BYTES = 5_505_024
SCALE_BYTES = 344_064
EXPERT_SPAN = 17_547_264
DEFAULT_LAYER_STRATA = 92


def _parse_t1_fast(value: str | None) -> bool:
    """Parse the exact opt-out for the single-position direct route."""
    selected = "1" if value is None else str(value).strip()
    if selected not in {"0", "1"}:
        raise ValueError("K3_CUDA_T1_FAST must be 0 or 1")
    return selected == "1"


T1_FAST = _parse_t1_fast(os.environ.get("K3_CUDA_T1_FAST"))


def _parse_t1_scratch(value: str | None) -> bool:
    """Parse opt-in call-scoped scratch reuse for the exact T=1 path."""
    selected = "0" if value is None else str(value).strip()
    if selected not in {"0", "1"}:
        raise ValueError("K3_CUDA_T1_SCRATCH must be 0 or 1")
    return selected == "1"


T1_SCRATCH = _parse_t1_scratch(os.environ.get("K3_CUDA_T1_SCRATCH"))


def _parse_t1_record_once(value: str | None) -> bool:
    """Parse opt-in lifetime recording dedup for the exact T=1 path."""
    selected = "0" if value is None else str(value).strip()
    if selected not in {"0", "1"}:
        raise ValueError("K3_CUDA_T1_RECORD_ONCE must be 0 or 1")
    return selected == "1"


T1_RECORD_ONCE = _parse_t1_record_once(
    os.environ.get("K3_CUDA_T1_RECORD_ONCE")
)


def _parse_cache_trim(value: str | None) -> bool:
    """Parse the opt-in allocator trim before the expert-cache budget."""
    selected = "0" if value is None else str(value).strip()
    if selected not in {"0", "1"}:
        raise ValueError("K3_CUDA_CACHE_TRIM must be 0 or 1")
    return selected == "1"


CACHE_TRIM = _parse_cache_trim(os.environ.get("K3_CUDA_CACHE_TRIM"))


def _parse_cache_policy(value: str | None) -> str:
    """Select exact-safe expert residency admission; LRU remains default."""
    selected = "layer_lru" if value is None else str(value).strip().lower()
    if selected not in {"layer_lru", "layer_tinylfu"}:
        raise ValueError(
            "K3_CUDA_CACHE_POLICY must be layer_lru or layer_tinylfu"
        )
    return selected


CACHE_POLICY = _parse_cache_policy(os.environ.get("K3_CUDA_CACHE_POLICY"))


def _parse_upload_profile(value: str | None) -> bool:
    """Parse opt-in miss/upload instrumentation without changing defaults."""
    selected = "0" if value is None else str(value).strip()
    if selected not in {"0", "1"}:
        raise ValueError("K3_CUDA_UPLOAD_PROFILE must be 0 or 1")
    return selected == "1"


UPLOAD_PROFILE = _parse_upload_profile(
    os.environ.get("K3_CUDA_UPLOAD_PROFILE")
)


def _parse_stage_slots(value: str | None) -> int:
    """Parse the exact-safe pinned expert staging depth."""
    selected = "1" if value is None else str(value).strip()
    if selected not in {"1", "2"}:
        raise ValueError("K3_CUDA_STAGE_SLOTS must be 1 or 2")
    return int(selected)


STAGE_SLOTS = _parse_stage_slots(os.environ.get("K3_CUDA_STAGE_SLOTS"))


def _parse_upload_stream(value: str | None) -> bool:
    """Parse opt-in independent CUDA H2D stream usage."""
    selected = "0" if value is None else str(value).strip()
    if selected not in {"0", "1"}:
        raise ValueError("K3_CUDA_UPLOAD_STREAM must be 0 or 1")
    return selected == "1"


UPLOAD_STREAM = _parse_upload_stream(os.environ.get("K3_CUDA_UPLOAD_STREAM"))


def _parse_uma_direct_view(value: str | None) -> bool:
    """Parse opt-in mapped-host transient prefill misses."""
    selected = "0" if value is None else str(value).strip()
    if selected not in {"0", "1"}:
        raise ValueError("K3_CUDA_UMA_DIRECT_VIEW must be 0 or 1")
    return selected == "1"


UMA_DIRECT_VIEW = _parse_uma_direct_view(
    os.environ.get("K3_CUDA_UMA_DIRECT_VIEW")
)


def _parse_uma_slots(value: str | None) -> int:
    selected = "16" if value is None else str(value).strip()
    try:
        slots = int(selected)
    except ValueError as exc:
        raise ValueError("K3_CUDA_UMA_SLOTS must be an integer") from exc
    if slots < 1 or slots > 32:
        raise ValueError("K3_CUDA_UMA_SLOTS must be between 1 and 32")
    return slots


UMA_SLOTS = _parse_uma_slots(os.environ.get("K3_CUDA_UMA_SLOTS"))
UMA_HOSTMAP_LIB = os.environ.get("K3_CUDA_HOSTMAP_LIB")


def _parse_int8_gemv_warps(value: str | None) -> int:
    """Select reference CTA or one-row-per-warp packed-int8 kernels."""
    selected = "1" if value is None else str(value).strip()
    if selected not in {"1", "4", "8"}:
        raise ValueError("K3_CUDA_INT8_GEMV_WARPS must be 1, 4, or 8")
    return int(selected)


INT8_GEMV_WARPS = _parse_int8_gemv_warps(
    os.environ.get("K3_CUDA_INT8_GEMV_WARPS")
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIBRARY_PATH = os.environ.get(
    "K3_CUDA_MOE_LIB", os.path.join(_HERE, "libcudamoe.so")
)
_DEFAULT_MODEL_KEY = ("deltafin-default-model",)
_REQUIRED_SYMBOLS = (
    "k3_cuda_moe_abi_version",
    "k3_cuda_moe_shapes",
    "k3_cuda_moe_available",
    "k3_cuda_moe_launch",
    "k3_cuda_mxfp4_gemv",
    "k3_cuda_int8_dequant",
    "k3_cuda_last_error",
)
# Optional to routed-MoE activation inside ABI v2, so a head capability failure
# cannot poison MoE. Official v2 artifacts still require this export during
# build validation; accepting a malformed/experimental v2 library here keeps
# the two runtime capability states independent.
_INT8_GEMV_SYMBOLS = {
    1: "k3_cuda_int8_gemv",
    4: "k3_cuda_int8_gemv_warp4",
    8: "k3_cuda_int8_gemv_warp8",
}
_INT8_GEMV_SYMBOL = _INT8_GEMV_SYMBOLS[INT8_GEMV_WARPS]

_OFF = {"0", "off", "false", "no"}
_AUTO = {"", "auto"}
_BYTE_SUFFIXES = {
    "b": 1,
    "k": 1 << 10,
    "kb": 1 << 10,
    "kib": 1 << 10,
    "m": 1 << 20,
    "mb": 1 << 20,
    "mib": 1 << 20,
    "g": 1 << 30,
    "gb": 1 << 30,
    "gib": 1 << 30,
}


class CudaMoeError(RuntimeError):
    """A CUDA MoE capability, ABI, launch, or lifetime check failed."""


def _stable_digest_identity(value) -> bytes:
    """Encode common hashable model namespaces without Python hash salt."""
    if value is None:
        return b"n;"
    if isinstance(value, bool):
        return b"b1;" if value else b"b0;"
    if isinstance(value, int):
        return f"i{value};".encode("ascii")
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        return f"s{len(encoded)}:".encode("ascii") + encoded + b";"
    if isinstance(value, bytes):
        return f"y{len(value)}:".encode("ascii") + value + b";"
    if isinstance(value, tuple):
        return b"t[" + b"".join(
            _stable_digest_identity(item) for item in value
        ) + b"]"
    type_name = (
        f"{type(value).__module__}.{type(value).__qualname__}"
    ).encode("utf-8")
    representation = repr(value).encode("utf-8", errors="backslashreplace")
    return (
        f"o{len(type_name)}:".encode("ascii") + type_name
        + f"/{len(representation)}:".encode("ascii") + representation + b";"
    )


@dataclass
class _CacheEntry:
    key: tuple[Hashable, int, int, int]
    value: Any


@dataclass
class _ResidentExpert:
    """Immutable device span plus the event that makes its bytes visible."""

    tensor: Any
    ready_event: Any
    upload_stream_event: bool = False


class _LayerStratifiedCache:
    """Fixed per-layer quotas with LRU only inside one layer's allocation.

    Dividing capacity at construction makes admission independent of traversal
    order.  When capacity is smaller than the layer count, a fixed permutation
    selects a stable spread of layers; unselected layers simply do not cache.
    """

    def __init__(
        self,
        capacity: int,
        layer_strata: int = DEFAULT_LAYER_STRATA,
        policy: str = "layer_lru",
    ):
        if capacity < 0:
            raise ValueError("cache capacity cannot be negative")
        if layer_strata <= 0:
            raise ValueError("layer_strata must be positive")
        self.capacity = int(capacity)
        self.layer_strata = int(layer_strata)
        self.policy = _parse_cache_policy(policy)
        self._layers: dict[
            int, collections.OrderedDict[tuple[Hashable, int, int, int], _CacheEntry]
        ] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.rejections = 0
        self._frequency: collections.Counter = collections.Counter()

    def _slot(self, layer_index: int) -> int:
        return int(layer_index) % self.layer_strata

    def quota(self, layer_index: int) -> int:
        base, remainder = divmod(self.capacity, self.layer_strata)
        slot = self._slot(layer_index)
        # 53 is coprime to 92, the default stratum count.  For a caller-selected
        # count where it is not coprime, the expression is still deterministic;
        # the rank fallback keeps the quota sum exact.
        if self.layer_strata == DEFAULT_LAYER_STRATA:
            rank = (slot * 53 + 17) % self.layer_strata
        else:
            rank = slot
        return base + int(rank < remainder)

    def peek(self, key: tuple[Hashable, int, int, int]) -> Any | None:
        layer = self._layers.get(self._slot(key[2]))
        entry = None if layer is None else layer.get(key)
        return None if entry is None else entry.value

    def get(self, key: tuple[Hashable, int, int, int]) -> Any | None:
        self._frequency[key] += 1
        layer = self._layers.get(self._slot(key[2]))
        entry = None if layer is None else layer.get(key)
        if entry is None:
            self.misses += 1
            return None
        layer.move_to_end(key)
        self.hits += 1
        return entry.value

    def put(
        self, key: tuple[Hashable, int, int, int], value: Any
    ) -> tuple[bool, Any | None]:
        quota = self.quota(key[2])
        if quota == 0:
            self.rejections += 1
            return False, None
        slot = self._slot(key[2])
        layer = self._layers.setdefault(slot, collections.OrderedDict())
        old = layer.pop(key, None)
        evicted = None if old is None else old.value
        if old is None and len(layer) >= quota:
            if self.policy == "layer_tinylfu":
                victim_key = next(iter(layer))
                if self._frequency[key] <= self._frequency[victim_key]:
                    self.rejections += 1
                    return False, None
            _, victim = layer.popitem(last=False)
            evicted = victim.value
            self.evictions += 1
        layer[key] = _CacheEntry(key, value)
        return True, evicted

    def clear(self) -> None:
        self._layers.clear()
        self._frequency.clear()

    def __len__(self) -> int:
        return sum(len(layer) for layer in self._layers.values())

    def layer_counts(self) -> dict[int, int]:
        return {
            slot: len(layer)
            for slot, layer in self._layers.items()
            if layer
        }

    def lru_digest(self) -> str:
        """Stable digest of every stratum's oldest-to-newest identity order."""
        digest = hashlib.sha256()
        digest.update(
            f"k3-cache-v2|{self.capacity}|{self.layer_strata}|"
            f"{self.policy}".encode("ascii")
        )
        for slot in sorted(self._layers):
            layer = self._layers[slot]
            digest.update(f"|s{slot}:".encode("ascii"))
            for model, device, layer_index, expert in layer:
                digest.update(_stable_digest_identity(model))
                digest.update(
                    f"@{device}/{layer_index}/{expert};".encode("ascii")
                )
        return digest.hexdigest()


class _PinnedStage:
    """One reusable pinned expert span, fenced before every CPU overwrite."""

    def __init__(self) -> None:
        self.tensor = None
        self.numpy = None
        self.pending = None
        self.pending_timing_start = None
        self.reuse_waits = 0
        self.reuse_wait_ns = 0
        self.h2d_device_ns = 0
        self.h2d_device_samples = 0
        self.h2d_timing_errors = 0

    def prepare(self) -> tuple[Any, np.ndarray]:
        if self.pending is not None:
            # Host writes cannot be ordered with stream.wait_event: the CPU must
            # wait until the prior DMA has stopped reading this pinned storage.
            wait_started = time.perf_counter_ns()
            self.pending.synchronize()
            self.reuse_wait_ns += time.perf_counter_ns() - wait_started
            self.reuse_waits += 1
            if self.pending_timing_start is not None:
                try:
                    elapsed_ms = self.pending_timing_start.elapsed_time(
                        self.pending
                    )
                    self.h2d_device_ns += int(round(elapsed_ms * 1_000_000))
                    self.h2d_device_samples += 1
                except Exception:
                    # Profiling must never weaken upload correctness. The copy
                    # was already synchronized; only this diagnostic sample is
                    # discarded.
                    self.h2d_timing_errors += 1
            self.pending = None
            self.pending_timing_start = None
        if self.tensor is None:
            self.tensor = torch.empty(
                EXPERT_SPAN, dtype=torch.uint8, pin_memory=True
            )
            if not bool(self.tensor.is_pinned()):
                raise CudaMoeError("CUDA expert staging allocation is not pinned")
            self.numpy = self.tensor.numpy()
        return self.tensor, self.numpy

    def begin_copy_timing(self, stream):
        if not UPLOAD_PROFILE:
            return None
        event = torch.cuda.Event(
            enable_timing=True, blocking=False, interprocess=False
        )
        event.record(stream)
        return event

    def copied_on(self, stream, *, timing_start=None):
        event = torch.cuda.Event(
            enable_timing=timing_start is not None,
            blocking=False,
            interprocess=False,
        )
        event.record(stream)
        self.pending = event
        self.pending_timing_start = timing_start
        return event


class _HostMapRuntime:
    """Minimal fail-closed binding for the isolated host-map ABI."""

    ABI = 1
    CUDA_DEVICE_MAP_HOST = 0x08

    def __init__(self, path: str, device_index: int) -> None:
        resolved = Path(path).expanduser().resolve(strict=True)
        self.path = str(resolved)
        self.lib = ctypes.CDLL(self.path, mode=ctypes.RTLD_LOCAL)
        required = (
            "k3_cuda_hostmap_abi_version",
            "k3_cuda_hostmap_capabilities",
            "k3_cuda_hostmap_alloc",
            "k3_cuda_hostmap_free",
            "k3_cuda_hostmap_last_error",
        )
        missing = [name for name in required if not hasattr(self.lib, name)]
        if missing:
            raise CudaMoeError(
                "host-map library missing " + ", ".join(missing)
            )
        self.lib.k3_cuda_hostmap_abi_version.argtypes = []
        self.lib.k3_cuda_hostmap_abi_version.restype = ctypes.c_uint32
        self.lib.k3_cuda_hostmap_capabilities.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint),
        ]
        self.lib.k3_cuda_hostmap_capabilities.restype = ctypes.c_int
        self.lib.k3_cuda_hostmap_alloc.argtypes = [
            ctypes.c_int, ctypes.c_int64, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.k3_cuda_hostmap_alloc.restype = ctypes.c_int
        self.lib.k3_cuda_hostmap_free.argtypes = [ctypes.c_void_p]
        self.lib.k3_cuda_hostmap_free.restype = ctypes.c_int
        self.lib.k3_cuda_hostmap_last_error.argtypes = []
        self.lib.k3_cuda_hostmap_last_error.restype = ctypes.c_char_p
        abi = int(self.lib.k3_cuda_hostmap_abi_version())
        if abi != self.ABI:
            raise CudaMoeError(f"host-map ABI {abi}, expected {self.ABI}")
        values = [ctypes.c_int() for _ in range(5)]
        flags = ctypes.c_uint()
        status = int(self.lib.k3_cuda_hostmap_capabilities(
            int(device_index),
            *[ctypes.byref(value) for value in values],
            ctypes.byref(flags),
        ))
        if status != 0:
            raise CudaMoeError(self.last_error())
        self.capabilities = {
            "can_map": values[0].value,
            "host_register_supported": values[1].value,
            "can_use_host_pointer": values[2].value,
            "pageable_uses_host_page_tables": values[3].value,
            "integrated": values[4].value,
            "device_flags": flags.value,
        }
        if self.capabilities["can_map"] != 1:
            raise CudaMoeError("CUDA device cannot map host memory")
        if not (self.capabilities["device_flags"] & self.CUDA_DEVICE_MAP_HOST):
            raise CudaMoeError("CUDA context lacks cudaDeviceMapHost")
        if self.capabilities["integrated"] != 1:
            raise CudaMoeError("UMA direct-view requires an integrated GPU")
        self.device_index = int(device_index)

    def last_error(self) -> str:
        value = self.lib.k3_cuda_hostmap_last_error()
        if not value:
            return "unknown host-map error"
        return value.decode("utf-8", errors="replace")

    def allocate(self, nbytes: int) -> tuple[int, int]:
        host = ctypes.c_void_p()
        device = ctypes.c_void_p()
        status = int(self.lib.k3_cuda_hostmap_alloc(
            self.device_index,
            int(nbytes),
            0,
            ctypes.byref(host),
            ctypes.byref(device),
        ))
        if status != 0 or not host.value or not device.value:
            raise CudaMoeError(self.last_error())
        return int(host.value), int(device.value)

    def free(self, host_pointer: int) -> None:
        status = int(self.lib.k3_cuda_hostmap_free(
            ctypes.c_void_p(int(host_pointer))
        ))
        if status != 0:
            raise CudaMoeError(self.last_error())


class _MappedPointer:
    """Pointer-like owner accepted by the native launch bridge."""

    def __init__(self, owner, device_pointer: int) -> None:
        self.owner = owner
        self.device_pointer = int(device_pointer)

    def data_ptr(self) -> int:
        return self.device_pointer

    def record_stream(self, _stream) -> None:
        # cudaHostAllocMapped lifetime is governed by _MappedStage events.
        return None


class _MappedStage:
    """One mapped expert span; CPU overwrite waits for prior CUDA compute."""

    def __init__(self, hostmap: _HostMapRuntime) -> None:
        self.hostmap = hostmap
        self.host_pointer, device_pointer = hostmap.allocate(EXPERT_SPAN)
        c_array = (ctypes.c_uint8 * EXPERT_SPAN).from_address(
            self.host_pointer
        )
        self._c_array = c_array
        self.numpy = np.ctypeslib.as_array(c_array)
        self.pointer = _MappedPointer(self, device_pointer)
        self.pending = None
        self.reuse_waits = 0
        self.reuse_wait_ns = 0
        self.fence_records = 0

    def prepare(self, parts) -> _MappedPointer:
        if self.pending is not None:
            started = time.perf_counter_ns()
            self.pending.synchronize()
            self.reuse_wait_ns += time.perf_counter_ns() - started
            self.reuse_waits += 1
            self.pending = None
        for offset, nbytes, array in parts:
            np.copyto(
                self.numpy[offset:offset + nbytes],
                array.reshape(-1),
                casting="no",
            )
        return self.pointer

    def fenced_on(self, stream) -> None:
        event = torch.cuda.Event(
            enable_timing=False, blocking=False, interprocess=False
        )
        event.record(stream)
        self.pending = event
        self.fence_records += 1

    def close(self) -> None:
        if self.pending is not None:
            self.pending.synchronize()
            self.pending = None
        if self.host_pointer:
            self.hostmap.free(self.host_pointer)
            self.host_pointer = 0
        self.numpy = None
        self._c_array = None


class _DeviceState:
    def __init__(
        self,
        index: int,
        *,
        layer_strata: int,
    ) -> None:
        self.index = index
        self.free_bytes = 0
        self.total_bytes = 0
        self.reserve_bytes = 0
        self.capacity = 0
        self.requested_capacity: int | None = None
        self.capacity_before_trim = 0
        self.cache_trim_requested = False
        self.cache_trim_status = "pending"
        self.cache_trim_error: str | None = None
        self.cache_trim_elapsed_ns = 0
        self.free_bytes_before_trim = 0
        self.free_bytes_after_trim = 0
        self.allocated_bytes_before_trim: int | None = None
        self.allocated_bytes_after_trim: int | None = None
        self.reserved_bytes_before_trim: int | None = None
        self.reserved_bytes_after_trim: int | None = None
        self.layer_strata = int(layer_strata)
        self.budget_ready = False
        self.cache = _LayerStratifiedCache(
            0, layer_strata, policy=CACHE_POLICY
        )
        self.stages = [_PinnedStage() for _ in range(STAGE_SLOTS)]
        self.stage_cursor = 0
        self.upload_stream = None
        self.uma_hostmap = None
        self.uma_stages = []
        self.uma_stage_cursor = 0
        self.uma_direct_calls = 0
        self.uma_direct_bytes = 0
        self.uma_direct_launches = 0
        self.uma_direct_h2d_bytes = 0
        self.uma_direct_fallbacks = 0
        self.uma_direct_failures = 0
        self.uma_direct_reason = None
        self.lock = threading.RLock()
        self.checked = False
        self.enabled = False
        self.reason: str | None = None
        self.uploads = 0
        self.calls = 0
        self.routes = 0
        self.t1_fast_calls = 0
        self.t1_scratch_calls = 0
        self.t1_record_once_calls = 0
        self.generic_calls = 0
        self.upload_profile_calls = 0
        self.upload_validate_ns = 0
        self.upload_stage_prepare_ns = 0
        self.upload_pack_ns = 0
        self.upload_device_alloc_ns = 0
        self.upload_h2d_enqueue_ns = 0
        self.upload_host_total_ns = 0
        self.upload_events = 0
        self.upload_waits = 0
        self.sync_fallbacks = 0
        self.grouped_calls = 0
        self.grouped_hits = 0
        self.grouped_misses = 0
        self.grouped_groups = 0
        self.grouped_experts = 0
        self.grouped_hits_first = 0
        self.grouped_failclosed = 0
        self.grouped_plan_mismatches = 0
        self.grouped_slot_mismatches = 0
        self.prefill_grouped_calls = 0
        self.prefill_grouped_tokens = 0
        self.prefill_grouped_unique_experts = 0
        self.prefill_grouped_hits = 0
        self.prefill_grouped_misses = 0
        self.prefill_grouped_groups = 0
        self.prefill_grouped_experts = 0
        self.prefill_grouped_failclosed = 0
        self.prefill_grouped_layers = {}
        self.direct_uploads = 0
        self.direct_upload_bytes = 0
        self.direct_fallbacks = 0
        self.direct_releases = 0
        self.direct_release_failures = 0
        self.direct_errors = 0
        self.direct_last_fallback_reason: str | None = None
        self.direct_last_error: str | None = None
        self.int8_gemv_calls = 0
        self.int8_gemv_tokens = 0
        self.int8_gemv_weight_bytes = 0
        self.int8_gemv_checked = False
        self.int8_gemv_enabled = False
        self.int8_gemv_reason: str | None = None
        self.int8_gemv_self_test: dict[str, Any] | None = None
        self.self_test: dict[str, Any] | None = None

    @property
    def stage(self):
        """Compatibility alias for tests and single-stage instrumentation."""
        return self.stages[0]

    @stage.setter
    def stage(self, value) -> None:
        self.stages[0] = value


_lib = None
_load_error: str | None = None
_load_lock = threading.Lock()
_states: dict[int, _DeviceState] = {}
_states_lock = threading.Lock()


def _last_error(lib) -> str:
    try:
        value = lib.k3_cuda_last_error()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)
    except Exception:
        return "native library supplied no error detail"


def _bind_and_handshake(lib) -> None:
    missing = [name for name in _REQUIRED_SYMBOLS if not hasattr(lib, name)]
    if missing:
        raise CudaMoeError(
            "incompatible CUDA MoE library; missing " + ", ".join(missing)
        )

    lib.k3_cuda_moe_abi_version.argtypes = []
    lib.k3_cuda_moe_abi_version.restype = ctypes.c_uint32
    lib.k3_cuda_moe_shapes.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.k3_cuda_moe_shapes.restype = None
    lib.k3_cuda_moe_available.argtypes = [ctypes.c_int]
    lib.k3_cuda_moe_available.restype = ctypes.c_int
    lib.k3_cuda_moe_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.k3_cuda_moe_launch.restype = ctypes.c_int
    lib.k3_cuda_mxfp4_gemv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.k3_cuda_mxfp4_gemv.restype = ctypes.c_int
    lib.k3_cuda_int8_dequant.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.k3_cuda_int8_dequant.restype = ctypes.c_int
    # Packed-int8 GEMV is an additive capability.  Bind it when present, but
    # never reject an otherwise healthy CUDA MoE library solely because this
    # optional head path is unavailable.
    for symbol in _INT8_GEMV_SYMBOLS.values():
        if not hasattr(lib, symbol):
            continue
        function = getattr(lib, symbol)
        function.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        function.restype = ctypes.c_int
    lib.k3_cuda_last_error.argtypes = []
    lib.k3_cuda_last_error.restype = ctypes.c_char_p

    observed_abi = int(lib.k3_cuda_moe_abi_version())
    if observed_abi != ABI_VERSION:
        raise CudaMoeError(
            f"CUDA MoE ABI mismatch: found {observed_abi}, need {ABI_VERSION}"
        )
    hidden, intermediate = ctypes.c_int(), ctypes.c_int()
    span, layout = ctypes.c_int64(), ctypes.c_uint32()
    lib.k3_cuda_moe_shapes(
        ctypes.byref(hidden),
        ctypes.byref(intermediate),
        ctypes.byref(span),
        ctypes.byref(layout),
    )
    observed = (hidden.value, intermediate.value, span.value, layout.value)
    expected = (HIDDEN, INTERMEDIATE, EXPERT_SPAN, POINTER_LAYOUT)
    if observed != expected:
        raise CudaMoeError(
            f"CUDA MoE shape/layout mismatch: found {observed}, need {expected}"
        )


def _load():
    global _lib, _load_error
    if _lib is not None or _load_error is not None:
        return _lib
    with _load_lock:
        if _lib is not None or _load_error is not None:
            return _lib
        if not sys.platform.startswith("linux"):
            _load_error = "CUDA MoE native library is supported on Linux only"
            return None
        if not os.path.isfile(_LIBRARY_PATH):
            _load_error = (
                f"CUDA MoE library not found: {_LIBRARY_PATH}; "
                "run this checkout's tools/build_native.py on a CUDA Linux host"
            )
            return None
        try:
            candidate = ctypes.CDLL(_LIBRARY_PATH)
            _bind_and_handshake(candidate)
        except Exception as exc:
            _load_error = f"{type(exc).__name__}: {exc}"
            return None
        _lib = candidate
        return _lib


def _native_check(lib, status: int, operation: str) -> None:
    if int(status) != 0:
        raise CudaMoeError(
            f"{operation} failed with status {int(status)}: {_last_error(lib)}"
        )


def _canonical_cuda_device(device) -> tuple[Any, int]:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"CUDA MoE requires a CUDA device, got {dev}")
    version = getattr(torch, "version", None)
    if getattr(version, "hip", None):
        raise CudaMoeError(
            "CUDA MoE uses libcudart and cannot accept ROCm/HIP pointers"
        )
    if not getattr(version, "cuda", None):
        raise CudaMoeError(
            "this PyTorch build has no CUDA runtime (torch.version.cuda is unset)"
        )
    if not torch.cuda.is_available():
        raise CudaMoeError("PyTorch reports CUDA unavailable")
    count = int(torch.cuda.device_count())
    index = torch.cuda.current_device() if dev.index is None else int(dev.index)
    if index < 0 or index >= count:
        raise ValueError(
            f"CUDA device {index} is outside {count} visible device(s)"
        )
    return torch.device("cuda", index), index


def _parse_bytes(value: str, *, name: str) -> int:
    text = value.strip().lower()
    if not text:
        raise ValueError(f"{name} cannot be empty")
    split = len(text)
    while split > 0 and text[split - 1].isalpha():
        split -= 1
    number, suffix = text[:split], text[split:]
    if suffix not in _BYTE_SUFFIXES:
        raise ValueError(
            f"{name} has unknown suffix {suffix!r}; use B, KiB, MiB, or GiB"
        )
    try:
        parsed = float(number)
    except ValueError as exc:
        raise ValueError(f"{name} must be a byte count") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return int(parsed * _BYTE_SUFFIXES[suffix])


def _cache_budget(
    free_bytes: int,
    total_bytes: int,
    *,
    cache_value: str | None = None,
    reserve_value: str | None = None,
) -> tuple[int, int]:
    """Return ``(capacity, reserve_bytes)`` clamped to current free VRAM."""
    free_bytes = max(0, int(free_bytes))
    total_bytes = max(0, int(total_bytes))
    reserve_text = (
        os.environ.get("K3_CUDA_EXPERT_CACHE_RESERVE", "auto")
        if reserve_value is None
        else str(reserve_value)
    ).strip().lower()
    if reserve_text in _AUTO:
        reserve = max(2 << 30, int(free_bytes * 0.20))
    elif reserve_text.endswith("%"):
        try:
            percent = float(reserve_text[:-1])
        except ValueError as exc:
            raise ValueError(
                "K3_CUDA_EXPERT_CACHE_RESERVE percent is invalid"
            ) from exc
        if not math.isfinite(percent) or not 0 <= percent <= 100:
            raise ValueError(
                "K3_CUDA_EXPERT_CACHE_RESERVE percent must be in [0,100]"
            )
        reserve = int(free_bytes * percent / 100.0)
    else:
        reserve = _parse_bytes(
            reserve_text, name="K3_CUDA_EXPERT_CACHE_RESERVE"
        )
    safe_capacity = max(0, free_bytes - reserve) // EXPERT_SPAN

    requested = _cache_request(cache_value)
    if requested is None:
        requested = safe_capacity
    return min(requested, safe_capacity), reserve


def _cache_request(cache_value: str | None = None) -> int | None:
    """Return an explicit expert count, or ``None`` for automatic sizing."""
    cache_text = (
        os.environ.get("K3_CUDA_EXPERT_CACHE", "auto")
        if cache_value is None
        else str(cache_value)
    ).strip().lower()
    if cache_text in _AUTO:
        return None
    try:
        requested = int(cache_text)
    except ValueError as exc:
        raise ValueError(
            "K3_CUDA_EXPERT_CACHE must be auto or a non-negative integer"
        ) from exc
    if requested < 0:
        raise ValueError(
            "K3_CUDA_EXPERT_CACHE must be auto or a non-negative integer"
        )
    return requested


def _allocator_snapshot(index: int) -> tuple[int | None, int | None]:
    """Best-effort allocated/reserved counters; never alter budgeting safety."""
    try:
        allocated = int(torch.cuda.memory_allocated(index))
    except Exception:
        allocated = None
    try:
        reserved = int(torch.cuda.memory_reserved(index))
    except Exception:
        reserved = None
    return allocated, reserved


def _new_state(index: int) -> _DeviceState:
    strata_text = os.environ.get(
        "K3_CUDA_EXPERT_CACHE_LAYERS", str(DEFAULT_LAYER_STRATA)
    )
    try:
        strata = int(strata_text)
    except ValueError as exc:
        raise ValueError(
            "K3_CUDA_EXPERT_CACHE_LAYERS must be a positive integer"
        ) from exc
    if strata <= 0:
        raise ValueError(
            "K3_CUDA_EXPERT_CACHE_LAYERS must be a positive integer"
        )
    return _DeviceState(
        index,
        layer_strata=strata,
    )


def _ensure_cache_budget(state: _DeviceState, device) -> None:
    """Snapshot free VRAM at first routing use, after model qualification/load."""
    with state.lock:
        if state.budget_ready:
            return
        with torch.cuda.device(device):
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(state.index)
            except TypeError:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
            requested = _cache_request()
            capacity, reserve = _cache_budget(free_bytes, total_bytes)
            capacity_before_trim = int(capacity)
            free_before_trim = int(free_bytes)
            free_after_trim = int(free_bytes)
            allocated_before = None
            allocated_after = None
            reserved_before = None
            reserved_after = None
            trim_status = "disabled"
            trim_error = None
            trim_elapsed_ns = 0

            if CACHE_TRIM:
                if requested is None:
                    trim_status = "auto_requires_explicit"
                elif requested <= capacity_before_trim:
                    trim_status = "not_needed"
                else:
                    allocated_before, reserved_before = _allocator_snapshot(
                        state.index
                    )
                    trim_started = time.monotonic_ns()
                    try:
                        # Only unoccupied allocator blocks are released. Live
                        # model tensors remain owned by PyTorch, and no explicit
                        # device-wide synchronize is introduced here.
                        torch.cuda.empty_cache()
                        try:
                            free_bytes, total_bytes = torch.cuda.mem_get_info(
                                state.index
                            )
                        except TypeError:
                            free_bytes, total_bytes = torch.cuda.mem_get_info()
                        free_after_trim = int(free_bytes)
                        allocated_after, reserved_after = _allocator_snapshot(
                            state.index
                        )
                        capacity, reserve = _cache_budget(
                            free_bytes, total_bytes
                        )
                        released_free = free_after_trim > free_before_trim
                        released_reserved = (
                            reserved_before is not None
                            and reserved_after is not None
                            and reserved_after < reserved_before
                        )
                        trim_status = (
                            "released"
                            if released_free or released_reserved
                            else "no_release"
                        )
                    except Exception as exc:
                        trim_status = "error"
                        trim_error = f"{type(exc).__name__}: {exc}"
                        free_bytes = free_before_trim
                        free_after_trim = free_before_trim
                        capacity = capacity_before_trim
                    finally:
                        trim_elapsed_ns = time.monotonic_ns() - trim_started
        state.free_bytes = int(free_bytes)
        state.total_bytes = int(total_bytes)
        state.reserve_bytes = int(reserve)
        state.capacity = int(capacity)
        state.requested_capacity = requested
        state.capacity_before_trim = capacity_before_trim
        state.cache_trim_requested = bool(CACHE_TRIM)
        state.cache_trim_status = trim_status
        state.cache_trim_error = trim_error
        state.cache_trim_elapsed_ns = int(trim_elapsed_ns)
        state.free_bytes_before_trim = free_before_trim
        state.free_bytes_after_trim = free_after_trim
        state.allocated_bytes_before_trim = allocated_before
        state.allocated_bytes_after_trim = allocated_after
        state.reserved_bytes_before_trim = reserved_before
        state.reserved_bytes_after_trim = reserved_after
        state.cache = _LayerStratifiedCache(
            capacity, state.layer_strata, policy=CACHE_POLICY
        )
        state.budget_ready = True


def _state_for(index: int) -> _DeviceState:
    state = _states.get(index)
    if state is not None:
        return state
    with _states_lock:
        state = _states.get(index)
        if state is None:
            state = _new_state(index)
            _states[index] = state
    return state


def _ptr(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _stream_ptr(stream) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(stream.cuda_stream))


def _record(stream, *tensors) -> None:
    for tensor in tensors:
        if tensor is not None:
            tensor.record_stream(stream)


def _next_stage(state: _DeviceState) -> _PinnedStage:
    """Round-robin staging without changing expert/cache ordering."""
    stage = state.stages[state.stage_cursor]
    state.stage_cursor = (state.stage_cursor + 1) % len(state.stages)
    return stage


def _next_uma_stage(state: _DeviceState) -> _MappedStage:
    """Lazily allocate bounded mapped slots; explicit mode never falls back."""
    if not UMA_HOSTMAP_LIB:
        raise CudaMoeError(
            "K3_CUDA_HOSTMAP_LIB is required when "
            "K3_CUDA_UMA_DIRECT_VIEW=1"
        )
    if state.uma_hostmap is None:
        state.uma_hostmap = _HostMapRuntime(UMA_HOSTMAP_LIB, state.index)
        state.uma_direct_reason = "active"
    if len(state.uma_stages) < UMA_SLOTS:
        stage = _MappedStage(state.uma_hostmap)
        state.uma_stages.append(stage)
        state.uma_stage_cursor = len(state.uma_stages) % UMA_SLOTS
        return stage
    stage = state.uma_stages[state.uma_stage_cursor]
    state.uma_stage_cursor = (state.uma_stage_cursor + 1) % len(
        state.uma_stages
    )
    return stage


def _upload_uma_mapped_expert(state: _DeviceState, raw):
    """Pack one transient miss into mapped host RAM; enqueue no H2D."""
    parts = _validated_raw_parts(raw)
    stage = _next_uma_stage(state)
    try:
        pointer = stage.prepare(parts)
    except BaseException as exc:
        state.uma_direct_failures += 1
        state.uma_direct_reason = f"{type(exc).__name__}: {exc}"
        raise CudaMoeError(
            "CUDA UMA direct-view stage preparation failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    state.uma_direct_calls += 1
    state.uma_direct_bytes += EXPERT_SPAN
    return _ResidentExpert(pointer, None, False), stage


def _upload_copy_stream(state: _DeviceState, device, compute_stream):
    """Return copy stream and whether it is independent from compute."""
    if not UPLOAD_STREAM:
        return compute_stream, False
    if state.upload_stream is None:
        state.upload_stream = torch.cuda.Stream(device=device)
    return state.upload_stream, True


def _allocate_expert_span(device, copy_stream, independent: bool):
    if independent:
        with torch.cuda.stream(copy_stream):
            return torch.empty(
                EXPERT_SPAN, dtype=torch.uint8, device=device
            )
    return torch.empty(EXPERT_SPAN, dtype=torch.uint8, device=device)


def _copy_expert_span(device_span, source, copy_stream, independent: bool):
    if independent:
        with torch.cuda.stream(copy_stream):
            return device_span.copy_(source, non_blocking=True)
    return device_span.copy_(source, non_blocking=True)


def _mxfp4_reference(packed: np.ndarray, scales: np.ndarray, x: np.ndarray):
    values = np.array(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6,
         -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=np.float32,
    )
    rows, half = packed.shape
    cols = half * 2
    codes = np.empty((rows, cols), dtype=np.uint8)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    weights = values[codes]
    factors = np.exp2(scales.astype(np.int32) - 127).astype(np.float32)
    weights *= np.repeat(factors, 32, axis=1)
    return x @ weights.T


def _self_test(lib, device, index: int) -> dict[str, Any]:
    """Exercise generic GEMV and flattened int8 dequant twice on one device."""
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        # Across the two rows, every E2M1 nibble code 0x0..0xf appears.
        packed_np = np.array(
            [
                [0x10, 0x32, 0x54, 0x76] * 4,
                [0x98, 0xBA, 0xDC, 0xFE] * 4,
            ],
            dtype=np.uint8,
        )
        scale_np = np.array([[127], [126]], dtype=np.uint8)
        x_np = np.stack(
            (
                np.arange(32, dtype=np.float32) / np.float32(32),
                (np.arange(32, dtype=np.float32) - 15) / np.float32(17),
            )
        )
        expected = torch.from_numpy(
            _mxfp4_reference(packed_np, scale_np, x_np)
        )
        packed = torch.from_numpy(packed_np).to(device)
        scales = torch.from_numpy(scale_np).to(device)
        x = torch.from_numpy(x_np).to(device)
        first = torch.empty((2, 2), dtype=torch.float32, device=device)
        second = torch.empty_like(first)
        for output in (first, second):
            status = lib.k3_cuda_mxfp4_gemv(
                _ptr(packed),
                _ptr(scales),
                _ptr(x),
                _ptr(output),
                2,
                32,
                2,
                _stream_ptr(stream),
            )
            _native_check(lib, status, "CUDA MXFP4 known-answer test")
            _record(stream, packed, scales, x, output)

        q = torch.tensor(
            [[-7, -1, 0, 4, 9], [3, -5, 12, 1, -2], [8, 7, -4, 2, 1]],
            dtype=torch.int8,
            device=device,
        )
        sc = torch.tensor(
            [0.5, 0.25, 2.0], dtype=torch.float16, device=device
        )
        dq_first = torch.empty((3, 5), dtype=torch.float32, device=device)
        dq_second = torch.empty_like(dq_first)
        for output in (dq_first, dq_second):
            status = lib.k3_cuda_int8_dequant(
                _ptr(q),
                _ptr(sc),
                _ptr(output),
                output.numel(),
                output.shape[1],
                _stream_ptr(stream),
            )
            _native_check(lib, status, "CUDA int8 known-answer test")
            _record(stream, q, sc, output)

        # Exercise the complete fixed-shape expert entry point, including all
        # six span offsets and SiTU.  Only one weight in each matrix is nonzero,
        # so its analytical result is small despite using the real ABI shape.
        expert_np = np.zeros(EXPERT_SPAN, dtype=np.uint8)
        expert_np[0] = 0x02                         # w1[0,0] = 1
        expert_np[PACKED_BYTES] = 127               # w1 row0/group0 scale
        expert_np[PACKED_BYTES + SCALE_BYTES] = 0x02  # w2[0,0] = 1
        expert_np[2 * PACKED_BYTES + SCALE_BYTES] = 127
        expert_np[2 * (PACKED_BYTES + SCALE_BYTES)] = 0x04  # w3[0,0] = 2
        expert_np[3 * PACKED_BYTES + 2 * SCALE_BYTES] = 127
        expert = torch.from_numpy(expert_np).to(device)
        moe_x = torch.zeros((2, HIDDEN), dtype=torch.float32, device=device)
        moe_x[:, 0] = torch.tensor([1.0, -0.5], device=device)
        moe_outputs = []
        moe_scratches = []
        for _ in range(2):
            gate = torch.empty(
                (2, INTERMEDIATE), dtype=torch.float32, device=device
            )
            up = torch.empty_like(gate)
            output = torch.empty(
                (2, HIDDEN), dtype=torch.float32, device=device
            )
            status = lib.k3_cuda_moe_launch(
                _ptr(expert),
                _ptr(moe_x),
                2,
                _ptr(gate),
                _ptr(up),
                _ptr(output),
                _stream_ptr(stream),
            )
            _native_check(lib, status, "CUDA full-MoE known-answer test")
            _record(stream, expert, moe_x, gate, up, output)
            moe_outputs.append(output)
            moe_scratches.extend((gate, up))

        torch.cuda.synchronize(device)
        gemv_repeat = bool(torch.equal(first, second))
        gemv_error = float(
            (first.cpu() - expected).abs().max().item()
        )
        dq_expected = q.cpu().float() * sc.cpu().float().reshape(-1, 1)
        dq_repeat = bool(torch.equal(dq_first, dq_second))
        dq_exact = bool(torch.equal(dq_first.cpu(), dq_expected))
        moe_repeat = bool(torch.equal(moe_outputs[0], moe_outputs[1]))
        moe_expected = torch.zeros((2, HIDDEN), dtype=torch.float32)
        for row, activation in enumerate((1.0, -0.5)):
            gate_value = activation
            up_value = 2.0 * activation
            moe_expected[row, 0] = (
                4.0
                * math.tanh(gate_value / 4.0)
                / (1.0 + math.exp(-gate_value))
                * (25.0 * math.tanh(up_value / 25.0))
            )
        moe_error = float(
            (moe_outputs[0].cpu() - moe_expected).abs().max().item()
        )
        if not gemv_repeat or gemv_error > 2e-4:
            raise CudaMoeError(
                "CUDA MXFP4 known-answer test failed "
                f"(repeat={gemv_repeat}, max_abs={gemv_error:.3e})"
            )
        if not dq_repeat or not dq_exact:
            raise CudaMoeError(
                "CUDA int8 known-answer test failed "
                f"(repeat={dq_repeat}, exact={dq_exact})"
            )
        if not moe_repeat or moe_error > 2e-5:
            raise CudaMoeError(
                "CUDA full-MoE known-answer test failed "
                f"(repeat={moe_repeat}, max_abs={moe_error:.3e})"
            )
        return {
            "device": index,
            "gemv_repeat_exact": gemv_repeat,
            "gemv_max_abs": gemv_error,
            "int8_repeat_exact": dq_repeat,
            "int8_analytical_exact": dq_exact,
            "moe_repeat_exact": moe_repeat,
            "moe_max_abs": moe_error,
        }


def _int8_gemv_self_test(lib, device, index: int) -> dict[str, Any]:
    """Qualify packed-int8 GEMV without coupling failure to CUDA MoE."""
    if not hasattr(lib, _INT8_GEMV_SYMBOL):
        raise CudaMoeError(
            f"CUDA packed-int8 capability missing symbol {_INT8_GEMV_SYMBOL}"
        )
    native_gemv = getattr(lib, _INT8_GEMV_SYMBOL)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        qweight = torch.zeros((3, 32), dtype=torch.int8, device=device)
        qweight[:, :4] = torch.tensor(
            [[1, 2, 3, 4], [-4, 3, -2, 1], [127, -128, 64, -32]],
            dtype=torch.int8,
            device=device,
        )
        qweight[:, -4:] = torch.tensor(
            [[-1, 2, -3, 4], [4, -3, 2, -1], [-8, 16, -32, 64]],
            dtype=torch.int8,
            device=device,
        )
        scales = torch.tensor(
            [0.5, -0.25, 0.125], dtype=torch.float32, device=device
        )
        hidden = torch.zeros((2, 32), dtype=torch.float32, device=device)
        hidden[0, :4] = torch.tensor(
            [1.0, 2.0, 4.0, 8.0], device=device
        )
        hidden[0, -4:] = torch.tensor(
            [0.5, -1.0, 2.0, -4.0], device=device
        )
        hidden[1, :4] = torch.tensor(
            [-1.0, 0.5, -0.25, 0.125], device=device
        )
        hidden[1, -4:] = torch.tensor(
            [8.0, 4.0, 2.0, 1.0], device=device
        )
        outputs = []
        for _ in range(2):
            output = torch.empty((2, 3), dtype=torch.float32, device=device)
            status = native_gemv(
                _ptr(qweight),
                _ptr(scales),
                _ptr(hidden),
                _ptr(output),
                3,
                32,
                2,
                _stream_ptr(stream),
            )
            _native_check(
                lib, status, "CUDA packed-int8 GEMV known-answer test"
            )
            _record(stream, qweight, scales, hidden, output)
            outputs.append(output)
        torch.cuda.synchronize(device)
        expected = (
            hidden.cpu()
            @ (qweight.cpu().float() * scales.cpu().reshape(-1, 1)).T
        )
        repeat_exact = bool(torch.equal(outputs[0], outputs[1]))
        analytical_exact = bool(torch.equal(outputs[0].cpu(), expected))
        max_abs = float((outputs[0].cpu() - expected).abs().max().item())
        if not repeat_exact or not analytical_exact:
            raise CudaMoeError(
                "CUDA packed-int8 GEMV known-answer test failed "
                f"(repeat={repeat_exact}, exact={analytical_exact}, "
                f"max_abs={max_abs:.3e})"
            )
        return {
            "device": index,
            "symbol": _INT8_GEMV_SYMBOL,
            "variant": f"warp{INT8_GEMV_WARPS}",
            "warps": INT8_GEMV_WARPS,
            "repeat_exact": repeat_exact,
            "analytical_exact": analytical_exact,
            "max_abs": max_abs,
            "tokens": 2,
        }


def available(device) -> bool:
    """Return true only after ABI, shape, availability, and on-device KATs."""
    try:
        dev, index = _canonical_cuda_device(device)
        state = _state_for(index)
    except Exception:
        return False
    with state.lock:
        if state.checked:
            return state.enabled
        state.checked = True
        lib = _load()
        if lib is None:
            state.reason = _load_error or "CUDA MoE library did not load"
            return False
        try:
            with torch.cuda.device(dev):
                status = int(lib.k3_cuda_moe_available(index))
                if status != 1:
                    raise CudaMoeError(
                        "native CUDA device probe rejected the device "
                        f"(status {status}): {_last_error(lib)}"
                    )
                state.self_test = _self_test(lib, dev, index)
        except Exception as exc:
            state.reason = f"{type(exc).__name__}: {exc}"
            state.enabled = False
            state.cache.clear()
            return False
        state.enabled = True
        state.reason = None
        return True


def int8_gemv_available(device) -> bool:
    """Return packed-int8 capability state without poisoning CUDA MoE."""
    try:
        dev, index = _canonical_cuda_device(device)
        state = _state_for(index)
    except Exception:
        return False
    with state.lock:
        if state.int8_gemv_checked:
            return state.int8_gemv_enabled
        state.int8_gemv_checked = True
        lib = _load()
        if lib is None:
            state.int8_gemv_reason = (
                _load_error or "CUDA packed-int8 library did not load"
            )
            return False
        if not hasattr(lib, _INT8_GEMV_SYMBOL):
            state.int8_gemv_reason = (
                f"CUDA packed-int8 capability missing symbol "
                f"{_INT8_GEMV_SYMBOL}"
            )
            return False
        try:
            with torch.cuda.device(dev):
                status = int(lib.k3_cuda_moe_available(index))
                if status != 1:
                    raise CudaMoeError(
                        "native CUDA device probe rejected packed-int8 "
                        f"device (status {status}): {_last_error(lib)}"
                    )
                state.int8_gemv_self_test = _int8_gemv_self_test(
                    lib, dev, index
                )
        except Exception as exc:
            state.int8_gemv_enabled = False
            state.int8_gemv_reason = f"{type(exc).__name__}: {exc}"
            return False
        state.int8_gemv_enabled = True
        state.int8_gemv_reason = None
        return True


def int8_gemv(hidden, qweight, scale):
    """Run packed row-int8 GEMV on the current PyTorch CUDA stream.

    Inputs remain owned by PyTorch.  The native library is stateless and never
    retains a pointer after this call.  This exact path accepts fp32
    activations/scales and int8 weights only; activation quantization is not
    permitted.
    """
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
        raise TypeError("packed-int8 hidden must be a rank-2 torch tensor")
    if not isinstance(qweight, torch.Tensor) or qweight.ndim != 2:
        raise TypeError("packed-int8 weight must be a rank-2 torch tensor")
    if not isinstance(scale, torch.Tensor) or scale.ndim != 1:
        raise TypeError("packed-int8 scale must be a rank-1 torch tensor")
    if hidden.dtype != torch.float32 or scale.dtype != torch.float32:
        raise TypeError("packed-int8 GEMV requires fp32 hidden and row scales")
    if qweight.dtype != torch.int8:
        raise TypeError("packed-int8 GEMV requires int8 weights")
    if hidden.device.type != "cuda" or qweight.device.type != "cuda":
        raise ValueError("packed-int8 GEMV requires CUDA tensors")
    if scale.device != hidden.device or qweight.device != hidden.device:
        raise ValueError("packed-int8 GEMV tensors must share one CUDA device")
    if not hidden.is_contiguous() or not qweight.is_contiguous() \
            or not scale.is_contiguous():
        raise ValueError("packed-int8 GEMV tensors must be contiguous")
    rows, cols = (int(value) for value in qweight.shape)
    batches, hidden_cols = (int(value) for value in hidden.shape)
    if hidden_cols != cols or int(scale.numel()) != rows:
        raise ValueError(
            "packed-int8 GEMV shape mismatch: expected hidden [T,K], "
            "weight [N,K], scale [N]"
        )
    if cols <= 0 or cols % 4:
        raise ValueError("packed-int8 GEMV K must be a positive multiple of 4")
    if rows <= 0 or batches <= 0:
        raise ValueError("packed-int8 GEMV rows and token count must be positive")

    dev, index = _canonical_cuda_device(hidden.device)
    if not int8_gemv_available(dev):
        state = _state_for(index)
        raise CudaMoeError(
            state.int8_gemv_reason
            or "native CUDA packed-int8 backend unavailable"
        )
    lib = _load()
    if lib is None:
        raise CudaMoeError(_load_error or "CUDA MoE library did not load")
    if not hasattr(lib, _INT8_GEMV_SYMBOL):
        raise CudaMoeError(
            f"CUDA packed-int8 capability missing symbol {_INT8_GEMV_SYMBOL}"
        )
    native_gemv = getattr(lib, _INT8_GEMV_SYMBOL)
    output = torch.empty(
        (batches, rows), dtype=torch.float32, device=dev
    )
    try:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev)
            status = native_gemv(
                _ptr(qweight),
                _ptr(scale),
                _ptr(hidden),
                _ptr(output),
                rows,
                cols,
                batches,
                _stream_ptr(stream),
            )
            _native_check(lib, status, "CUDA packed-int8 GEMV")
            _record(stream, qweight, scale, hidden, output)
    except Exception as exc:
        state = _state_for(index)
        with state.lock:
            state.int8_gemv_enabled = False
            state.int8_gemv_reason = f"{type(exc).__name__}: {exc}"
        raise
    state = _state_for(index)
    with state.lock:
        state.int8_gemv_calls += 1
        state.int8_gemv_tokens += batches
        state.int8_gemv_weight_bytes += rows * cols
    return output


int8_gemv._packed_q8_schema = "deltafin::k3_cuda_int8_gemv"


def disable(device, reason) -> None:
    """Permanently disable this backend for one CUDA device in this process."""
    try:
        _, index = _canonical_cuda_device(device)
    except Exception:
        return
    state = _state_for(index)
    with state.lock:
        state.checked = True
        state.enabled = False
        state.reason = str(reason)
        state.cache.clear()


def describe(device) -> str:
    try:
        dev, index = _canonical_cuda_device(device)
    except Exception as exc:
        return f"unavailable: {exc}"
    ok = available(dev)
    try:
        state = _state_for(index)
    except Exception as exc:
        return f"unavailable on {dev}: {type(exc).__name__}: {exc}"
    if not ok:
        return f"unavailable on {dev}: {state.reason or _load_error or 'unknown'}"
    if not state.budget_ready:
        return (
            f"CUDA MXFP4 on {dev}; expert cache budget pending first route, "
            "deterministic expert outputs and route-order combine"
        )
    return (
        f"CUDA MXFP4 on {dev}; expert cache {len(state.cache)}/"
        f"{state.capacity}, free-at-budget {state.free_bytes / 2**30:.1f} GiB, "
        f"reserve {state.reserve_bytes / 2**30:.1f} GiB, "
        "deterministic expert outputs and route-order combine"
    )


def stats(device) -> dict[str, Any]:
    dev, index = _canonical_cuda_device(device)
    state = _state_for(index)
    with state.lock:
        stages = tuple(state.stages)
        uma_stages = tuple(state.uma_stages)
        return {
            "device": str(dev),
            "enabled": state.enabled,
            "reason": state.reason,
            "budget_ready": state.budget_ready,
            "capacity": state.capacity,
            "requested_capacity": state.requested_capacity,
            "capacity_before_trim": state.capacity_before_trim,
            "capacity_gain": state.capacity - state.capacity_before_trim,
            "expert_cache_capacity_bytes": state.capacity * EXPERT_SPAN,
            "entries": len(state.cache),
            "layer_counts": state.cache.layer_counts(),
            "cache_lru_digest": state.cache.lru_digest(),
            "cache_policy": state.cache.policy,
            "cache_frequency_entries": len(state.cache._frequency),
            "hits": state.cache.hits,
            "misses": state.cache.misses,
            "evictions": state.cache.evictions,
            "admission_rejections": state.cache.rejections,
            "uploads": state.uploads,
            "calls": state.calls,
            "routes": state.routes,
            "t1_fast_enabled": T1_FAST,
            "t1_fast_calls": state.t1_fast_calls,
            "t1_scratch_enabled": T1_SCRATCH,
            "t1_scratch_calls": state.t1_scratch_calls,
            "t1_record_once_enabled": T1_RECORD_ONCE,
            "t1_record_once_calls": state.t1_record_once_calls,
            "generic_calls": state.generic_calls,
            "upload_profile_enabled": UPLOAD_PROFILE,
            "upload_profile_calls": state.upload_profile_calls,
            "upload_validate_ns": state.upload_validate_ns,
            "upload_stage_prepare_ns": state.upload_stage_prepare_ns,
            "upload_pack_ns": state.upload_pack_ns,
            "upload_device_alloc_ns": state.upload_device_alloc_ns,
            "upload_h2d_enqueue_ns": state.upload_h2d_enqueue_ns,
            "upload_host_total_ns": state.upload_host_total_ns,
            "stage_slots": len(stages),
            "stage_reuse_waits": sum(stage.reuse_waits for stage in stages),
            "stage_reuse_wait_ns": sum(
                stage.reuse_wait_ns for stage in stages
            ),
            "upload_stream_enabled": UPLOAD_STREAM,
            "upload_stream_created": state.upload_stream is not None,
            "uma_direct_view_enabled": UMA_DIRECT_VIEW,
            "uma_direct_slots_requested": UMA_SLOTS,
            "uma_direct_slots_allocated": len(uma_stages),
            "uma_direct_resident_bytes": len(uma_stages) * EXPERT_SPAN,
            "uma_direct_calls": state.uma_direct_calls,
            "uma_direct_bytes": state.uma_direct_bytes,
            "uma_direct_launches": state.uma_direct_launches,
            "uma_direct_h2d_bytes": state.uma_direct_h2d_bytes,
            "uma_direct_fallbacks": state.uma_direct_fallbacks,
            "uma_direct_failures": state.uma_direct_failures,
            "uma_direct_reason": state.uma_direct_reason,
            "uma_direct_hostmap_path": (
                None if state.uma_hostmap is None else state.uma_hostmap.path
            ),
            "uma_direct_capabilities": (
                None if state.uma_hostmap is None
                else dict(state.uma_hostmap.capabilities)
            ),
            "uma_direct_fence_records": sum(
                stage.fence_records for stage in uma_stages
            ),
            "uma_direct_reuse_waits": sum(
                stage.reuse_waits for stage in uma_stages
            ),
            "uma_direct_reuse_wait_ns": sum(
                stage.reuse_wait_ns for stage in uma_stages
            ),
            "upload_events": state.upload_events,
            "upload_waits": state.upload_waits,
            "sync_fallbacks": state.sync_fallbacks,
            "grouped_calls": state.grouped_calls,
            "grouped_hits": state.grouped_hits,
            "grouped_misses": state.grouped_misses,
            "grouped_groups": state.grouped_groups,
            "grouped_experts": state.grouped_experts,
            "grouped_hits_first": state.grouped_hits_first,
            "grouped_failclosed": state.grouped_failclosed,
            "grouped_plan_mismatches": state.grouped_plan_mismatches,
            "grouped_slot_mismatches": state.grouped_slot_mismatches,
            "grouped_plan_or_slot_mismatches": (
                state.grouped_plan_mismatches
                + state.grouped_slot_mismatches
            ),
            "prefill_grouped_calls": state.prefill_grouped_calls,
            "prefill_grouped_tokens": state.prefill_grouped_tokens,
            "prefill_grouped_unique_experts": (
                state.prefill_grouped_unique_experts
            ),
            "prefill_grouped_hits": state.prefill_grouped_hits,
            "prefill_grouped_misses": state.prefill_grouped_misses,
            "prefill_grouped_groups": state.prefill_grouped_groups,
            "prefill_grouped_experts": state.prefill_grouped_experts,
            "prefill_grouped_failclosed": state.prefill_grouped_failclosed,
            "prefill_grouped_layers": {
                int(layer): dict(values)
                for layer, values in state.prefill_grouped_layers.items()
            },
            "upload_h2d_device_ns": sum(
                stage.h2d_device_ns for stage in stages
            ),
            "upload_h2d_device_samples": sum(
                stage.h2d_device_samples for stage in stages
            ),
            "upload_h2d_timing_errors": sum(
                stage.h2d_timing_errors for stage in stages
            ),
            "upload_h2d_pending_samples": sum(
                int(stage.pending_timing_start is not None)
                for stage in stages
            ),
            "direct_uploads": state.direct_uploads,
            "direct_upload_bytes": state.direct_upload_bytes,
            "direct_fallbacks": state.direct_fallbacks,
            "direct_releases": state.direct_releases,
            "direct_release_failures": state.direct_release_failures,
            "direct_errors": state.direct_errors,
            "direct_last_fallback_reason": (
                state.direct_last_fallback_reason
            ),
            "direct_last_error": state.direct_last_error,
            "int8_gemv_calls": state.int8_gemv_calls,
            "int8_gemv_tokens": state.int8_gemv_tokens,
            "int8_gemv_weight_bytes": state.int8_gemv_weight_bytes,
            "int8_gemv_warps": INT8_GEMV_WARPS,
            "int8_gemv_variant": f"warp{INT8_GEMV_WARPS}",
            "int8_gemv_symbol": _INT8_GEMV_SYMBOL,
            "int8_gemv_checked": state.int8_gemv_checked,
            "int8_gemv_enabled": state.int8_gemv_enabled,
            "int8_gemv_reason": state.int8_gemv_reason,
            "int8_gemv_self_test": state.int8_gemv_self_test,
            "free_bytes_at_budget": state.free_bytes,
            "free_bytes_before_trim": state.free_bytes_before_trim,
            "free_bytes_after_trim": state.free_bytes_after_trim,
            "reserve_bytes": state.reserve_bytes,
            "cache_trim_requested": state.cache_trim_requested,
            "cache_trim_status": state.cache_trim_status,
            "cache_trim_error": state.cache_trim_error,
            "cache_trim_elapsed_ns": state.cache_trim_elapsed_ns,
            "allocated_bytes_before_trim": state.allocated_bytes_before_trim,
            "allocated_bytes_after_trim": state.allocated_bytes_after_trim,
            "reserved_bytes_before_trim": state.reserved_bytes_before_trim,
            "reserved_bytes_after_trim": state.reserved_bytes_after_trim,
            "trim_released_bytes": max(
                0,
                state.free_bytes_after_trim - state.free_bytes_before_trim,
            ),
            "self_test": state.self_test,
        }


def note_direct_pread_fallback(device, reason) -> None:
    """Record a driver-level direct-pread fallback without disabling CUDA."""
    _dev, index = _canonical_cuda_device(device)
    state = _state_for(index)
    with state.lock:
        state.direct_fallbacks += 1
        state.direct_last_fallback_reason = str(reason)


def _model_namespace(model_key) -> Hashable:
    value = _DEFAULT_MODEL_KEY if model_key is None else model_key
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError("model_key must be hashable") from exc
    return value


def _layer_number(layer_index) -> int:
    if isinstance(layer_index, bool) or not isinstance(
        layer_index, numbers.Integral
    ):
        raise TypeError("layer_index must be a non-negative integer")
    value = int(layer_index)
    if value < 0:
        raise ValueError("layer_index must be a non-negative integer")
    return value


def _expert_ids(eids: Iterable[int]) -> list[int]:
    result, seen = [], set()
    for value in eids:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError("expert IDs must be non-negative integers")
        expert = int(value)
        if expert < 0:
            raise ValueError("expert IDs must be non-negative integers")
        if expert not in seen:
            seen.add(expert)
            result.append(expert)
    return result


def _t1_direct_eligible(
    token_count: int,
    ids: Sequence[Sequence[int]],
    unique: Sequence[int],
) -> bool:
    """Return whether route slots can directly index expert output storage."""
    return bool(
        T1_FAST
        and token_count == 1
        and len(ids) == 1
        and len(ids[0]) == len(unique)
        and list(ids[0]) == list(unique)
    )


def _cache_key(
    model_key: Hashable, device_index: int, layer_index: int, expert_id: int
) -> tuple[Hashable, int, int, int]:
    return model_key, int(device_index), int(layer_index), int(expert_id)


def missing_experts(
    layer_index,
    eids,
    device,
    model_key=None,
) -> list[int]:
    """Return uncached IDs in first-occurrence order; never upload or mutate."""
    dev, index = _canonical_cuda_device(device)
    layer = _layer_number(layer_index)
    model = _model_namespace(model_key)
    experts = _expert_ids(eids)
    state = _state_for(index)
    _ensure_cache_budget(state, dev)
    with state.lock:
        return [
            expert
            for expert in experts
            if state.cache.peek(_cache_key(model, index, layer, expert)) is None
        ]


_RAW_LAYOUT = (
    ("w1", 0, 0, PACKED_BYTES, (3072, 1792)),
    ("w1", 1, PACKED_BYTES, SCALE_BYTES, (3072, 112)),
    ("w2", 0, PACKED_BYTES + SCALE_BYTES, PACKED_BYTES, (3584, 1536)),
    ("w2", 1, 2 * PACKED_BYTES + SCALE_BYTES, SCALE_BYTES, (3584, 96)),
    ("w3", 0, 2 * (PACKED_BYTES + SCALE_BYTES), PACKED_BYTES, (3072, 1792)),
    ("w3", 1, 3 * PACKED_BYTES + 2 * SCALE_BYTES, SCALE_BYTES, (3072, 112)),
)


def _validated_raw_parts(raw) -> list[tuple[int, int, np.ndarray]]:
    if not isinstance(raw, Mapping) or set(raw) != {"w1", "w2", "w3"}:
        raise ValueError("raw expert must contain exactly w1, w2, and w3")
    result = []
    for weight, part, offset, nbytes, shape in _RAW_LAYOUT:
        pair = raw[weight]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"raw expert {weight} must be (packed, scale)")
        array = pair[part]
        if not isinstance(array, np.ndarray):
            raise TypeError(f"raw expert {weight} arrays must be numpy arrays")
        if array.dtype != np.uint8 or tuple(array.shape) != shape:
            raise ValueError(
                f"raw expert {weight} part {part} must be uint8 {shape}, "
                f"got {array.dtype} {tuple(array.shape)}"
            )
        if not array.flags.c_contiguous or array.nbytes != nbytes:
            raise ValueError(
                f"raw expert {weight} part {part} must be C-contiguous "
                f"and {nbytes} bytes"
            )
        result.append((offset, nbytes, array))
    return result


def _validated_direct_lease(raw):
    """Return a strict pinned byte tensor, or ``None`` for ordinary raw maps."""
    try:
        tensor = raw.tensor
    except AttributeError:
        return None
    except BaseException as exc:
        raise CudaMoeError(
            "CUDA direct-pread lease.tensor failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not callable(getattr(raw, "release_after", None)):
        raise CudaMoeError(
            "CUDA direct-pread lease must provide release_after(event, ...)"
        )
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("CUDA direct-pread lease.tensor must be a torch.Tensor")
    if tensor.device.type != "cpu":
        raise ValueError("CUDA direct-pread lease.tensor must reside on CPU")
    if tensor.dtype != torch.uint8:
        raise ValueError("CUDA direct-pread lease.tensor must be uint8")
    if tensor.ndim != 1 or tuple(tensor.shape) != (EXPERT_SPAN,):
        raise ValueError(
            "CUDA direct-pread lease.tensor must be flat EXPERT_SPAN bytes"
        )
    if not tensor.is_contiguous():
        raise ValueError("CUDA direct-pread lease.tensor must be contiguous")
    if not bool(tensor.is_pinned()):
        raise ValueError("CUDA direct-pread lease.tensor must be pinned")
    return tensor


def _direct_upload_fail_closed(state, stream, error):
    """Prove current-stream DMA complete; batch cleanup quarantines the lease."""
    sync_error = None
    state.sync_fallbacks += 1
    try:
        stream.synchronize()
    except BaseException as exc:
        sync_error = exc
    detail = f"{type(error).__name__}: {error}"
    if sync_error is not None:
        detail += (
            "; current-stream synchronize also failed: "
            f"{type(sync_error).__name__}: {sync_error}"
        )
    state.direct_release_failures += 1
    state.direct_last_error = detail
    raise CudaMoeError(
        "CUDA direct-pread H2D/release failed closed: " + detail
    ) from error


def _staged_upload_fail_closed(state, stream, error):
    """Fence any possible DMA before abandoning a reusable pinned slot."""
    sync_error = None
    state.sync_fallbacks += 1
    try:
        stream.synchronize()
    except BaseException as exc:
        sync_error = exc
    detail = f"{type(error).__name__}: {error}"
    if sync_error is not None:
        detail += (
            "; upload-stream synchronize also failed: "
            f"{type(sync_error).__name__}: {sync_error}"
        )
    raise CudaMoeError(
        "CUDA staged expert H2D failed closed: " + detail
    ) from error


def _upload_direct_expert(
    state: _DeviceState,
    device,
    lease,
    source,
    stream,
    *,
    upload_started,
    phase_started,
):
    """One pinned-span H2D followed by an event-backed lease release."""
    copy_stream, independent = _upload_copy_stream(
        state, device, stream
    )
    device_span = _allocate_expert_span(
        device, copy_stream, independent
    )
    if UPLOAD_PROFILE:
        now = time.perf_counter_ns()
        state.upload_device_alloc_ns += now - phase_started
        phase_started = now
    try:
        _copy_expert_span(
            device_span, source, copy_stream, independent
        )
        ready_event = torch.cuda.Event(
            enable_timing=False, blocking=False, interprocess=False
        )
        ready_event.record(copy_stream)
        released = lease.release_after(ready_event)
        if released is not True:
            raise CudaMoeError(
                "CUDA direct-pread lease rejected completion event"
            )
        _record(copy_stream, device_span)
    except BaseException as exc:
        _direct_upload_fail_closed(state, copy_stream, exc)
    if UPLOAD_PROFILE:
        now = time.perf_counter_ns()
        state.upload_h2d_enqueue_ns += now - phase_started
        state.upload_host_total_ns += now - upload_started
        state.upload_profile_calls += 1
    state.uploads += 1
    state.upload_events += int(independent)
    state.direct_uploads += 1
    state.direct_upload_bytes += EXPERT_SPAN
    state.direct_releases += 1
    state.direct_last_error = None
    return _ResidentExpert(device_span, ready_event, independent)


def _upload_expert(state: _DeviceState, device, raw, stream):
    upload_started = time.perf_counter_ns() if UPLOAD_PROFILE else 0
    phase_started = upload_started
    try:
        direct_source = _validated_direct_lease(raw)
    except BaseException as exc:
        state.direct_errors += 1
        state.direct_last_error = f"{type(exc).__name__}: {exc}"
        raise
    if direct_source is not None:
        if UPLOAD_PROFILE:
            now = time.perf_counter_ns()
            state.upload_validate_ns += now - phase_started
            phase_started = now
        try:
            return _upload_direct_expert(
                state,
                device,
                raw,
                direct_source,
                stream,
                upload_started=upload_started,
                phase_started=phase_started,
            )
        except BaseException as exc:
            state.direct_errors += 1
            if state.direct_last_error is None:
                state.direct_last_error = f"{type(exc).__name__}: {exc}"
            raise
    parts = _validated_raw_parts(raw)
    if UPLOAD_PROFILE:
        now = time.perf_counter_ns()
        state.upload_validate_ns += now - phase_started
        phase_started = now
    # In the routed-expert loop, expert N's compute launch is already queued
    # before expert N+1 reaches this point. Two slots let the CPU pack N+1
    # without waiting for N's DMA; the independent stream can then overlap
    # H2D(N+1) with compute(N). Route and cache admission order stay unchanged.
    stage_slot = _next_stage(state)
    stage, stage_np = stage_slot.prepare()
    if UPLOAD_PROFILE:
        now = time.perf_counter_ns()
        state.upload_stage_prepare_ns += now - phase_started
        phase_started = now
    for offset, nbytes, array in parts:
        np.copyto(
            stage_np[offset:offset + nbytes],
            array.reshape(-1),
            casting="no",
        )
    if UPLOAD_PROFILE:
        now = time.perf_counter_ns()
        state.upload_pack_ns += now - phase_started
        phase_started = now
    copy_stream, independent = _upload_copy_stream(
        state, device, stream
    )
    device_span = _allocate_expert_span(
        device, copy_stream, independent
    )
    if UPLOAD_PROFILE:
        now = time.perf_counter_ns()
        state.upload_device_alloc_ns += now - phase_started
        phase_started = now
    # Exactly one host-to-device operation carries the complete expert span.
    try:
        timing_start = stage_slot.begin_copy_timing(copy_stream)
        _copy_expert_span(
            device_span, stage, copy_stream, independent
        )
        ready_event = stage_slot.copied_on(
            copy_stream, timing_start=timing_start
        )
        _record(copy_stream, device_span)
    except BaseException as exc:
        _staged_upload_fail_closed(state, copy_stream, exc)
    if UPLOAD_PROFILE:
        now = time.perf_counter_ns()
        state.upload_h2d_enqueue_ns += now - phase_started
        state.upload_host_total_ns += now - upload_started
        state.upload_profile_calls += 1
    # The pinned host source is protected by _PinnedStage's explicit event;
    # record_stream is a CUDA-tensor allocator contract and does not apply to
    # ordinary/pinned CPU tensors.
    state.uploads += 1
    state.upload_events += int(independent)
    return _ResidentExpert(device_span, ready_event, independent)


def _validate_x(x):
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.device.type != "cuda":
        raise ValueError("CUDA MoE x must reside on CUDA")
    if x.dtype != torch.float32:
        raise ValueError("CUDA MoE x must be float32")
    if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] != HIDDEN:
        raise ValueError(f"CUDA MoE x must have shape [N,{HIDDEN}]")
    if not x.is_contiguous():
        raise ValueError("CUDA MoE x must be contiguous")


def _nested_rows(value, name: str) -> list[list[Any]]:
    if isinstance(value, torch.Tensor):
        if value.ndim != 2:
            raise ValueError(f"{name} must be two-dimensional")
        return value.detach().cpu().tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a two-dimensional sequence")
    rows = []
    for row in value:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise TypeError(f"{name} rows must be sequences")
        rows.append(list(row))
    return rows


def _validate_routes(
    token_count: int,
    topk_ids,
    topk_weight,
    routing_record=None,
) -> tuple[list[list[int]], list[list[float]]]:
    if routing_record is None:
        ids = _nested_rows(topk_ids, "topk_ids")
        weights = _nested_rows(topk_weight, "topk_weight")
    else:
        if not isinstance(routing_record, Mapping):
            raise TypeError("routing_record must be a mapping")
        if "ids" not in routing_record or "weights" not in routing_record:
            raise ValueError("routing_record must contain ids and weights")
        ids = _nested_rows(routing_record["ids"], "routing_record ids")
        weights = _nested_rows(
            routing_record["weights"], "routing_record weights"
        )
    if len(ids) != token_count or len(weights) != token_count:
        raise ValueError("route row count must equal x token count")
    normalized_ids, normalized_weights = [], []
    route_width = None
    for row_index, (id_row, weight_row) in enumerate(zip(ids, weights)):
        if not id_row or len(id_row) != len(weight_row):
            raise ValueError(
                f"route {row_index} must have equal, non-empty ID/weight rows"
            )
        if route_width is None:
            route_width = len(id_row)
        elif len(id_row) != route_width:
            raise ValueError("every route row must have the same width")
        out_ids, out_weights = [], []
        for expert, weight in zip(id_row, weight_row):
            if isinstance(expert, bool) or not isinstance(
                expert, numbers.Integral
            ):
                raise TypeError("route expert IDs must be integers")
            expert = int(expert)
            if expert < 0:
                raise ValueError("route expert IDs must be non-negative")
            if isinstance(weight, bool) or not isinstance(weight, numbers.Real):
                raise TypeError("route weights must be real numbers")
            weight = float(weight)
            if not math.isfinite(weight):
                raise ValueError("route weights must be finite")
            out_ids.append(expert)
            out_weights.append(weight)
        normalized_ids.append(out_ids)
        normalized_weights.append(out_weights)
    return normalized_ids, normalized_weights


def _t1_gate_up(device, scratch):
    if scratch is not None:
        return scratch[0], scratch[1]
    gate = torch.empty(
        (1, INTERMEDIATE), dtype=torch.float32, device=device
    )
    return gate, torch.empty_like(gate)


def _launch_t1_expert(
    lib,
    stream,
    stream_pointer,
    expert_span,
    x,
    gate,
    up,
    direct_output,
    expert_outputs,
    *,
    scratch,
    record_once: bool,
) -> None:
    """One exact T=1 expert launch shared by ordinary and eager grouped paths."""
    if record_once:
        if scratch is None:
            _record(stream, expert_span, gate, up)
        else:
            _record(stream, expert_span)
    else:
        _record(
            stream,
            expert_span,
            x,
            gate,
            up,
            direct_output,
            expert_outputs,
        )
    status = lib.k3_cuda_moe_launch(
        _ptr(expert_span),
        _ptr(x),
        1,
        _ptr(gate),
        _ptr(up),
        _ptr(direct_output),
        stream_pointer,
    )
    _native_check(lib, status, "CUDA MXFP4 expert launch")


def _ordered_route_combine(
    x,
    expert_outputs,
    ids,
    weights,
    device,
    stream,
    *,
    record_once: bool,
):
    """Exact route-slot FP32 accumulation shared by monolithic/grouped paths."""
    output = torch.zeros_like(x)
    route_width = len(ids[0])
    by_slot = expert_outputs.view(x.shape[0], route_width, HIDDEN)
    route_weights = torch.tensor(
        weights, dtype=torch.float32, device=device
    ).unsqueeze(-1)
    for slot in range(route_width):
        output.addcmul_(
            by_slot[:, slot, :],
            route_weights[:, slot, :],
        )
    if record_once:
        _record(stream, route_weights, output)
    else:
        _record(
            stream, x, expert_outputs, by_slot, route_weights, output
        )
    return output


def moe_infer(
    x,
    topk_ids,
    topk_weight,
    raw_experts,
    routing_record=None,
    *,
    layer_index,
    model_key=None,
):
    """Run routed MXFP4 experts on CUDA and return a fresh fp32 CUDA tensor.

    ``raw_experts`` may contain only the IDs reported by ``missing_experts``;
    already resident experts are resolved by the complete cache identity.
    """
    _validate_x(x)
    device, index = _canonical_cuda_device(x.device)
    layer = _layer_number(layer_index)
    model = _model_namespace(model_key)
    ids, weights = _validate_routes(
        x.shape[0], topk_ids, topk_weight, routing_record
    )
    unique = _expert_ids(expert for row in ids for expert in row)
    if not isinstance(raw_experts, Mapping):
        raise TypeError("raw_experts must be a mapping")
    if not available(device):
        state = _state_for(index)
        raise CudaMoeError(state.reason or "CUDA MoE backend unavailable")
    lib = _load()
    if lib is None:  # defensive: available already proved otherwise
        raise CudaMoeError(_load_error or "CUDA MoE library unavailable")
    state = _state_for(index)
    _ensure_cache_budget(state, device)

    with state.lock, torch.cuda.device(device):
        if not state.enabled:
            raise CudaMoeError(state.reason or "CUDA MoE backend disabled")
        stream = torch.cuda.current_stream(device)
        stream_pointer = _stream_ptr(stream)
        cache_keys = {
            expert: _cache_key(model, index, layer, expert)
            for expert in unique
        }
        # Hold strong references to all initial hits before any miss admission
        # can evict one within the same layer quota.
        resident = {
            expert: value
            for expert in unique
            if (value := state.cache.get(cache_keys[expert])) is not None
        }
        missing = [expert for expert in unique if expert not in resident]
        absent_raw = [expert for expert in missing if expert not in raw_experts]
        if absent_raw:
            raise KeyError(
                "raw_experts is missing uncached expert IDs "
                + ", ".join(map(str, absent_raw))
            )

        route_count = sum(len(row) for row in ids)
        expert_outputs = torch.empty(
            (route_count, HIDDEN), dtype=torch.float32, device=device
        )
        t1_direct = _t1_direct_eligible(x.shape[0], ids, unique)
        flat_routes: dict[int, list[tuple[int, int]]] | None = None
        if not t1_direct:
            flat_routes = {expert: [] for expert in unique}
            flat_index = 0
            for token, row in enumerate(ids):
                for expert in row:
                    flat_routes[expert].append((token, flat_index))
                    flat_index += 1

        try:
            if t1_direct:
                # One token and unique route IDs mean route-slot order already
                # is expert-output order.  Launch directly from x into that
                # slot: no tiny CUDA index tensors, gather, temporary output,
                # or scatter are needed.  The native math and ordered route
                # combine below remain unchanged.
                scratch = None
                if T1_SCRATCH:
                    # One call-scoped arena is safe to reuse because every
                    # expert's w1/w3/SiTU/w2 sequence is enqueued on this same
                    # stream before the next expert overwrites gate/up. Never
                    # persist this arena across calls: another current stream
                    # could otherwise race it.
                    scratch = torch.empty(
                        (2, 1, INTERMEDIATE),
                        dtype=torch.float32,
                        device=device,
                    )
                if T1_RECORD_ONCE:
                    # ctypes launches are invisible to PyTorch's allocator.
                    # Register call-wide storage before the first native
                    # launch. If any later launch fails, exception unwinding
                    # still defers reuse until already queued stream work
                    # completes. Views of expert_outputs and scratch share
                    # these recorded base storages.
                    _record(stream, x, expert_outputs, scratch)
                for slot, expert in enumerate(ids[0]):
                    resident_expert = resident.get(expert)
                    if resident_expert is None:
                        resident_expert = _upload_expert(
                            state, device, raw_experts[expert], stream
                        )
                        admitted, _ = state.cache.put(
                            cache_keys[expert], resident_expert
                        )
                        # A zero cache quota still retains this local reference
                        # through its launch and record_stream handoff.
                        del admitted
                    stream.wait_event(resident_expert.ready_event)
                    if resident_expert.upload_stream_event:
                        state.upload_waits += 1
                    expert_span = resident_expert.tensor
                    gate, up = _t1_gate_up(device, scratch)
                    direct_output = expert_outputs[slot:slot + 1]
                    # ctypes launches are invisible to PyTorch's allocator.
                    # Register storage before the first native launch, so a
                    # later launch error cannot expose already queued work to
                    # premature allocator reuse.
                    _launch_t1_expert(
                        lib,
                        stream,
                        stream_pointer,
                        expert_span,
                        x,
                        gate,
                        up,
                        direct_output,
                        expert_outputs,
                        scratch=scratch,
                        record_once=T1_RECORD_ONCE,
                    )
            else:
                assert flat_routes is not None
                for expert in unique:
                    resident_expert = resident.get(expert)
                    if resident_expert is None:
                        resident_expert = _upload_expert(
                            state, device, raw_experts[expert], stream
                        )
                        admitted, _ = state.cache.put(
                            cache_keys[expert], resident_expert
                        )
                        # Whether admitted or deliberately rejected by a zero
                        # quota, this local reference survives its launch.
                        del admitted
                    # A cache hit may have been uploaded on another PyTorch
                    # stream. This wait establishes cross-stream readiness.
                    stream.wait_event(resident_expert.ready_event)
                    if resident_expert.upload_stream_event:
                        state.upload_waits += 1
                    expert_span = resident_expert.tensor
                    positions = flat_routes[expert]
                    token_indices = torch.tensor(
                        [token for token, _ in positions],
                        dtype=torch.long,
                        device=device,
                    )
                    route_indices = torch.tensor(
                        [route for _, route in positions],
                        dtype=torch.long,
                        device=device,
                    )
                    expert_x = x.index_select(
                        0, token_indices
                    ).contiguous()
                    count = len(positions)
                    gate = torch.empty(
                        (count, INTERMEDIATE),
                        dtype=torch.float32,
                        device=device,
                    )
                    up = torch.empty_like(gate)
                    batch_output = torch.empty(
                        (count, HIDDEN),
                        dtype=torch.float32,
                        device=device,
                    )
                    status = lib.k3_cuda_moe_launch(
                        _ptr(expert_span),
                        _ptr(expert_x),
                        count,
                        _ptr(gate),
                        _ptr(up),
                        _ptr(batch_output),
                        stream_pointer,
                    )
                    _native_check(
                        lib, status, "CUDA MXFP4 expert launch"
                    )
                    # ctypes launches are invisible to PyTorch's allocator.
                    # Record every source/scratch/destination before any local
                    # reference can be dropped or a cache entry evicted.
                    _record(
                        stream,
                        expert_span,
                        x,
                        token_indices,
                        route_indices,
                        expert_x,
                        gate,
                        up,
                        batch_output,
                        expert_outputs,
                    )
                    expert_outputs.index_copy_(
                        0, route_indices, batch_output
                    )

            # Preserve route-slot order with K launches rather than N*K scalar
            # add_ launches. addcmul_ covers every token for one slot at once;
            # the next slot is enqueued afterward on the same explicit stream.
            # No scheduler-dependent atomic operation combines expert results.
            # _ordered_route_combine retains the exact `output.addcmul_(` loop.
            output = _ordered_route_combine(
                x,
                expert_outputs,
                ids,
                weights,
                device,
                stream,
                record_once=bool(t1_direct and T1_RECORD_ONCE),
            )
            state.calls += 1
            state.routes += route_count
            if t1_direct:
                state.t1_fast_calls += 1
                if T1_SCRATCH:
                    state.t1_scratch_calls += 1
                if T1_RECORD_ONCE:
                    state.t1_record_once_calls += 1
            else:
                state.generic_calls += 1
            return output
        except Exception as exc:
            # Native/runtime failures are not cached as an innocuous
            # ineligibility: poison this per-device backend and let the caller
            # take its explicit CPU fallback.
            if isinstance(exc, (CudaMoeError, torch.cuda.OutOfMemoryError)):
                state.enabled = False
                state.reason = f"{type(exc).__name__}: {exc}"
                state.cache.clear()
            raise


def _strict_grouped_eids(values, label: str) -> list[int]:
    try:
        result = list(values)
    except TypeError as exc:
        raise TypeError(f"{label} must be iterable") from exc
    normalized = []
    for value in result:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"{label} must contain integer expert IDs")
        expert = int(value)
        if expert < 0:
            raise ValueError(f"{label} must contain non-negative expert IDs")
        normalized.append(expert)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{label} must contain unique expert IDs")
    return normalized


def _grouped_batch_plan(batch) -> list[int]:
    try:
        value = batch.eids
    except AttributeError as exc:
        raise TypeError("grouped eager batch must expose eids") from exc
    if callable(value):
        value = value()
    return _strict_grouped_eids(value, "grouped eager batch eids")


def _grouped_batch_iterator(batch):
    value = getattr(batch, "iter", None)
    if value is None:
        try:
            return iter(batch)
        except TypeError as exc:
            raise TypeError(
                "grouped eager batch must be iterable or expose iter"
            ) from exc
    if callable(value):
        value = value()
    return iter(value)


def _grouped_batch_item(item) -> tuple[list[int], Mapping[int, Any]]:
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        raise TypeError("grouped eager iter must yield (eids, raw) pairs")
    values, raw = item
    if isinstance(values, numbers.Integral) and not isinstance(values, bool):
        group = [int(values)]
    else:
        group = _strict_grouped_eids(values, "grouped eager yield eids")
    if not group:
        raise ValueError("grouped eager yield must not be empty")
    if isinstance(raw, Mapping) and set(raw) == set(group):
        return group, raw
    if len(group) == 1 and isinstance(raw, Mapping) and set(raw) == {
        "w1", "w2", "w3"
    }:
        return group, {group[0]: raw}
    raise ValueError("grouped eager yield raw keys do not match expert slots")


def _grouped_fail_closed(state, device, streams, error):
    """Synchronize every involved scope, poison backend, and clear residency."""
    synchronization_errors = []
    seen = set()
    for stream in streams:
        if stream is None or id(stream) in seen:
            continue
        seen.add(id(stream))
        try:
            stream.synchronize()
        except BaseException as exc:
            synchronization_errors.append(
                f"stream {type(exc).__name__}: {exc}"
            )
    try:
        torch.cuda.synchronize(device)
    except BaseException as exc:
        synchronization_errors.append(f"device {type(exc).__name__}: {exc}")
    detail = f"{type(error).__name__}: {error}"
    if synchronization_errors:
        detail += "; sync errors: " + "; ".join(synchronization_errors)
    state.grouped_failclosed += 1
    state.enabled = False
    state.reason = "grouped fail-closed: " + detail
    state.cache.clear()
    raise CudaMoeError(state.reason) from error


def _prefill_route_positions(ids):
    """Map each expert to token/flat-route positions in deterministic order."""
    positions = {}
    flat_index = 0
    for token, row in enumerate(ids):
        for expert in row:
            positions.setdefault(expert, []).append((token, flat_index))
            flat_index += 1
    return positions


def _launch_prefill_expert(
    lib,
    stream,
    stream_pointer,
    expert_span,
    x,
    positions,
    expert_outputs,
):
    """Launch one expert once for every prefill token routed to it."""
    device = x.device
    token_indices = torch.tensor(
        [token for token, _route in positions],
        dtype=torch.long,
        device=device,
    )
    route_indices = torch.tensor(
        [route for _token, route in positions],
        dtype=torch.long,
        device=device,
    )
    expert_x = x.index_select(0, token_indices).contiguous()
    count = len(positions)
    gate = torch.empty(
        (count, INTERMEDIATE), dtype=torch.float32, device=device
    )
    up = torch.empty_like(gate)
    batch_output = torch.empty(
        (count, HIDDEN), dtype=torch.float32, device=device
    )
    status = lib.k3_cuda_moe_launch(
        _ptr(expert_span),
        _ptr(expert_x),
        count,
        _ptr(gate),
        _ptr(up),
        _ptr(batch_output),
        stream_pointer,
    )
    _native_check(lib, status, "CUDA MXFP4 prefill expert launch")
    _record(
        stream,
        expert_span,
        x,
        token_indices,
        route_indices,
        expert_x,
        gate,
        up,
        batch_output,
        expert_outputs,
    )
    expert_outputs.index_copy_(0, route_indices, batch_output)


def moe_infer_prefill_grouped(
    x,
    topk_ids,
    topk_weight,
    eager_batch,
    routing_record=None,
    *,
    layer_index,
    model_key=None,
):
    """Exact T>1 CUDA MoE that consumes expert groups as reads complete.

    Each unique expert receives one batched native launch for all prefill tokens
    routed to it. Results land in original ``[token, route_slot]`` positions;
    the established ordered FP32 combine therefore remains bitwise identical.
    Completion order never participates in accumulation.
    """
    _validate_x(x)
    if x.shape[0] <= 1:
        raise ValueError("prefill grouped CUDA MoE requires T>1")
    device, index = _canonical_cuda_device(x.device)
    layer = _layer_number(layer_index)
    model = _model_namespace(model_key)
    ids, weights = _validate_routes(
        x.shape[0], topk_ids, topk_weight, routing_record
    )
    if len(ids[0]) != 16 or any(len(row) != 16 for row in ids):
        raise ValueError("prefill grouped CUDA MoE requires Top-16 routes")
    positions = _prefill_route_positions(ids)
    unique = list(positions)
    if not available(device):
        state = _state_for(index)
        raise CudaMoeError(state.reason or "CUDA MoE backend unavailable")
    lib = _load()
    if lib is None:
        raise CudaMoeError(_load_error or "CUDA MoE library unavailable")
    state = _state_for(index)
    _ensure_cache_budget(state, device)

    with state.lock, torch.cuda.device(device):
        if not state.enabled:
            raise CudaMoeError(state.reason or "CUDA MoE backend disabled")
        stream = torch.cuda.current_stream(device)
        stream_pointer = _stream_ptr(stream)
        iterator = None
        call_started_ns = time.perf_counter_ns()
        upload_host_before = state.upload_host_total_ns
        upload_h2d_before = state.upload_h2d_enqueue_ns
        state.prefill_grouped_calls += 1
        state.prefill_grouped_tokens += x.shape[0]
        state.prefill_grouped_unique_experts += len(unique)
        try:
            cache_keys = {
                expert: _cache_key(model, index, layer, expert)
                for expert in unique
            }
            resident = {
                expert: value
                for expert in unique
                if (value := state.cache.get(cache_keys[expert])) is not None
            }
            missing = [expert for expert in unique if expert not in resident]
            state.prefill_grouped_hits += len(resident)
            state.prefill_grouped_misses += len(missing)
            plan = _grouped_batch_plan(eager_batch)
            if len(plan) != len(missing) or set(plan) != set(missing):
                state.grouped_plan_mismatches += 1
                raise ValueError(
                    "prefill grouped eager plan does not match cache misses"
                )
            iterator = _grouped_batch_iterator(eager_batch)
            expert_outputs = torch.empty(
                (x.shape[0] * 16, HIDDEN),
                dtype=torch.float32,
                device=device,
            )

            def launch(expert, resident_expert, mapped_stage=None):
                if resident_expert.ready_event is not None:
                    stream.wait_event(resident_expert.ready_event)
                if resident_expert.upload_stream_event:
                    state.upload_waits += 1
                _launch_prefill_expert(
                    lib,
                    stream,
                    stream_pointer,
                    resident_expert.tensor,
                    x,
                    positions[expert],
                    expert_outputs,
                )
                if mapped_stage is not None:
                    mapped_stage.fenced_on(stream)
                    state.uma_direct_launches += 1
                state.prefill_grouped_experts += 1

            # Cache hits start compute while miss reads remain in flight.
            for expert in unique:
                resident_expert = resident.get(expert)
                if resident_expert is not None:
                    launch(expert, resident_expert)

            seen = set()
            for item in iterator:
                group, raw_by_eid = _grouped_batch_item(item)
                if any(expert not in missing or expert in seen for expert in group):
                    state.grouped_slot_mismatches += 1
                    raise ValueError("prefill grouped eager yielded invalid expert")
                state.prefill_grouped_groups += 1
                for expert in group:
                    seen.add(expert)
                    if UMA_DIRECT_VIEW:
                        resident_expert, mapped_stage = (
                            _upload_uma_mapped_expert(
                                state, raw_by_eid[expert]
                            )
                        )
                        launch(expert, resident_expert, mapped_stage)
                    else:
                        resident_expert = _upload_expert(
                            state, device, raw_by_eid[expert], stream
                        )
                        state.cache.put(cache_keys[expert], resident_expert)
                        launch(expert, resident_expert)
            if seen != set(missing):
                state.grouped_slot_mismatches += 1
                raise ValueError(
                    f"prefill grouped eager covered {len(seen)}/{len(missing)} misses"
                )
            batch_snapshot = (
                eager_batch.snapshot()
                if hasattr(eager_batch, "snapshot") else {}
            )
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
            iterator = None
            output = _ordered_route_combine(
                x,
                expert_outputs,
                ids,
                weights,
                device,
                stream,
                record_once=False,
            )
            route_count = x.shape[0] * 16
            state.calls += 1
            state.routes += route_count
            state.generic_calls += 1
            state.prefill_grouped_layers[layer] = {
                "tokens": int(x.shape[0]),
                "unique_experts": len(unique),
                "hits": len(resident),
                "misses": len(missing),
                "groups": int(math.ceil(len(missing) / max(
                    1, int(getattr(eager_batch, "group_size", 1))
                ))),
                "first_ready_ns": int(
                    batch_snapshot.get("first_ready_ns", 0)
                ),
                "all_ready_ns": int(
                    batch_snapshot.get("all_ready_ns", 0)
                ),
                "read_wait_ns": int(batch_snapshot.get("wait_ns", 0)),
                "slot_high_water": int(
                    batch_snapshot.get("slot_high_water", 0)
                ),
                "window_groups": int(
                    batch_snapshot.get("window_groups", 0)
                ),
                "completion_order": bool(
                    batch_snapshot.get("completion_order", False)
                ),
                "host_elapsed_ns": (
                    time.perf_counter_ns() - call_started_ns
                ),
                "upload_host_ns": (
                    state.upload_host_total_ns - upload_host_before
                ),
                "upload_h2d_enqueue_ns": (
                    state.upload_h2d_enqueue_ns - upload_h2d_before
                ),
            }
            return output
        except Exception as exc:
            if iterator is not None:
                close = getattr(iterator, "close", None)
                if close is not None:
                    try:
                        close()
                    except BaseException as close_exc:
                        exc = RuntimeError(
                            f"{type(exc).__name__}: {exc}; eager close failed: "
                            f"{type(close_exc).__name__}: {close_exc}"
                        )
            state.prefill_grouped_failclosed += 1
            _grouped_fail_closed(
                state, device, (stream, state.upload_stream), exc
            )


def moe_infer_grouped(
    x,
    topk_ids,
    topk_weight,
    eager_batch,
    routing_record=None,
    *,
    layer_index,
    model_key=None,
):
    """Exact one-token Top-16 CUDA MoE consuming an eager miss batch.

    ``eager_batch.eids`` must equal cache misses in original route order.
    ``iter(eager_batch)`` yields ``(eids, raw_by_eid)`` groups in that same order.
    Initial cache hits launch first while eager reads continue; miss launches then
    fill their original route slots. Final FP32 combination is identical to
    :func:`moe_infer` and remains in original route-slot order.
    """
    _validate_x(x)
    device, index = _canonical_cuda_device(x.device)
    layer = _layer_number(layer_index)
    model = _model_namespace(model_key)
    ids, weights = _validate_routes(
        x.shape[0], topk_ids, topk_weight, routing_record
    )
    if (
        x.shape[0] != 1
        or len(ids) != 1
        or len(ids[0]) != 16
        or len(set(ids[0])) != 16
    ):
        raise ValueError(
            "grouped CUDA MoE requires T=1 with 16 unique routed experts"
        )
    if not T1_FAST:
        raise CudaMoeError("grouped CUDA MoE requires K3_CUDA_T1_FAST=1")
    if not available(device):
        state = _state_for(index)
        raise CudaMoeError(state.reason or "CUDA MoE backend unavailable")
    lib = _load()
    if lib is None:
        raise CudaMoeError(_load_error or "CUDA MoE library unavailable")
    state = _state_for(index)
    _ensure_cache_budget(state, device)

    with state.lock, torch.cuda.device(device):
        if not state.enabled:
            raise CudaMoeError(state.reason or "CUDA MoE backend disabled")
        stream = torch.cuda.current_stream(device)
        state.grouped_calls += 1
        iterator = None
        try:
            route = ids[0]
            cache_keys = {
                expert: _cache_key(model, index, layer, expert)
                for expert in route
            }
            resident = {}
            missing = []
            for expert in route:
                value = state.cache.get(cache_keys[expert])
                if value is None:
                    missing.append(expert)
                else:
                    resident[expert] = value
            state.grouped_hits += len(resident)
            state.grouped_misses += len(missing)

            try:
                plan = _grouped_batch_plan(eager_batch)
            except Exception:
                state.grouped_plan_mismatches += 1
                raise
            if plan != missing:
                state.grouped_plan_mismatches += 1
                raise ValueError(
                    f"grouped eager plan {plan} != route misses {missing}"
                )
            try:
                iterator = _grouped_batch_iterator(eager_batch)
            except Exception:
                state.grouped_plan_mismatches += 1
                raise

            route_slots = {expert: slot for slot, expert in enumerate(route)}
            expert_outputs = torch.empty(
                (16, HIDDEN), dtype=torch.float32, device=device
            )
            scratch = None
            if T1_SCRATCH:
                scratch = torch.empty(
                    (2, 1, INTERMEDIATE),
                    dtype=torch.float32,
                    device=device,
                )
            if T1_RECORD_ONCE:
                _record(stream, x, expert_outputs, scratch)
            stream_pointer = _stream_ptr(stream)

            def launch(slot, resident_expert):
                stream.wait_event(resident_expert.ready_event)
                if resident_expert.upload_stream_event:
                    state.upload_waits += 1
                gate, up = _t1_gate_up(device, scratch)
                _launch_t1_expert(
                    lib,
                    stream,
                    stream_pointer,
                    resident_expert.tensor,
                    x,
                    gate,
                    up,
                    expert_outputs[slot:slot + 1],
                    expert_outputs,
                    scratch=scratch,
                    record_once=T1_RECORD_ONCE,
                )
                state.grouped_experts += 1

            # Preserve cache-get route order above, but exploit already-resident
            # experts before blocking on any eager miss group.
            for slot, expert in enumerate(route):
                resident_expert = resident.get(expert)
                if resident_expert is not None:
                    launch(slot, resident_expert)
                    state.grouped_hits_first += 1

            cursor = 0
            for item in iterator:
                try:
                    group, raw_by_eid = _grouped_batch_item(item)
                except Exception:
                    state.grouped_slot_mismatches += 1
                    raise
                expected = missing[cursor:cursor + len(group)]
                if group != expected:
                    state.grouped_slot_mismatches += 1
                    raise ValueError(
                        f"grouped eager slots {group} != expected {expected}"
                    )
                state.grouped_groups += 1
                for expert in group:
                    resident_expert = _upload_expert(
                        state, device, raw_by_eid[expert], stream
                    )
                    state.cache.put(cache_keys[expert], resident_expert)
                    launch(route_slots[expert], resident_expert)
                cursor += len(group)
            if cursor != len(missing):
                state.grouped_slot_mismatches += 1
                raise ValueError(
                    f"grouped eager iterator covered {cursor}/{len(missing)} misses"
                )
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
            iterator = None

            output = _ordered_route_combine(
                x,
                expert_outputs,
                ids,
                weights,
                device,
                stream,
                record_once=T1_RECORD_ONCE,
            )
            state.calls += 1
            state.routes += 16
            state.t1_fast_calls += 1
            if T1_SCRATCH:
                state.t1_scratch_calls += 1
            if T1_RECORD_ONCE:
                state.t1_record_once_calls += 1
            return output
        except Exception as exc:
            if iterator is not None:
                close = getattr(iterator, "close", None)
                if close is not None:
                    try:
                        close()
                    except BaseException as close_exc:
                        exc = RuntimeError(
                            f"{type(exc).__name__}: {exc}; eager close failed: "
                            f"{type(close_exc).__name__}: {close_exc}"
                        )
            _grouped_fail_closed(
                state,
                device,
                (stream, state.upload_stream),
                exc,
            )


def _storage_overlaps(*tensors) -> bool:
    ranges = []
    for tensor in tensors:
        begin = int(tensor.data_ptr())
        ranges.append(
            (begin, begin + tensor.numel() * tensor.element_size())
        )
    for left in range(len(ranges)):
        for right in range(left + 1, len(ranges)):
            a0, a1 = ranges[left]
            b0, b1 = ranges[right]
            if max(a0, b0) < min(a1, b1):
                return True
    return False


def _dequant_layout_eligible(dst, q, sc) -> bool:
    if not all(isinstance(value, torch.Tensor) for value in (dst, q, sc)):
        return False
    if dst.device.type != "cuda":
        return False
    if q.device != dst.device or sc.device != dst.device:
        return False
    if dst.dtype != torch.float32 or dst.ndim != 2 or dst.numel() <= 0:
        return False
    if q.dtype != torch.int8 or q.numel() != dst.numel():
        return False
    if sc.dtype != torch.float16 or sc.numel() != dst.shape[0]:
        return False
    if not (dst.is_contiguous() and q.is_contiguous() and sc.is_contiguous()):
        return False

    return not _storage_overlaps(dst, q, sc)


def dequant_int8_into(dst, q, sc) -> bool:
    """Dequantize row-int8 into fp32 ``dst`` on CUDA.

    ``False`` means permanent layout/dtype/device ineligibility only.  Once an
    eligible call reaches the backend, capability or native failures raise so a
    caller never permanently memoizes a transient launch failure as unsupported.
    """
    if not _dequant_layout_eligible(dst, q, sc):
        return False
    device, index = _canonical_cuda_device(dst.device)
    if not available(device):
        state = _state_for(index)
        raise CudaMoeError(state.reason or "CUDA int8 backend unavailable")
    lib = _load()
    state = _state_for(index)
    with state.lock, torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        try:
            status = lib.k3_cuda_int8_dequant(
                _ptr(q),
                _ptr(sc),
                _ptr(dst),
                dst.numel(),
                dst.shape[1],
                _stream_ptr(stream),
            )
            _native_check(lib, status, "CUDA int8 dequant")
            _record(stream, q, sc, dst)
            return True
        except Exception:
            # Dequantization is an optional, independent use of the library.
            # Its caller can retain torch dequantization without invalidating
            # correctly resident MoE experts or disabling native MoE compute.
            raise


__all__ = [
    "CudaMoeError",
    "available",
    "dequant_int8_into",
    "describe",
    "disable",
    "missing_experts",
    "moe_infer",
    "moe_infer_grouped",
    "stats",
]
