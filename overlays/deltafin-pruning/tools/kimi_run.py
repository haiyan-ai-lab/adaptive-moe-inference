#!/usr/bin/env python3
"""lazy-K3: real Kimi-K3 inference on macOS or Linux by layer-streaming.

Uses Moonshot's own modeling_kimi_linear.py (audited) with a pure-PyTorch fla shim.
Per forward pass, each of the 93 decoder layers is materialized from the local
resident-spine download, routed experts are fetched on demand (HTTP Range, disk
cached) and dequantized from MXFP4, the layer runs on the selected MPS, CUDA, or
CPU device, then its weights are freed. Router selections can optionally be logged to
router_trace.jsonl with K3_TRACE=buffered (or K3_TRACE=sync for debugging).
The published baseline is a 64 GB M1 Max; tunable choices are not dispatched
from that product name.
"""
import argparse, atexit, codecs, contextlib, functools, gc, hashlib, json, math, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))    # fla shim, k3loader, mxfp4
# modeling files imported via tools/k3pkg package

import runtime_io_telemetry  # noqa: E402

# Capture before importing torch/model code so raw evidence can distinguish
# process-lifetime reads from the narrower inference window. The helper is
# fail-open on non-Linux hosts and never substitutes rchar for read_bytes.
_RUNTIME_IO_PROCESS_START = runtime_io_telemetry.snapshot()

import runtime_platform  # noqa: E402
import packed_q8  # noqa: E402
import quality_policy  # noqa: E402
import routing_record as routing_records  # noqa: E402
import structural_pruning_policy  # noqa: E402
import row_exact_t  # noqa: E402
import self_draft  # noqa: E402
import w3_activation_capture  # noqa: E402
import numpy as np
import torch
import torch.nn as nn

torch.set_grad_enabled(False)
# Eight is the measured M1 Max default, not a cross-chip conclusion. Keep it
# stable there when available, bound the automatic choice to this process's
# effective CPUs, and retain the override for per-machine CPU/power sweeps.
TORCH_THREADS = runtime_platform.configured_cpu_workers("K3_TORCH_THREADS", 8)
torch.set_num_threads(TORCH_THREADS)

import k3loader  # noqa: E402
import importlib  # noqa: E402
import apple_silicon  # noqa: E402

from k3pkg import modeling_kimi_linear as ml
import kv_cache  # noqa: E402

kv_cache.install(ml)

CFG_JSON = json.load(open(os.path.join(ROOT, "k3-meta/config.json")))["text_config"]
Cfg = getattr(ml, "KimiLinearConfig", None)
if Cfg is None:
    Cfg = importlib.import_module("k3pkg.configuration_kimi_k3").KimiLinearConfig
config = Cfg(**CFG_JSON)
config._attn_implementation = "eager"
BASE_MOE_TOP_K = int(config.num_experts_per_token)
PRUNE_MODE = os.environ.get("K3_PRUNE_MODE", "").strip().lower()
MOE_TOP_K = quality_policy.pruning_moe_top_k(
    BASE_MOE_TOP_K, os.environ.get("K3_MOE_TOP_K"), PRUNE_MODE
)
ADAPTIVE_PRUNING = quality_policy.adaptive_pruning_config(
    BASE_MOE_TOP_K,
    os.environ.get("K3_ADAPTIVE_MIN_K"),
    os.environ.get("K3_ADAPTIVE_MASS"),
    PRUNE_MODE,
)
LAYER_AWARE_TOPK = quality_policy.layer_aware_topk_config(
    BASE_MOE_TOP_K,
    os.environ.get("K3_PRUNE_NONCRITICAL_TOP_K"),
    os.environ.get("K3_PRUNE_CRITICAL_TOPK_LAYERS"),
    PRUNE_MODE,
)
if PRUNE_MODE in {"topk", "structural_topk"}:
    # Mutate only this worktree process config. Model router reads this value.
    config.num_experts_per_token = MOE_TOP_K
elif ADAPTIVE_PRUNING is not None:
    # KimiMoEGate reads these worktree-only fields.  It retains original
    # Top-16 candidates then selects a mass-qualified subset at runtime.
    config.k3_adaptive_min_k = ADAPTIVE_PRUNING["min_k"]
    config.k3_adaptive_mass = ADAPTIVE_PRUNING["mass"]
STRUCTURAL_PLAN = structural_pruning_policy.structural_plan(
    total_layers=int(config.num_hidden_layers),
    active_layers=os.environ.get("K3_PRUNE_ACTIVE_LAYERS", "93"),
    moe_bypass_layers=os.environ.get("K3_PRUNE_MOE_BYPASS_LAYERS", "0"),
    shared_experts_kept=os.environ.get("K3_PRUNE_SHARED_EXPERTS", "2"),
    explicit_active_layers=os.environ.get("K3_PRUNE_LAYER_MASK"),
    calibration=os.environ.get("K3_PRUNE_CALIBRATE", "0") == "1",
    mode=PRUNE_MODE,
)
if PRUNE_MODE in {"structural", "structural_topk", "structural_layer_topk"} and STRUCTURAL_PLAN is None:
    raise RuntimeError("structural pruning mode did not produce a runtime plan")
H = config.hidden_size
NL = config.num_hidden_layers
PFX = "language_model.model."
_PREADV = getattr(os, "preadv", None)
# Sensible defaults, no env vars required: use the GPU when there is one, and
# use the int8 spine when it has been built. Both remain overridable.
INT8_DIR = os.path.join(ROOT, "k3-resident-int8/tensors")
APPLE_CAPS = apple_silicon.snapshot()


def _mps_available():
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def _cuda_available():
    return bool(torch.cuda.is_available())


def _resolve_device():
    requested = os.environ.get("K3_DEV")
    # Reject typos before touching MPS/CUDA. In particular, a value such as
    # "cudax" must not initialize the CUDA runtime merely because it shares a
    # prefix with a valid device.
    normalized = runtime_platform.normalize_requested_device(requested)
    mps_available = (
        _mps_available()
        if normalized is None or normalized == "mps" else False
    )
    # Preserve the established Mac path: once MPS is available, do not
    # initialize or even query an unrelated CUDA runtime.
    need_cuda = (
        not mps_available
        and (normalized is None or normalized.startswith("cuda"))
    )
    cuda_available = _cuda_available() if need_cuda else False
    cuda_count = torch.cuda.device_count() if cuda_available else 0
    spec = runtime_platform.choose_device_spec(
        requested,
        mps_available=mps_available,
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
    )
    if normalized is None:
        if spec.startswith("cuda"):
            print(
                f"[config] MPS unavailable; auto-selected {spec}",
                flush=True,
            )
        elif spec == "cpu":
            print("[config] no MPS or CUDA GPU found — running on CPU (slow)",
                  flush=True)
    return torch.device(spec)


def _device_synchronize():
    runtime_platform.synchronize_device(torch, DEV)


def _auto_spine():
    try:
        if any(f.endswith(".i8") for f in os.listdir(INT8_DIR)):
            return "int8"
    except FileNotFoundError:
        pass
    return "bf16"


DEV = _resolve_device()                                      # cpu | mps | cuda[:N]
SPINE = quality_policy.supported_spine(
    os.environ.get("K3_SPINE") or _auto_spine()
)                                                            # bf16 | int8
if SPINE == "bf16" and "K3_SPINE" not in os.environ:
    print("[config] int8 spine not found — using bf16 (2x the per-token I/O). "
          "Build it with: python tools/convert_spine_int8.py", flush=True)

MIXED = False
QUANT = SPINE == "int8"
# These old experimental controls could change near-tie tokens. The supported
# runtime now refuses them: speed work may alter scheduling and representation
# only after parity gates, never by requesting lower-quality activation math.
quality_policy.require_fp32(
    os.environ.get("K3_APPROX"), os.environ.get("K3_DTYPE")
)
# Structural, fixed-Top-K, and adaptive routes deliberately alter execution.
# FP32 arithmetic remains enforced above, but event evidence must not label
# their architectural pruning as exact.
APPROX = PRUNE_MODE in {"topk", "adaptive", "structural", "structural_topk", "structural_layer_topk"}
DT = torch.float32


def _mode_enabled(value, *, automatic):
    normalized = str(value).strip().lower()
    if normalized == "auto":
        return automatic
    if normalized in apple_silicon.TRUE_MODES:
        return True
    if normalized in apple_silicon.FALSE_MODES:
        return False
    raise ValueError("mode must be auto, on/1/true, or off/0/false")


# The raw row-int8 operator is private and backend registrations differ between
# PyTorch builds. Discover it by dispatcher + an analytically exact call at the
# real KDA projection shape; never infer CUDA/MPS/CPU support from a chip name.
_INT8_LM_HEAD_MODE = os.environ.get("K3_INT8_LM_HEAD", "auto")
_INT8_KDA_QKV_REQUESTED_EARLY = _mode_enabled(
    os.environ.get("K3_INT8_KDA_QKV", "0"),
    automatic=False,
)
_INT8_SHARED_REQUESTED_EARLY = _mode_enabled(
    os.environ.get("K3_INT8_SHARED_EXPERTS", "0"),
    automatic=False,
)
_INT8_SHARED_STAGE_SYNC_MODE = os.environ.get(
    "K3_INT8_SHARED_STAGE_SYNC", "event"
).strip().lower().replace("-", "_")
if _INT8_SHARED_STAGE_SYNC_MODE not in {"event", "mps_fifo"}:
    raise ValueError("K3_INT8_SHARED_STAGE_SYNC must be event or mps_fifo")
_INT8_KDA_STORAGE_MODE = os.environ.get(
    "K3_INT8_KDA_STORAGE", "arena"
).strip().lower()
if _INT8_KDA_STORAGE_MODE not in {"arena", "stage"}:
    raise ValueError("K3_INT8_KDA_STORAGE must be arena or stage")
_INT8_KDA_STAGE_SYNC_MODE = os.environ.get(
    "K3_INT8_KDA_STAGE_SYNC", "event"
).strip().lower().replace("-", "_")
if _INT8_KDA_STAGE_SYNC_MODE not in {"event", "mps_fifo"}:
    raise ValueError(
        "K3_INT8_KDA_STAGE_SYNC must be event or mps_fifo"
    )
_INT8_LM_HEAD_REQUESTED = _mode_enabled(
    _INT8_LM_HEAD_MODE,
    # Preserve the established, fully exercised MPS head default. CPU has
    # decisive microbench evidence but remains opt-in until a full active-path
    # Linux/CPU sequence gate lands.
    automatic=DEV.type == "mps",
)
_INT8_LM_HEAD_REQUIRED = bool(
    _INT8_LM_HEAD_REQUESTED
    and str(_INT8_LM_HEAD_MODE).strip().lower() != "auto"
)
# Keep the existing MPS int8 pilot-router default independent from the head and
# KDA switches.  The CPU path remains dense here until its variable-T router
# workload has its own crossover gate; the new CPU head/KDA paths are opt-in.
_PILOT_INT8_CAPABILITY_NEEDED = (
    DEV.type == "mps"
    and os.environ.get("K3_PILOT", "1") == "1"
    and os.environ.get("K3_PILOT_GATE_DT", "int8") == "int8"
)
_PACKED_Q8_NEEDED = (
    QUANT
    and (
        (
            DT == torch.float32
            and (
                _INT8_LM_HEAD_REQUESTED
                or _INT8_KDA_QKV_REQUESTED_EARLY
                or _INT8_SHARED_REQUESTED_EARLY
            )
        )
        or _PILOT_INT8_CAPABILITY_NEEDED
    )
)
_KDA_PROJECTION_SIZE = (
    int(config.linear_attn_config["head_dim"])
    * int(config.linear_attn_config["num_heads"])
)

# CUDA uses a project-owned packed-row INT8 kernel. Importing the bridge is
# side-effect free; capability discovery below performs the ABI and on-device
# KAT. Keep this provider separate from the later routed-MoE activation state.
_CUDA_INT8_PROVIDER = None
_CUDA_INT8_PROVIDER_IMPORT_REASON = None
if DEV.type == "cuda" and (
    _INT8_LM_HEAD_REQUESTED or _INT8_KDA_QKV_REQUESTED_EARLY
    or _INT8_SHARED_REQUESTED_EARLY
):
    try:
        import cuda_moe as _CUDA_INT8_PROVIDER  # noqa: E402
    except Exception as exc:
        _CUDA_INT8_PROVIDER_IMPORT_REASON = f"{type(exc).__name__}: {exc}"

_CUDA_INT8_DISCOVERY_KWARGS = {}
if DEV.type == "cuda":
    _CUDA_INT8_DISCOVERY_KWARGS = {
        "operator": (
            _CUDA_INT8_PROVIDER.int8_gemv
            if _CUDA_INT8_PROVIDER is not None else None
        ),
        "provider": "deltafin_native_cuda",
        "operator_name": "k3_cuda_int8_gemv",
        "require_dispatch": False,
    }

_PACKED_Q8_BACKEND = packed_q8.discover(
    torch,
    DEV,
    # Every current consumer supplies fp32 activations.  This is intentionally
    # independent of the main model dtype because the pilot router calls
    # ``h.float()`` even in approximate/fp16 runs.
    torch.float32,
    (_KDA_PROJECTION_SIZE, H),
    mode=(
        os.environ.get("K3_NATIVE_INT8", "auto")
        if _PACKED_Q8_NEEDED else "off"
    ),
    max_tokens=os.environ.get("K3_PACKED_Q8_MAX_T", "auto"),
    fusion_mode=os.environ.get("K3_INT8_QKV_FUSE", "auto"),
    **_CUDA_INT8_DISCOVERY_KWARGS,
)
# o_proj has the transposed KDA shape and consumes a different activation.
# Qualify that exact shape independently: success at [projection,H] cannot
# establish support for [H,projection] in a private backend.
_PACKED_Q8_O_BACKEND = packed_q8.discover(
    torch,
    DEV,
    torch.float32,
    (H, _KDA_PROJECTION_SIZE),
    mode=(
        os.environ.get("K3_NATIVE_INT8", "auto")
        if (
            _PACKED_Q8_NEEDED
            and _INT8_KDA_QKV_REQUESTED_EARLY
        )
        else "off"
    ),
    max_tokens=os.environ.get("K3_PACKED_Q8_MAX_T", "auto"),
    # o_proj is an independent tail projection, never a fusion group.
    fusion_mode="off",
    **_CUDA_INT8_DISCOVERY_KWARGS,
)

_LM_HEAD_INVENTORY_SHAPE = tuple(
    int(value)
    for value in k3loader.INV["language_model.lm_head.weight"]["shape"]
)
_LM_HEAD_CONFIG_SHAPE = (int(config.vocab_size), int(H))
if _LM_HEAD_INVENTORY_SHAPE != _LM_HEAD_CONFIG_SHAPE:
    raise RuntimeError(
        "lm_head shape mismatch between config and tensor inventory: "
        f"{_LM_HEAD_CONFIG_SHAPE} != {_LM_HEAD_INVENTORY_SHAPE}"
    )

_PACKED_Q8_HEAD_BACKEND = packed_q8.discover(
    torch,
    DEV,
    torch.float32,
    _LM_HEAD_INVENTORY_SHAPE,
    mode=(
        os.environ.get("K3_NATIVE_INT8", "auto")
        if (_PACKED_Q8_NEEDED and _INT8_LM_HEAD_REQUESTED)
        else "off"
    ),
    max_tokens=os.environ.get("K3_INT8_LM_HEAD_MAX_T", "1"),
    fusion_mode="off",
    **_CUDA_INT8_DISCOVERY_KWARGS,
)
# Shared experts use three real shapes per MoE layer.  Gate/up are equal;
# down is transposed.  Qualify both before the explicit direct-view path can
# replace their dense template slots.
_SHARED_GATE_NAME = (
    f"{PFX}layers.1.block_sparse_moe.shared_experts.gate_proj.weight"
)
_SHARED_UP_NAME = (
    f"{PFX}layers.1.block_sparse_moe.shared_experts.up_proj.weight"
)
_SHARED_DOWN_NAME = (
    f"{PFX}layers.1.block_sparse_moe.shared_experts.down_proj.weight"
)
_SHARED_GATE_SHAPE = tuple(int(value) for value in k3loader.INV[_SHARED_GATE_NAME]["shape"])
_SHARED_UP_SHAPE = tuple(int(value) for value in k3loader.INV[_SHARED_UP_NAME]["shape"])
_SHARED_DOWN_SHAPE = tuple(int(value) for value in k3loader.INV[_SHARED_DOWN_NAME]["shape"])
if _SHARED_GATE_SHAPE != _SHARED_UP_SHAPE:
    raise RuntimeError("shared gate/up tensor inventory shapes differ")
_PACKED_Q8_SHARED_BACKEND = packed_q8.discover(
    torch,
    DEV,
    torch.float32,
    _SHARED_GATE_SHAPE,
    mode=(
        os.environ.get("K3_NATIVE_INT8", "auto")
        if (_PACKED_Q8_NEEDED and _INT8_SHARED_REQUESTED_EARLY)
        else "off"
    ),
    # Decode is T=1/2, but input prefill must use same direct-view path until a
    # separate dense crossover is implemented and proven.  64 covers current
    # fixed benchmark prompts without silently materializing fp32 weights.
    max_tokens=os.environ.get("K3_INT8_SHARED_MAX_T", "64"),
    fusion_mode="off",
    **_CUDA_INT8_DISCOVERY_KWARGS,
)
_PACKED_Q8_SHARED_DOWN_BACKEND = packed_q8.discover(
    torch,
    DEV,
    torch.float32,
    _SHARED_DOWN_SHAPE,
    mode=(
        os.environ.get("K3_NATIVE_INT8", "auto")
        if (_PACKED_Q8_NEEDED and _INT8_SHARED_REQUESTED_EARLY)
        else "off"
    ),
    max_tokens=os.environ.get("K3_INT8_SHARED_MAX_T", "64"),
    fusion_mode="off",
    **_CUDA_INT8_DISCOVERY_KWARGS,
)
INT8_LM_HEAD = bool(
    _INT8_LM_HEAD_REQUESTED
    and QUANT
    and DT == torch.float32
    and _PACKED_Q8_HEAD_BACKEND.available
)
if _INT8_LM_HEAD_REQUESTED and not INT8_LM_HEAD:
    _head_unavailable_reason = (
        _PACKED_Q8_HEAD_BACKEND.reason
        if QUANT and DT == torch.float32
        else "requires K3_SPINE=int8 and fp32 activations"
    )
    if _CUDA_INT8_PROVIDER_IMPORT_REASON is not None:
        _head_unavailable_reason = _CUDA_INT8_PROVIDER_IMPORT_REASON
    if _INT8_LM_HEAD_REQUIRED:
        raise RuntimeError(
            "explicit K3_INT8_LM_HEAD request unavailable: "
            + str(_head_unavailable_reason)
        )
    print(
        "[lm-head] packed-int8 request unavailable: "
        + str(_head_unavailable_reason)
        + "; using dequantized dense weights",
        flush=True,
    )
PREFILL_LAST_LOGIT = os.environ.get("K3_PREFILL_LAST_LOGIT", "1") == "1"


class RouterTrace:
    """Router trace with a zero-work fast mode and one flush per model pass.

    The original hot path serialized and flushed 92 JSON records per pass.
    Performance runs now default to no tracing. ``K3_TRACE=buffered`` retains
    the records but writes them as one block after the layer walk; ``sync`` is
    the old crash-resilient, per-layer behavior.
    """

    def __init__(self, path, mode="off"):
        aliases = {"0": "off", "1": "buffered", "true": "buffered",
                   "false": "off", "on": "buffered"}
        self.mode = aliases.get(str(mode).lower(), str(mode).lower())
        if self.mode not in ("off", "buffered", "sync"):
            raise ValueError("K3_TRACE must be off, buffered, or sync")
        self._f = (open(path, "a", encoding="utf-8")
                   if self.mode != "off" else None)
        self._pending = []
        atexit.register(self.close)

    @property
    def enabled(self):
        return self._f is not None

    def record(self, step, layer, ids, weights):
        if self._f is None:
            return
        weight_rows = (weights if isinstance(weights, list)
                       else weights.view(-1).tolist())
        line = json.dumps({
            "step": step,
            "layer": layer,
            "ids": ids,
            "w": [round(x, 5) for row in weight_rows
                  for x in (row if isinstance(row, list) else [row])],
        }) + "\n"
        if self.mode == "sync":
            self._f.write(line)
            self._f.flush()
        else:
            self._pending.append(line)

    def end_pass(self):
        if self._f is not None and self._pending:
            self._f.writelines(self._pending)
            self._pending.clear()
            self._f.flush()

    def close(self):
        if self._f is not None:
            self.end_pass()
            self._f.close()
            self._f = None


TRACE = RouterTrace(
    os.environ.get("K3_TRACE_PATH", os.path.join(ROOT, "k3-meta/router_trace.jsonl")),
    os.environ.get("K3_TRACE", "off"),
)
TIMES = {"resident_io": 0.0, "expert_fetch": 0.0, "compute": 0.0, "moe_kernel": 0.0,
         "preload_wait": 0.0}   # time the main thread blocks on the preloader
LAYER_PHASE = {}


def _layer_phase_add(layer, key, value):
    if os.environ.get("K3_LAYER_IO_TELEMETRY", "0") != "1":
        return
    record = LAYER_PHASE.setdefault(int(layer), {
        "calls": 0,
        "preload_wait_s": 0.0,
        "resident_apply_s": 0.0,
        "compute_s": 0.0,
    })
    if key == "calls":
        record[key] += int(value)
    else:
        record[key] += max(0.0, float(value))


def _layer_phase_status():
    return {
        "enabled": os.environ.get("K3_LAYER_IO_TELEMETRY", "0") == "1",
        "by_layer": {
            str(layer): dict(record)
            for layer, record in sorted(LAYER_PHASE.items())
        },
    }
PROFILE = os.environ.get("K3_PROFILE", "0") == "1"
PROF = {"kda": 0.0, "mla": 0.0, "n_kda": 0, "n_mla": 0}
EVENT_SCHEMA = "deltafin.run_event.v1"


class EventLog:
    """Optional machine-readable run evidence.

    Human stdout remains useful while debugging, but it is deliberately not the
    benchmark API: formatted text used to round every phase to whole seconds and
    could not say which tokens a speculative pass emitted. Each event carries
    both wall and monotonic nanosecond clocks and is flushed before inference
    proceeds, so a failed run still leaves its last completed phase on disk.
    """

    def __init__(self, path):
        self._f = None
        if path:
            parent = os.path.dirname(os.path.abspath(path))
            os.makedirs(parent, exist_ok=True)
            self._f = open(path, "x", encoding="utf-8")

    def emit(self, event, **fields):
        if self._f is None:
            return
        rec = {
            "schema": EVENT_SCHEMA,
            "event": event,
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.perf_counter_ns(),
            **fields,
        }
        self._f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
        self._f.flush()

    @property
    def enabled(self):
        return self._f is not None

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


class LiveDecodeStats:
    """Request-local, display-only CLI throughput accounting.

    Decode throughput excludes prefill and its first output token, matching the
    public steady-decode benchmark. Durations come from the existing per-pass
    wall clock, so assistant proposal and target verification time are both
    included.
    """

    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self.prefill_ns = 0
        self.prompt_tokens = 0
        self.decode_ns = 0
        self.decode_tokens = 0

    def record_prefill(self, duration_ns, prompt_tokens):
        if not self.enabled:
            return None
        self.prefill_ns = max(0, int(duration_ns))
        self.prompt_tokens = max(0, int(prompt_tokens))
        return (
            f"[stats] prefill {self.prefill_ns / 1e9:.3f}s | "
            f"{self.prompt_tokens} prompt tokens | first output token ready"
        )

    def record_decode(self, duration_ns, emitted_tokens, uag_status=None):
        if not self.enabled:
            return None
        duration_ns = max(0, int(duration_ns))
        emitted_tokens = max(0, int(emitted_tokens))
        self.decode_ns += duration_ns
        self.decode_tokens += emitted_tokens

        seconds = self.decode_ns / 1e9
        rate = self.decode_tokens / seconds if seconds > 0 else 0.0
        seconds_per_token = (
            seconds / self.decode_tokens if self.decode_tokens else 0.0
        )
        parts = [
            f"[stats] decode {self.decode_tokens} tok / {seconds:.3f}s",
            f"{rate:.4f} tok/s",
            f"{seconds_per_token:.3f} s/token",
            f"last +{emitted_tokens} tok in {duration_ns / 1e9:.3f}s",
        ]
        if uag_status:
            accepted = int(uag_status.get("accepted_drafts", 0))
            proposed = int(uag_status.get("target_drafts", 0))
            if proposed:
                parts.append(
                    f"drafts {accepted}/{proposed} "
                    f"({accepted / proposed * 100:.0f}%)"
                )
        return " | ".join(parts)

    def final_line(self, total_model_ns):
        if not self.enabled:
            return None
        seconds = self.decode_ns / 1e9
        rate = self.decode_tokens / seconds if seconds > 0 else 0.0
        seconds_per_token = (
            seconds / self.decode_tokens if self.decode_tokens else 0.0
        )
        return (
            f"[stats] final prefill {self.prefill_ns / 1e9:.3f}s | "
            f"steady decode {self.decode_tokens} tok / {seconds:.3f}s | "
            f"{rate:.4f} tok/s | {seconds_per_token:.3f} s/token | "
            f"model total {max(0, int(total_model_ns)) / 1e9:.3f}s"
        )


class IncrementalTokenDecoder:
    """Decode K3's token bytes once while preserving UTF-8 split boundaries."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._finished = False

    def append(self, token_id):
        if self._finished:
            raise RuntimeError("cannot append after decoder.finish()")
        model = getattr(self._tokenizer, "model", None)
        if model is None or not hasattr(model, "decode_single_token_bytes"):
            # K3 always takes the byte-exact path. This keeps the helper usable
            # with a conventional tokenizer whose pieces are already Unicode.
            return self._tokenizer.decode([int(token_id)])
        raw = model.decode_single_token_bytes(int(token_id))
        return self._utf8.decode(raw, final=False)

    def finish(self):
        if self._finished:
            return ""
        self._finished = True
        return self._utf8.decode(b"", final=True)


def _performance_env():
    prefixes = ("K3_", "PYTORCH_", "OMP_", "MKL_", "VECLIB_", "METAL_", "MLX_")
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(prefixes)}


def set_param(root, dotted, tensor):
    obj = root
    parts = dotted.split(".")
    for p in parts[:-1]:
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    setattr(obj, parts[-1], nn.Parameter(tensor, requires_grad=False))


def _load_int8(full):
    """Return a dequantized fp32 tensor from the int8 spine, or ``None``."""
    op = os.path.join(INT8_DIR, full + ".i8")
    if not os.path.exists(op):
        return None
    shape = k3loader.INV[full]["shape"]
    q = torch.frombuffer(bytearray(open(op, "rb").read()), dtype=torch.int8).reshape(shape)
    sc = torch.frombuffer(bytearray(open(os.path.join(INT8_DIR, full + ".sc"), "rb").read()),
                          dtype=torch.float16).reshape(shape[0], 1)
    return (q.to(DEV).to(torch.float32) * sc.to(DEV).to(torch.float32)).to(DT)


def _load_int8_packed(full):
    """Load row-int8 weights and fp32 row scales without dequantizing.

    ``torch.from_file`` avoids materializing a second 1.17 GB Python byte string
    for the output head. The returned tensors own their device copies, so the
    short-lived CPU mappings can be dropped immediately.
    """
    op = os.path.join(INT8_DIR, full + ".i8")
    sp = os.path.join(INT8_DIR, full + ".sc")
    op_exists = os.path.exists(op)
    sp_exists = os.path.exists(sp)
    if not op_exists and not sp_exists:
        return None
    if not op_exists or not sp_exists:
        raise RuntimeError(
            f"incomplete packed-int8 tensor files for {full}"
        )
    rows, cols = k3loader.INV[full]["shape"]
    expected_q_bytes = int(rows) * int(cols)
    expected_sc_bytes = int(rows) * 2
    actual_q_bytes = os.path.getsize(op)
    actual_sc_bytes = os.path.getsize(sp)
    if actual_q_bytes != expected_q_bytes:
        raise RuntimeError(
            f"packed-int8 weight size mismatch for {full}: "
            f"{actual_q_bytes} != {expected_q_bytes}"
        )
    if actual_sc_bytes != expected_sc_bytes:
        raise RuntimeError(
            f"packed-int8 scale size mismatch for {full}: "
            f"{actual_sc_bytes} != {expected_sc_bytes}"
        )
    q = torch.from_file(
        op, shared=False, size=rows * cols, dtype=torch.int8
    ).reshape(rows, cols).to(DEV)
    sc = torch.from_file(
        sp, shared=False, size=rows, dtype=torch.float16
    ).to(device=DEV, dtype=torch.float32)
    return q, sc


def _lm_head_forward(hidden):
    """Run packed INT8 head; explicit mode never crosses over to dense."""
    global _LM_Q, _LM_SC, _LM_W, _LM_PACKED_CALLS, _LM_DENSE_CALLS
    global _LM_DENSE_CROSSOVERS, _LM_DISABLE_REASON, _LM_NATIVE_TOKENS
    global _LM_NATIVE_T1_CALLS, _LM_NATIVE_WIDE_CALLS, _LM_CHUNKED_CALLS
    global _LM_RUNTIME_FAILURES, _LM_FALLBACK_CALLS
    flat = hidden.reshape(-1, H).contiguous()
    if _LM_Q is not None:
        try:
            max_tokens = int(_PACKED_Q8_HEAD_BACKEND.max_tokens)
            if max_tokens <= 0:
                raise RuntimeError("packed-int8 head max_tokens must be positive")
            chunks = []
            for start in range(0, int(flat.shape[0]), max_tokens):
                part = flat[start:start + max_tokens].contiguous()
                output = _PACKED_Q8_HEAD_BACKEND.matmul(
                    part, _LM_Q, _LM_SC
                )
                chunks.append(output)
                _LM_PACKED_CALLS += 1
                tokens = int(part.shape[0])
                _LM_NATIVE_TOKENS += tokens
                if tokens == 1:
                    _LM_NATIVE_T1_CALLS += 1
                else:
                    _LM_NATIVE_WIDE_CALLS += 1
            if len(chunks) > 1:
                _LM_CHUNKED_CALLS += 1
                output = torch.cat(chunks, dim=0)
            else:
                output = chunks[0]
            return output.view(*hidden.shape[:-1], -1)
        except (NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
            _LM_RUNTIME_FAILURES += 1
            _LM_DISABLE_REASON = f"{type(exc).__name__}: {exc}"
            if _INT8_LM_HEAD_REQUIRED:
                raise RuntimeError(
                    "explicit packed-int8 LM head failed closed: "
                    + _LM_DISABLE_REASON
                ) from exc
            _LM_DENSE_CROSSOVERS += 1
            _LM_FALLBACK_CALLS += 1
            print(
                f"[lm-head] native int8 unavailable ({exc}); "
                "falling back to dequantized dense weights",
                flush=True,
            )
        # Materialize before dropping the owned packed tensors, so a failure
        # cannot leave the head with neither representation.
        dense = _LM_Q.to(torch.float32) * _LM_SC[:, None]
        _LM_W = dense
        _LM_Q = _LM_SC = None
    if _INT8_LM_HEAD_REQUIRED:
        raise RuntimeError(
            "explicit packed-int8 LM head has no packed resident weights"
        )
    _LM_DENSE_CALLS += 1
    return hidden @ _LM_W.T


def _lm_head_runtime_status():
    backend = _PACKED_Q8_HEAD_BACKEND.status()
    native_warps = None
    native_variant = None
    native_symbol = None
    native_telemetry_error = None
    if DEV.type == "cuda" and backend.get("provider") == "deltafin_native_cuda":
        if _CUDA_INT8_PROVIDER is None:
            native_telemetry_error = (
                _CUDA_INT8_PROVIDER_IMPORT_REASON
                or "CUDA packed-int8 provider is unavailable"
            )
        else:
            try:
                provider_stats = _CUDA_INT8_PROVIDER.stats(DEV)
                native_warps = provider_stats.get("int8_gemv_warps")
                native_variant = provider_stats.get("int8_gemv_variant")
                native_symbol = provider_stats.get("int8_gemv_symbol")
            except Exception as exc:
                native_telemetry_error = f"{type(exc).__name__}: {exc}"
    packed_weight_bytes = (
        int(_LM_Q.numel() * _LM_Q.element_size())
        if _LM_Q is not None else 0
    )
    packed_scale_bytes = (
        int(_LM_SC.numel() * _LM_SC.element_size())
        if _LM_SC is not None else 0
    )
    dense_weight_bytes = (
        int(_LM_W.numel() * _LM_W.element_size())
        if _LM_W is not None else 0
    )
    active_at_end = bool(
        INT8_LM_HEAD
        and _LM_Q is not None
        and _LM_W is None
        and _LM_PACKED_CALLS > 0
    )
    return {
        "mode": str(_INT8_LM_HEAD_MODE),
        "explicit": _INT8_LM_HEAD_REQUIRED,
        "requested": _INT8_LM_HEAD_REQUESTED,
        "eligible": INT8_LM_HEAD,
        "active_at_end": active_at_end,
        "active": active_at_end,
        "provider": backend.get("provider"),
        "operator_name": backend.get("operator_name"),
        "native_warps": native_warps,
        "native_variant": native_variant,
        "native_symbol": native_symbol,
        "native_telemetry_error": native_telemetry_error,
        "shape": backend.get("shape"),
        "max_tokens": backend.get("max_tokens"),
        "packed_resident": _LM_Q is not None,
        "dense_resident": _LM_W is not None,
        "packed_weight_bytes": packed_weight_bytes,
        "packed_scale_bytes": packed_scale_bytes,
        "dense_weight_bytes": dense_weight_bytes,
        "packed_calls": _LM_PACKED_CALLS,
        "native_calls": _LM_PACKED_CALLS,
        "native_tokens": _LM_NATIVE_TOKENS,
        "native_t1_calls": _LM_NATIVE_T1_CALLS,
        "native_wide_calls": _LM_NATIVE_WIDE_CALLS,
        "chunked_calls": _LM_CHUNKED_CALLS,
        "dense_calls": _LM_DENSE_CALLS,
        "dense_crossovers": _LM_DENSE_CROSSOVERS,
        "runtime_failures": _LM_RUNTIME_FAILURES,
        "fallback_calls": _LM_FALLBACK_CALLS,
        "disable_reason": _LM_DISABLE_REASON,
        "backend": backend,
    }


def materialize_resident(module, prefix):
    t0 = time.time()
    missing = []
    for name, p in list(module.named_parameters()):
        if ".experts." in name:
            continue  # routed experts stay meta until selected
        full = prefix + name
        t = _load_int8(full) if QUANT else None
        if t is None:
            try:
                t = k3loader.load_resident(full).to(DEV, DT)
            except KeyError:
                missing.append(full)
                continue
        set_param(module, name, t)
    TIMES["resident_io"] += time.time() - t0
    if missing:
        raise RuntimeError(f"missing resident tensors: {missing[:5]}")


def dematerialize(module):
    for name, p in list(module.named_parameters()):
        if p.device.type != "meta":
            set_param(module, name, torch.empty_like(p, device="meta"))


_TAIL = None


def _new_tail():
    tail = nn.Module()
    with torch.device("meta"):
        tail.output_attn_res_norm = ml.KimiRMSNorm(
            H, eps=config.rms_norm_eps)
        tail.output_attn_res_proj = nn.Linear(H, 1, bias=False)
        tail.norm = ml.KimiRMSNorm(H, eps=config.rms_norm_eps)
    materialize_resident(tail, PFX)
    return tail


def _tail_module():
    """Keep the tiny final norms/AttnRes projection resident across passes."""
    global _TAIL
    if _TAIL is None:
        _TAIL = _new_tail()
    return _TAIL


# --- double-buffered layer loading: a worker thread reads layer N+1's blobs
# (file I/O releases the GIL) while layer N computes; main thread does the
# tensor creation / dequant / device transfer ---------------------------------
import concurrent.futures as _cf  # noqa: E402
import spine_io  # noqa: E402

PRELOAD = os.environ.get("K3_PRELOAD", "1") == "1"
SPINE_PRELOAD_DEPTH = spine_io.parse_read_ahead_depth(
    os.environ.get("K3_SPINE_PRELOAD_DEPTH")
)
_PRELOADER = _cf.ThreadPoolExecutor(SPINE_PRELOAD_DEPTH)
_SPINE_PRELOAD_STATS = {
    "passes": 0,
    "submitted": 0,
    "completed": 0,
    "canceled": 0,
    "max_pending": 0,
}


def _spine_preload_runtime_status():
    return {
        "enabled": PRELOAD,
        "depth": SPINE_PRELOAD_DEPTH,
        **_SPINE_PRELOAD_STATS,
    }


# --- adaptive RAM budget: pin as many resident layers as this machine affords --
# budget = total RAM - OS/apps reserve (max(10GB, 18%)); ~40% of the spendable
# budget goes to pinned layers (loaded once, never freed); the rest is left to
# the page cache, which holds hot expert .bin files and self-scales with RAM.
# Template-layer buffer reuse: all KDA layers share one shape class, all MLA
# layers another. Two persistent materialized templates + copy_() per layer
# kills the MPS alloc/free churn measured at 1317 -> 288 ms/layer.
TEMPLATES = os.environ.get("K3_TEMPLATES", "1") == "1"
# A positive explicit pin request used to be silently ignored by the default
# template mode. Honor the request by selecting private per-layer modules.
# The default remains templates/no private pins on the current M1 path; larger
# machines can opt into pins without a product-name branch.
_PIN_LAYERS_RAW = os.environ.get("K3_PIN_LAYERS")
if TEMPLATES and _PIN_LAYERS_RAW not in (None, "", "0"):
    if int(_PIN_LAYERS_RAW) > 0:
        TEMPLATES = False
        print(
            "[config] K3_PIN_LAYERS requests private resident layers; "
            "disabling shared templates for this explicit experiment",
            flush=True,
        )
# The dense, KDA+MoE, and MLA+MoE templates execute serially and are populated
# immediately before use. Overlay their parameter views on one max-sized MPS
# arena instead of keeping all three allocations resident (N2).
TEMPLATE_ARENA_MODE = os.environ.get("K3_TEMPLATE_ARENA", "auto").lower()
TEMPLATE_ARENA = (
    TEMPLATES and TEMPLATE_ARENA_MODE not in apple_silicon.FALSE_MODES
)
_TEMPLATE_ARENA_STORAGE = None
_TEMPLATE_ARENA_INFO = {}

# --- fast resident-spine path (K3_FAST_SPINE=1, default off) ------------------
# Packed readinto + one H2D per layer + a bit-exact Metal dequant kernel.
# See tools/spine_fast.py for the measurements that motivate each piece.
import spine_fast  # noqa: E402

_SPINE_DEQ = spine_fast.effective_dequant_backend(DEV)
if DEV.type == "mps" and _SPINE_DEQ == "metal":
    spine_fast.metal_available()          # compile once, on the main thread
if spine_fast.FAST or _SPINE_DEQ != "torch":
    print(f"[spine] fast path: {spine_fast.describe(DEV)}", flush=True)

# N1: keep every eligible same-input KDA first-stage projection as row-int8 and
# call a capability-proven native weight-only matmul instead of dequantizing
# Q/K/V/G/F-A/B into the shared fp32 template arena. A separately shape-proven
# o_proj may use the same storage lifetime through an independent call. The
# historical QKV environment/API name is retained for compatibility.
# Capability and exception gates retain the dense path everywhere else.
# Eligibility is based on runtime capabilities, never an OS/product name.
_INT8_KDA_QKV_REQUESTED = _INT8_KDA_QKV_REQUESTED_EARLY
_INT8_KDA_QKV_REASONS = []
if SPINE != "int8":
    _INT8_KDA_QKV_REASONS.append("requires K3_SPINE=int8")
if DT != torch.float32:
    _INT8_KDA_QKV_REASONS.append("requires fp32 activations")
if not _PACKED_Q8_BACKEND.available:
    _INT8_KDA_QKV_REASONS.append(
        _PACKED_Q8_BACKEND.reason
        or "no usable packed row-int8 backend"
    )
if not TEMPLATES:
    _INT8_KDA_QKV_REASONS.append("requires shared templates")
if not spine_fast.PACK:
    _INT8_KDA_QKV_REASONS.append("requires K3_SPINE_PACK=1")
if _INT8_KDA_STORAGE_MODE == "stage":
    _stage_capable, _stage_reason = spine_fast.stage_storage_capability(
        DEV, _INT8_KDA_STAGE_SYNC_MODE
    )
    if not _stage_capable:
        _INT8_KDA_QKV_REASONS.append(
            _stage_reason or "direct staging lifetime cannot be ordered"
        )
INT8_KDA_QKV = _INT8_KDA_QKV_REQUESTED and not _INT8_KDA_QKV_REASONS


def _int8_kda_qkv_disabled(reason):
    print(
        f"[kda-qkv] native packed-int8 unavailable ({reason}); "
        "falling back to dequantized dense projections",
        flush=True,
    )


_INT8_KDA_QKV_STATE = (
    spine_fast.DynamicQ8State(_int8_kda_qkv_disabled)
    if INT8_KDA_QKV else None
)
_INT8_KDA_QKV_CONTROLLERS = []
if _INT8_KDA_QKV_REQUESTED and not INT8_KDA_QKV:
    print(
        "[kda-qkv] packed-int8 request unavailable: "
        + "; ".join(_INT8_KDA_QKV_REASONS)
        + "; using dequantized dense projections",
        flush=True,
    )
elif INT8_KDA_QKV and not _PACKED_Q8_O_BACKEND.available:
    print(
        "[kda-o] packed-int8 output projection unavailable: "
        + (
            _PACKED_Q8_O_BACKEND.reason
            or "independent output-shape canary failed"
        )
        + "; keeping o_proj dense",
        flush=True,
    )


# Shared expert gate/up/down are present in every sparse-MoE layer.  Keep their
# current int8 rows in the already-required layer upload buffer and consume them
# through native CUDA GEMV; this is exact scheduling/storage work, never an
# expert-count or precision reduction.  Explicit mode fails closed on every
# capability/lifetime gate so a benchmark cannot silently become dense.
_INT8_SHARED_REQUESTED = _INT8_SHARED_REQUESTED_EARLY
_INT8_SHARED_REASONS = []
if SPINE != "int8":
    _INT8_SHARED_REASONS.append("requires K3_SPINE=int8")
if DT != torch.float32:
    _INT8_SHARED_REASONS.append("requires fp32 activations")
if not _PACKED_Q8_SHARED_BACKEND.available:
    _INT8_SHARED_REASONS.append(
        _PACKED_Q8_SHARED_BACKEND.reason
        or "no usable shared gate/up packed backend"
    )
if not _PACKED_Q8_SHARED_DOWN_BACKEND.available:
    _INT8_SHARED_REASONS.append(
        _PACKED_Q8_SHARED_DOWN_BACKEND.reason
        or "no usable shared down packed backend"
    )
if not TEMPLATES:
    _INT8_SHARED_REASONS.append("requires shared templates")
if not spine_fast.PACK:
    _INT8_SHARED_REASONS.append("requires K3_SPINE_PACK=1")
_shared_stage_capable, _shared_stage_reason = spine_fast.stage_storage_capability(
    DEV, _INT8_SHARED_STAGE_SYNC_MODE
)
if not _shared_stage_capable:
    _INT8_SHARED_REASONS.append(
        _shared_stage_reason or "direct shared staging lifetime cannot be ordered"
    )
INT8_SHARED_EXPERTS = bool(
    _INT8_SHARED_REQUESTED and not _INT8_SHARED_REASONS
)


def _int8_shared_disabled(reason):
    print(
        f"[shared-int8] native packed-int8 disabled ({reason}); "
        "benchmark must reject this candidate",
        flush=True,
    )


_INT8_SHARED_STATE = (
    spine_fast.DynamicQ8State(_int8_shared_disabled)
    if INT8_SHARED_EXPERTS else None
)
_INT8_SHARED_CONTROLLERS = []
if _INT8_SHARED_REQUESTED and not INT8_SHARED_EXPERTS:
    raise RuntimeError(
        "explicit K3_INT8_SHARED_EXPERTS request unavailable: "
        + "; ".join(_INT8_SHARED_REASONS)
    )


def _int8_shared_runtime_status():
    state = _INT8_SHARED_STATE
    controllers = _INT8_SHARED_CONTROLLERS
    def _sum(field):
        return sum(getattr(controller, field, 0) for controller in controllers)
    return {
        "requested": _INT8_SHARED_REQUESTED,
        "eligible": INT8_SHARED_EXPERTS,
        "stage_sync_mode": _INT8_SHARED_STAGE_SYNC_MODE,
        "controllers_installed": len(controllers),
        "enabled_at_end": bool(
            INT8_SHARED_EXPERTS and state is not None and state.enabled and controllers
        ),
        "packed_project_calls": _sum("packed_project_calls"),
        "packed_operator_calls": _sum("packed_operator_calls"),
        "runtime_failures": _sum("runtime_failures"),
        "persistent_weight_bytes": _sum("persistent_weight_bytes"),
        "persistent_scale_bytes": _sum("persistent_scale_bytes"),
        "stage_bind_count": _sum("stage_bind_count"),
        "stage_bind_failures": _sum("stage_bind_failures"),
        "stage_stale_rejections": _sum("stage_stale_rejections"),
        "stage_weight_copy_bytes": _sum("stage_weight_copy_bytes"),
        "stage_scale_copy_bytes": _sum("stage_scale_copy_bytes"),
        "stage_fence_records": _sum("stage_fence_records"),
        "stage_fence_waits": _sum("stage_fence_waits"),
        "stage_fence_sync_fallbacks": _sum("stage_fence_sync_fallbacks"),
        "stage_fence_failures": _sum("stage_fence_failures"),
        "stage_release_count": _sum("stage_release_count"),
        "backend": _PACKED_Q8_SHARED_BACKEND.status(),
        "down_backend": _PACKED_Q8_SHARED_DOWN_BACKEND.status(),
        "controllers": [controller.status() for controller in controllers],
        "disable_reason": state.reason if state is not None else None,
    }


def _int8_kda_qkv_runtime_status():
    """Report what actually happened, not just the pre-build capability gate."""
    state = _INT8_KDA_QKV_STATE
    controllers = _INT8_KDA_QKV_CONTROLLERS
    packed_project_calls = sum(
        getattr(controller, "packed_project_calls", 0)
        for controller in controllers
    )
    packed_operator_calls = sum(
        getattr(controller, "packed_operator_calls", 0)
        for controller in controllers
    )
    return {
        "requested": _INT8_KDA_QKV_REQUESTED,
        "eligible": INT8_KDA_QKV,
        "storage_mode": _INT8_KDA_STORAGE_MODE,
        "stage_sync_mode": _INT8_KDA_STAGE_SYNC_MODE,
        "controllers_installed": len(controllers),
        "enabled_at_end": bool(
            INT8_KDA_QKV
            and state is not None
            and state.enabled
            and controllers
        ),
        "packed_project_calls": packed_project_calls,
        "packed_operator_calls": packed_operator_calls,
        "fused_operator_calls": sum(
            getattr(controller, "fused_operator_calls", 0)
            for controller in controllers
        ),
        "separate_operator_calls": sum(
            getattr(controller, "separate_operator_calls", 0)
            for controller in controllers
        ),
        "dense_crossover_project_calls": sum(
            getattr(controller, "dense_crossover_project_calls", 0)
            for controller in controllers
        ),
        "dense_crossover_materializations": sum(
            getattr(controller, "dense_crossover_materializations", 0)
            for controller in controllers
        ),
        "dense_crossover_releases": sum(
            getattr(controller, "dense_crossover_releases", 0)
            for controller in controllers
        ),
        "runtime_failures": sum(
            getattr(controller, "runtime_failures", 0)
            for controller in controllers
        ),
        "persistent_weight_bytes": sum(
            getattr(controller, "persistent_weight_bytes", 0)
            for controller in controllers
        ),
        "persistent_scale_bytes": sum(
            getattr(controller, "persistent_scale_bytes", 0)
            for controller in controllers
        ),
        "stage_bind_count": sum(
            getattr(controller, "stage_bind_count", 0)
            for controller in controllers
        ),
        "stage_bind_failures": sum(
            getattr(controller, "stage_bind_failures", 0)
            for controller in controllers
        ),
        "stage_stale_rejections": sum(
            getattr(controller, "stage_stale_rejections", 0)
            for controller in controllers
        ),
        "stage_weight_copy_bytes": sum(
            getattr(controller, "stage_weight_copy_bytes", 0)
            for controller in controllers
        ),
        "stage_scale_copy_bytes": sum(
            getattr(controller, "stage_scale_copy_bytes", 0)
            for controller in controllers
        ),
        "stage_fence_records": sum(
            getattr(controller, "stage_fence_records", 0)
            for controller in controllers
        ),
        "stage_fence_waits": sum(
            getattr(controller, "stage_fence_waits", 0)
            for controller in controllers
        ),
        "stage_fence_sync_fallbacks": sum(
            getattr(controller, "stage_fence_sync_fallbacks", 0)
            for controller in controllers
        ),
        "stage_fence_failures": sum(
            getattr(controller, "stage_fence_failures", 0)
            for controller in controllers
        ),
        "stage_fifo_records": sum(
            getattr(controller, "stage_fifo_records", 0)
            for controller in controllers
        ),
        "stage_fifo_reuses": sum(
            getattr(controller, "stage_fifo_reuses", 0)
            for controller in controllers
        ),
        "stage_full_shape_probes": sum(
            getattr(controller, "stage_full_shape_probes", 0)
            for controller in controllers
        ),
        "stage_full_shape_passes": sum(
            getattr(controller, "stage_full_shape_passes", 0)
            for controller in controllers
        ),
        "backend": _PACKED_Q8_BACKEND.status(),
        "o_backend": _PACKED_Q8_O_BACKEND.status(),
        "controllers": [
            controller.status() for controller in controllers
        ],
        "disable_reason": state.reason if state is not None else None,
    }


# --- attention / norm fast paths (K3_KDA_RECUR, K3_SHORTCONV, K3_COMPILE) -----
# All default to the behaviour above; see tools/attn_fast.py for the per-op
# measurements that motivate each one.
import attn_fast  # noqa: E402

attn_fast.install(ml)
if attn_fast.ACTIVE:
    print(f"[attn] {attn_fast.describe(DEV)}", flush=True)


def _ram_budget_layers():
    if TEMPLATES:
        return 0  # one shared module cannot hold different layers concurrently
    if os.environ.get("K3_PIN_LAYERS") is not None:
        return int(os.environ["K3_PIN_LAYERS"])
    explicit_budget = float(os.environ.get("K3_RAM_GB", 0))
    if explicit_budget < 0:
        raise ValueError("K3_RAM_GB must be non-negative")

    linux_memory = None
    if sys.platform.startswith("linux"):
        linux_memory = runtime_platform.linux_memory_limits()
        total_bytes = linux_memory.effective_total_bytes
    else:
        total_bytes = APPLE_CAPS.physical_memory_bytes or 0
    if not total_bytes:
        print("[ram] physical/cgroup memory limit unavailable; pinning no layers",
              flush=True)
        return 0
    total_gb = total_bytes / 2**30
    reserve = max(10.0, 0.18 * total_gb)
    reserve_bytes = int(reserve * 2**30)
    if linux_memory is not None:
        safe_bytes = runtime_platform.safe_linux_host_budget(
            linux_memory, reserve_bytes
        )
    else:
        safe_bytes = APPLE_CAPS.safe_unified_budget(
            host_reserve_bytes=reserve_bytes,
        )
    safe_gb = safe_bytes / 2**30
    if explicit_budget and linux_memory is not None:
        # An explicit target may tune within the safe envelope, but cannot
        # escape a container/cgroup limit or consume another process's RAM.
        budget = min(explicit_budget, safe_gb)
    else:
        budget = explicit_budget or safe_gb

    cuda_note = ""
    if DEV.type == "cuda":
        try:
            cuda_free, cuda_total = torch.cuda.mem_get_info(DEV)
        except (RuntimeError, TypeError) as exc:
            print(f"[ram] CUDA free-memory query failed ({exc}); "
                  "pinning no private layers", flush=True)
            return 0
        cuda_cap_gb = runtime_platform.cuda_free_memory_budget(
            cuda_free, cuda_total
        ) / 2**30
        budget = min(budget, cuda_cap_gb)
        cuda_note = (
            f", CUDA {cuda_free/2**30:.1f}/{cuda_total/2**30:.1f} GB free/total "
            f"-> {cuda_cap_gb:.1f} GB cap"
        )

    head_gb = 1.18 if INT8_LM_HEAD else (4.7 if DT == torch.float32 else 2.35)
    overhead = 8.0 + head_gb + 2.0   # process + lm_head + transients
    per_layer = (113.5 / NL) * (2 if DT == torch.float32 else 1)    # fp32=2x int8 bytes, fp16=1x
    n = max(0, int(0.4 * (budget - overhead) / per_layer))
    budget_source = (
        f"explicit budget {budget:.1f} GB (safe query: {safe_gb:.1f} GB)"
        if explicit_budget
        else f"safe budget {safe_gb:.1f} GB"
    )
    scope = "effective host/cgroup" if linux_memory is not None else "total"
    print(f"[ram] {scope} {total_gb:.0f} GB, {budget_source}{cuda_note} -> pinning "
          f"{min(n, NL)} of {NL} layers ({min(n, NL) * per_layer:.1f} GB at {DT})", flush=True)
    return min(n, NL)


PIN_N = _ram_budget_layers()


def _read_resident_bytes(module, prefix):
    out = {}
    for name, _ in module.named_parameters():
        if ".experts." in name:
            continue
        full = prefix + name
        if SPINE == "int8":
            op = os.path.join(INT8_DIR, full + ".i8")
            if os.path.exists(op):
                out[full] = ("i8", open(op, "rb").read(),
                             open(os.path.join(INT8_DIR, full + ".sc"), "rb").read())
                continue
        path = os.path.join(k3loader.RES, full)
        if os.path.exists(path):
            out[full] = ("bf16", open(path, "rb").read())
    return out


def _apply_resident(module, prefix, blobs):
    t0 = time.time()
    for name, p in list(module.named_parameters()):
        if ".experts." in name:
            continue
        full = prefix + name
        rec = blobs.get(full)
        if rec is None:
            t = k3loader.load_resident(full).to(DEV, DT)
        elif rec[0] == "i8":
            shape = k3loader.INV[full]["shape"]
            q = torch.frombuffer(bytearray(rec[1]), dtype=torch.int8).reshape(shape)
            sc = torch.frombuffer(bytearray(rec[2]), dtype=torch.float16).reshape(shape[0], 1)
            t = (q.to(DEV).to(torch.float32) * sc.to(DEV).to(torch.float32)).to(DT)
        else:
            meta = k3loader.INV[full]
            t = torch.frombuffer(bytearray(rec[1]),
                                 dtype=k3loader._DT[meta["dtype"]]).reshape(meta["shape"]).to(DEV, DT)
        set_param(module, name, t)
    TIMES["resident_io"] += time.time() - t0


# --- MoE expert lazy materialization + router trace ---------------------------
_step_ctx = {"layer": -1, "step": -1}
ADAPTIVE_ROUTE_STATS = {"calls": 0, "selected_k_sum": 0, "selected_k_min": None, "selected_k_max": 0}
_orig_moe_infer = ml.KimiSparseMoeBlock.moe_infer


FAST_MOE = os.environ.get("K3_FAST_MOE", "1") == "1"
fast_moe = runtime_platform.import_when_enabled(FAST_MOE, "fast_moe")

# --- MoE compute backend (K3_MOE=cpu|metal|cuda) -----------------------------
# cpu   : tools/fast_moe_batch.py when its native library is present, otherwise
#         tools/fast_moe.py. The batch path keeps a persistent worker ring and
#         is bit-identical; K3_CPU_MOE_BATCH=0 retains the legacy fallback.
# metal : tools/metal_moe.py, the whole layer's selected experts as one GPU
#         command buffer. Same signature, same semantics; matched the CPU path to
#         2.5e-7 on real experts. Falls back to cpu (loudly) if Metal is missing.
# cuda  : tools/cuda_moe.py after a versioned ABI/shape check and an on-device
#         known-answer test. Expert residency can then avoid both disk reads and
#         host-to-device copies. Any qualification/runtime failure disables the
#         device and replays the complete route through the established CPU path.
# K3_MOE_CHECK=N cross-checks the first N calls against the CPU kernel and raises
# on disagreement — see tools/metal_moe.py. K3_METAL_BINDLESS=0 picks the
# per-expert dispatch mode instead of the Tier-2 argument-buffer one.
_MOE_BACKEND_EXPLICIT = os.environ.get("K3_MOE")
MOE_BACKEND = runtime_platform.choose_moe_backend(
    _MOE_BACKEND_EXPLICIT, DEV.type
)
_MOE_FN = fast_moe.moe_infer_fast if fast_moe is not None else None
CPU_BATCH_ACTIVE = False
_CPU_BATCH_MODE = os.environ.get("K3_CPU_MOE_BATCH", "auto").strip().lower()
if FAST_MOE and _CPU_BATCH_MODE not in ("0", "off", "false", "no"):
    try:
        import fast_moe_batch  # noqa: E402
        workers = fast_moe_batch.pool_init()
        if workers <= 0:
            raise RuntimeError("native worker pool created no workers")
        _MOE_FN = fast_moe_batch.moe_infer_fast
        CPU_BATCH_ACTIVE = True
    except Exception as exc:
        # The batch dylib is an optional acceleration artifact. A source-only
        # checkout or a future CPU can always retain the established kernel.
        print(f"[config] persistent CPU MoE ring unavailable "
              f"({type(exc).__name__}: {exc}); using legacy CPU GEMV", flush=True)
_CPU_MOE_FN = _MOE_FN
cuda_moe = None
_CUDA_MOE_ACTIVE = False
_CUDA_MOE_FALLBACK_REPORTED = False
_CUDA_MOE_DISABLE_REASON = None
_CUDA_MODEL_KEY = f"{os.path.realpath(k3loader.RES)}:{H}:{NL}"


def _disable_cuda_moe(reason):
    """Fail closed once, retaining a complete and independently tested path."""
    global _CUDA_MOE_ACTIVE, _CUDA_MOE_FALLBACK_REPORTED
    global _CUDA_MOE_DISABLE_REASON
    global MOE_BACKEND, _MOE_FN, FAST_MOE
    _CUDA_MOE_DISABLE_REASON = str(reason)
    if cuda_moe is not None:
        try:
            cuda_moe.disable(DEV, str(reason))
        except Exception:
            pass
    _CUDA_MOE_ACTIVE = False
    MOE_BACKEND = "cpu"
    _MOE_FN = _CPU_MOE_FN
    FAST_MOE = _CPU_MOE_FN is not None
    if not _CUDA_MOE_FALLBACK_REPORTED:
        print(f"[config] CUDA MoE disabled ({reason}); "
              "falling back to the established CPU expert path", flush=True)
        _CUDA_MOE_FALLBACK_REPORTED = True


def _activate_cuda_moe():
    """Qualify the optional CUDA bridge without weakening any kill switch."""
    global cuda_moe, _MOE_FN, _CUDA_MOE_ACTIVE, FAST_MOE
    global _CUDA_MOE_DISABLE_REASON
    if not FAST_MOE:
        _disable_cuda_moe("K3_FAST_MOE=0")
    elif DEV.type != "cuda":
        _disable_cuda_moe(f"selected device is {DEV}, not CUDA")
    elif DT != torch.float32:
        # The native ABI consumes fp32. In particular, never reinterpret an
        # approximate-mode fp16 pointer as fp32.
        _disable_cuda_moe(
            f"native CUDA MoE requires fp32 input, current dtype is {DT}")
    else:
        try:
            import cuda_moe as _cuda_moe  # noqa: E402
            cuda_moe = _cuda_moe
            if not cuda_moe.available(DEV):
                raise RuntimeError(cuda_moe.describe(DEV))
            _MOE_FN = cuda_moe.moe_infer
            _CUDA_MOE_ACTIVE = True
            _CUDA_MOE_DISABLE_REASON = None
            FAST_MOE = True       # CUDA consumes raw MXFP4, never dequantized
            print(f"[config] MoE backend: {cuda_moe.describe(DEV)}", flush=True)
        except Exception as exc:
            _disable_cuda_moe(f"{type(exc).__name__}: {exc}")


if MOE_BACKEND == "cuda":
    _activate_cuda_moe()


def _cuda_moe_runtime_status():
    """Return fail-closed CUDA backend, cache, and allocator telemetry."""
    status = {
        "requested_backend": _MOE_BACKEND_EXPLICIT,
        "selected_backend": MOE_BACKEND,
        "active": bool(_CUDA_MOE_ACTIVE and MOE_BACKEND == "cuda"),
        "enabled": False,
        "reason": _CUDA_MOE_DISABLE_REASON,
        "budget_ready": False,
        "capacity": 0,
        "entries": 0,
        "calls": 0,
        "routes": 0,
    }
    if cuda_moe is not None and DEV.type == "cuda":
        try:
            status.update(cuda_moe.stats(DEV))
        except Exception as exc:
            status["telemetry_error"] = f"{type(exc).__name__}: {exc}"
    if status.get("reason") in (None, "") and _CUDA_MOE_DISABLE_REASON:
        status["reason"] = _CUDA_MOE_DISABLE_REASON
    status["group_size_requested"] = int(
        globals().get("CUDA_GROUP_SIZE", 0)
    )
    status["grouped_active"] = bool(
        globals().get("CUDA_GROUPED_ACTIVE", False)
    )
    status["prefill_grouped_requested"] = bool(
        globals().get("CUDA_PREFILL_GROUPED_REQUESTED", False)
    )
    status["prefill_grouped_active"] = bool(
        globals().get("CUDA_PREFILL_GROUPED_ACTIVE", False)
    )
    status["prefill_group_size"] = int(
        globals().get("CUDA_PREFILL_GROUP_SIZE", 0)
    )
    status["prefill_slots"] = int(
        globals().get("CUDA_PREFILL_SLOTS", 0)
    )
    fetcher = globals().get("fetch_v2")
    if fetcher is not None:
        try:
            snapshot_fetch = getattr(fetcher, "snapshot_stats", None)
            if snapshot_fetch is not None:
                status["fetch_v2"] = snapshot_fetch()
        except Exception as exc:
            status["fetch_v2_status_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
        try:
            status["cuda_direct_pread"] = (
                fetcher.cuda_direct_pread_status()
            )
        except Exception as exc:
            status["cuda_direct_pread_status_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
    if DEV.type == "cuda":
        try:
            status.update({
                "memory_allocated": int(torch.cuda.memory_allocated(DEV)),
                "memory_reserved": int(torch.cuda.memory_reserved(DEV)),
                "max_memory_allocated": int(
                    torch.cuda.max_memory_allocated(DEV)
                ),
                "max_memory_reserved": int(
                    torch.cuda.max_memory_reserved(DEV)
                ),
            })
        except Exception as exc:
            status["allocator_telemetry_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
    return status


if MOE_BACKEND == "metal":
    import metal_moe  # noqa: E402
    if metal_moe.available():
        _MOE_FN = metal_moe.moe_infer
        FAST_MOE = True          # metal consumes raw MXFP4, never dequantized
        print(f"[config] MoE backend: metal "
              f"({'bindless' if metal_moe.stats()['bindless'] else 'per-expert'}, "
              f"pin_max={metal_moe.PIN_MAX}, check={metal_moe.CHECK})", flush=True)
    else:
        MOE_BACKEND = "cpu"
        print(f"[config] K3_MOE=metal unavailable ({metal_moe.last_error()}) "
              f"— falling back to cpu", flush=True)
if CPU_BATCH_ACTIVE:
    fast_moe_batch.configure_autotune(MOE_BACKEND == "cpu")
if MOE_BACKEND == "cpu" and CPU_BATCH_ACTIVE:
    print(f"[config] CPU MoE: persistent worker ring "
          f"({fast_moe_batch.pool_threads()} threads, "
          f"{fast_moe_batch.native_isa()})", flush=True)
elif MOE_BACKEND == "cpu" and fast_moe is not None:
    print(f"[config] CPU MoE: legacy per-call worker pool "
          f"({fast_moe.native_isa()})", flush=True)

fetch_v2 = None
if os.environ.get("K3_FETCH", "v2") == "v2":
    import fetch_v2
    k3loader.fetch_experts = fetch_v2.fetch_experts  # 6.4x: coalesced + keep-alive
    fetch_v2.set_cache_observer(k3loader.register_cache_file)
    k3loader.set_runtime_stats(fetch_v2.stats)

# K3_EXPERT_READ=pread (see tools/fetch_v2.py) reads the layer's whole selected
# set through a threaded pread pool instead of demand-faulting mmap pages inside
# the GEMV kernel. K3_EXPERT_PREFETCH=1 additionally starts layer L+1's reads
# from the previous token's selections while layer L computes — separate flag,
# because it is speculative (39.7% measured recall) and costs wasted bandwidth.
PREAD = fetch_v2 is not None and fetch_v2.EXPERT_READ == "pread"
EXPERT_PREFETCH = PREAD and os.environ.get("K3_EXPERT_PREFETCH", "0") == "1"

# K3_PILOT=1 replaces that previous-token oracle with a router-lookahead
# prediction: layer L+1's router run on layer L's pre-MoE hidden state. See
# tools/pilot.py. Default 0 = nothing below changes.
import pilot  # noqa: E402
import grouped_moe  # noqa: E402

GROUPED_MOE_ACTIVE = (
    grouped_moe.enabled()
    and MOE_BACKEND == "metal"
    and PREAD
)
if grouped_moe.enabled():
    if GROUPED_MOE_ACTIVE:
        print(f"[config] grouped Metal MoE: {grouped_moe.describe()}", flush=True)
    else:
        print("[config] K3_MOE_GROUP_SIZE requested but requires "
              "K3_MOE=metal, K3_FETCH=v2, and K3_EXPERT_READ=pread; "
              "using the established path", flush=True)


def _configured_cuda_group_size():
    raw = os.environ.get("K3_CUDA_GROUP_SIZE", "0").strip().lower()
    if raw in ("", "0", "off", "false", "none"):
        return 0
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            "K3_CUDA_GROUP_SIZE must be 0/off or one of 1,2,4,8"
        ) from exc
    if value not in (1, 2, 4, 8):
        raise ValueError(
            "K3_CUDA_GROUP_SIZE must be 0/off or one of 1,2,4,8"
        )
    return value


CUDA_GROUP_SIZE = _configured_cuda_group_size()
CUDA_GROUPED_ACTIVE = bool(
    CUDA_GROUP_SIZE > 0 and _CUDA_MOE_ACTIVE and PREAD
)
if CUDA_GROUP_SIZE:
    if CUDA_GROUPED_ACTIVE:
        print(
            "[config] grouped CUDA MoE: "
            f"group_size={CUDA_GROUP_SIZE} decode_only=1 "
            "order=original-route exact=1",
            flush=True,
        )
    else:
        print(
            "[config] K3_CUDA_GROUP_SIZE requested but requires "
            "active K3_MOE=cuda, K3_FETCH=v2, and "
            "K3_EXPERT_READ=pread; using the established path",
            flush=True,
        )


def _configured_cuda_prefill_grouped():
    raw = os.environ.get("K3_CUDA_PREFILL_GROUPED", "0").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return False
    if raw in ("1", "on", "true", "yes"):
        return True
    raise ValueError("K3_CUDA_PREFILL_GROUPED must be 0 or 1")


CUDA_PREFILL_GROUPED_REQUESTED = _configured_cuda_prefill_grouped()
CUDA_PREFILL_GROUPED_ACTIVE = bool(
    CUDA_PREFILL_GROUPED_REQUESTED and _CUDA_MOE_ACTIVE and PREAD
)
CUDA_PREFILL_GROUP_SIZE = int(
    os.environ.get("K3_CUDA_PREFILL_GROUP_SIZE", "4")
)
if CUDA_PREFILL_GROUP_SIZE not in (1, 2, 4, 8):
    raise ValueError("K3_CUDA_PREFILL_GROUP_SIZE must be one of 1,2,4,8")
CUDA_PREFILL_SLOTS = int(os.environ.get("K3_CUDA_PREFILL_SLOTS", "2"))
if CUDA_PREFILL_SLOTS not in (2, 4):
    raise ValueError("K3_CUDA_PREFILL_SLOTS must be 2 or 4")
_prefill_completion_raw = os.environ.get(
    "K3_CUDA_PREFILL_COMPLETION_ORDER", "0"
).strip().lower()
if _prefill_completion_raw in ("", "0", "off", "false", "no"):
    CUDA_PREFILL_COMPLETION_ORDER = False
elif _prefill_completion_raw in ("1", "on", "true", "yes"):
    CUDA_PREFILL_COMPLETION_ORDER = True
else:
    raise ValueError("K3_CUDA_PREFILL_COMPLETION_ORDER must be 0 or 1")
if CUDA_PREFILL_GROUPED_REQUESTED:
    if CUDA_PREFILL_GROUPED_ACTIVE:
        print(
            "[config] grouped CUDA prefill MoE: "
            f"group_size={CUDA_PREFILL_GROUP_SIZE} "
            f"slots={CUDA_PREFILL_SLOTS} "
            f"completion_order={int(CUDA_PREFILL_COMPLETION_ORDER)} exact=1",
            flush=True,
        )
    else:
        print(
            "[config] K3_CUDA_PREFILL_GROUPED requested but requires "
            "active K3_MOE=cuda, K3_FETCH=v2, and "
            "K3_EXPERT_READ=pread; using the established path",
            flush=True,
        )
_LAST_SEL = {}   # layer -> ids selected for the most recent token (prefetch oracle)
_PREV_SEL = {}   # snapshot of _LAST_SEL taken when the current pass started


def prefetch_prev_token():
    """Fire-and-forget: fetch the previous token's full per-layer expert sets
    (39.7% measured next-token recall); misses stream to disk while layers compute."""
    if PREAD:
        # Under the pread path this would issue 25.8 GB of real reads from a
        # background thread, fighting the foreground layer for the same disk.
        # The per-layer K3_EXPERT_PREFETCH hook replaces it.
        return
    import threading
    snap = dict(_LAST_SEL)

    def run():
        for li in sorted(snap):
            try:
                ids = snap[li]
                if _CUDA_MOE_ACTIVE:
                    ids = cuda_moe.missing_experts(
                        li, ids, DEV, model_key=_CUDA_MODEL_KEY)
                if ids:
                    k3loader.fetch_experts(li, ids, dequant=False)
            except Exception:
                pass
    threading.Thread(target=run, daemon=True).start()


# Expert reads are the term that grows with the speculative batch: a T=D+1 pass
# reads the UNION of every position's selection, so `uniq/pos` below is the
# sublinearity factor the depth cost model turns on. 1.00 = free, T = worst case.
EXPERT_SEL = {"layer_calls": 0, "uniq": 0, "pos": 0}


def _issue_next_expert_prefetch(li):
    """Issue speculation only after this layer's demand reads have landed."""
    uncached = None
    if _CUDA_MOE_ACTIVE:
        def uncached(layer, candidates):
            try:
                return cuda_moe.missing_experts(
                    layer, candidates, DEV, model_key=_CUDA_MODEL_KEY)
            except Exception:
                # Prefetch is optional and runs before the current layer's
                # backend call. Do not change backend state here: returning
                # the full list is always safe, and the demand path remains
                # the qualification gate.
                return candidates

    if pilot.enabled() and fetch_v2 is not None:
        if uncached is None:
            pilot.issue_prefetch(li + 1, fetch_v2, pread=PREAD)
        else:
            pilot.issue_prefetch(
                li + 1, fetch_v2, pread=PREAD, filter_ids=uncached)
    elif EXPERT_PREFETCH:
        nxt = _PREV_SEL.get(li + 1)
        if nxt:
            nxt = (
                uncached(li + 1, list(nxt))
                if uncached is not None else nxt
            )
            if nxt:
                fetch_v2.prefetch_layer(li + 1, nxt)


def _slow_moe_infer(self, x, topk_ids, topk_weight, raw, ids):
    """Run the framework reference and return every expert to meta storage."""
    try:
        for e, weights in raw.items():
            ex = self.experts[e]
            for wn in ("w1", "w2", "w3"):
                # Dequantized expert tensors are born on the CPU. The reference
                # fallback must follow the resident activation to MPS/CUDA
                # rather than installing cross-device parameters.
                set_param(
                    ex,
                    wn + ".weight",
                    weights[wn].to(device=x.device, dtype=x.dtype),
                )
        return _orig_moe_infer(self, x, topk_ids, topk_weight)
    finally:
        for e in ids:
            for wn in ("w1", "w2", "w3"):
                set_param(self.experts[e], wn + ".weight",
                          torch.empty(0, device="meta"))


def moe_infer_lazy(self, x, topk_ids, topk_weight):
    li = _step_ctx["layer"]
    rows = topk_ids.tolist()                    # [positions][top_k]
    if ADAPTIVE_PRUNING is not None:
        selected = len(rows[0]) if rows else 0
        ADAPTIVE_ROUTE_STATS["calls"] += 1
        ADAPTIVE_ROUTE_STATS["selected_k_sum"] += selected
        current_min = ADAPTIVE_ROUTE_STATS["selected_k_min"]
        ADAPTIVE_ROUTE_STATS["selected_k_min"] = (
            selected if current_min is None else min(current_min, selected)
        )
        ADAPTIVE_ROUTE_STATS["selected_k_max"] = max(
            ADAPTIVE_ROUTE_STATS["selected_k_max"], selected
        )
    # Every fast raw-MXFP4 backend consumes the same ordered CPU route that
    # fetch scheduling already needs. This extends X12 to CPU expert fallback
    # on CPU/CUDA/ROCm accelerator-spine runs without any device/product branch.
    # When fast MoE is disabled, do not materialize weights here: TRACE=off and
    # the established slow expert path retain their prior zero-extra-work flow.
    routing_record = (
        routing_records.materialize(
            topk_ids, topk_weight, ids=rows)
        if FAST_MOE else None
    )
    if w3_activation_capture.CAPTURE.enabled:
        if routing_record is None:
            routing_record = routing_records.materialize(
                topk_ids, topk_weight, ids=rows
            )
        w3_activation_capture.CAPTURE.record(
            step=_step_ctx["step"],
            layer=li,
            activation=x,
            routing_record=routing_record,
        )
    flat = [e for r in rows for e in r]
    ids = sorted(set(flat))
    EXPERT_SEL["layer_calls"] += 1
    EXPERT_SEL["uniq"] += len(ids)
    EXPERT_SEL["pos"] += len(rows)
    _LAST_SEL[li] = ids
    if pilot.enabled():
        pilot.on_actual(li, rows)               # score the prediction made at li-1
    if GROUPED_MOE_ACTIVE:
        grouped = grouped_moe.try_infer(
            x, routing_record, li, fetch_v2, metal_moe)
        if grouped is not None:
            out, timing = grouped
            TIMES["expert_fetch"] += timing.get("fetch_wait_s", 0.0)
            TIMES["moe_kernel"] += timing.get("kernel_s", 0.0)
            _issue_next_expert_prefetch(li)
            TRACE.record(_step_ctx["step"], li, flat,
                         routing_record["weights"])
            return out
    cuda_route_ids = (
        [int(expert) for expert in rows[0]] if len(rows) == 1 else []
    )
    cuda_group_eligible = bool(
        CUDA_GROUPED_ACTIVE
        and _CUDA_MOE_ACTIVE
        and getattr(x, "shape", (0,))[0] == 1
        and len(cuda_route_ids) == 16
        and len(set(cuda_route_ids)) == len(cuda_route_ids)
    )
    cuda_prefill_group_eligible = bool(
        CUDA_PREFILL_GROUPED_ACTIVE
        and _CUDA_MOE_ACTIVE
        and getattr(x, "shape", (0,))[0] > 1
        and rows
        and all(len(row) == 16 for row in rows)
    )
    # The established path keeps its sorted fetch schedule. Grouped CUDA uses
    # original route order so miss admission and final cache LRU remain exactly
    # the same as the ungrouped CUDA call.
    fetch_ids = cuda_route_ids if cuda_group_eligible else ids
    if _CUDA_MOE_ACTIVE:
        try:
            fetch_ids = cuda_moe.missing_experts(
                li, fetch_ids, DEV, model_key=_CUDA_MODEL_KEY)
        except Exception as exc:
            _disable_cuda_moe(
                f"cache query failed: {type(exc).__name__}: {exc}")
            fetch_ids = ids

    route_scheduled = False

    def schedule_route_once():
        """Publish this routed layer exactly once across success or retry."""
        nonlocal route_scheduled
        if route_scheduled:
            return
        route_scheduled = True
        _issue_next_expert_prefetch(li)
        TRACE.record(
            _step_ctx["step"],
            li,
            flat,
            routing_record["weights"] if routing_record else topk_weight,
        )

    def cpu_retry(exc):
        """Disable CUDA, then refetch the complete route as ordinary raw."""
        if not _CUDA_MOE_ACTIVE:
            raise exc
        # A CUDA miss mapping may be partial or contain direct leases. Neither
        # representation is valid input to the CPU backend.
        _disable_cuda_moe(
            f"runtime failure: {type(exc).__name__}: {exc}")
        schedule_route_once()
        t_retry = time.time()
        if _CPU_MOE_FN is not None:
            retry_raw = k3loader.fetch_experts(li, ids, dequant=False)
        else:
            retry_raw = k3loader.fetch_experts(li, ids, dequant=True)
        TIMES["expert_fetch"] += time.time() - t_retry
        tk = time.time()
        if _CPU_MOE_FN is not None:
            out = _CPU_MOE_FN(
                x, topk_ids, topk_weight, retry_raw,
                routing_record=routing_record)
        else:
            out = _slow_moe_infer(
                self, x, topk_ids, topk_weight, retry_raw, ids)
        TIMES["moe_kernel"] += time.time() - tk
        return out

    def consume(raw):
        # Speculative reads start only after this layer's demand set landed.
        schedule_route_once()
        if FAST_MOE:
            try:
                # CUDA launches are asynchronous. Synchronize only while
                # profiling; direct leases use their own completion events.
                if _CUDA_MOE_ACTIVE and PROFILE:
                    _device_synchronize()
                tk = time.time()
                if _CUDA_MOE_ACTIVE:
                    out = _MOE_FN(
                        x, topk_ids, topk_weight, raw,
                        routing_record=routing_record,
                        layer_index=li,
                        model_key=_CUDA_MODEL_KEY)
                else:
                    out = _MOE_FN(
                        x, topk_ids, topk_weight, raw,
                        routing_record=routing_record)
                if _CUDA_MOE_ACTIVE and PROFILE:
                    _device_synchronize()
                TIMES["moe_kernel"] += time.time() - tk
                return out
            except Exception as exc:
                return cpu_retry(exc)
        return _slow_moe_infer(
            self, x, topk_ids, topk_weight, raw, ids)

    def consume_grouped(batch):
        if not _CUDA_MOE_ACTIVE:
            raise RuntimeError("grouped CUDA MoE became inactive")
        if PROFILE:
            _device_synchronize()
        started = time.perf_counter_ns()
        out = cuda_moe.moe_infer_grouped(
            x,
            topk_ids,
            topk_weight,
            batch,
            routing_record=routing_record,
            layer_index=li,
            model_key=_CUDA_MODEL_KEY,
        )
        if PROFILE:
            _device_synchronize()
        elapsed_ns = time.perf_counter_ns() - started
        snapshot = batch.snapshot() if hasattr(batch, "snapshot") else {}
        wait_ns = int(
            snapshot.get("wait_ns", snapshot.get("group_wait_ns", 0))
        )
        TIMES["expert_fetch"] += wait_ns / 1_000_000_000
        TIMES["moe_kernel"] += max(0, elapsed_ns - wait_ns) / 1_000_000_000
        schedule_route_once()
        return out

    def consume_prefill_grouped(batch):
        if not _CUDA_MOE_ACTIVE:
            raise RuntimeError("prefill grouped CUDA MoE became inactive")
        if PROFILE:
            _device_synchronize()
        started = time.perf_counter_ns()
        out = cuda_moe.moe_infer_prefill_grouped(
            x,
            topk_ids,
            topk_weight,
            batch,
            routing_record=routing_record,
            layer_index=li,
            model_key=_CUDA_MODEL_KEY,
        )
        if PROFILE:
            _device_synchronize()
        elapsed_ns = time.perf_counter_ns() - started
        snapshot = batch.snapshot() if hasattr(batch, "snapshot") else {}
        wait_ns = int(snapshot.get("wait_ns", 0))
        TIMES["expert_fetch"] += wait_ns / 1_000_000_000
        TIMES["moe_kernel"] += max(0, elapsed_ns - wait_ns) / 1_000_000_000
        schedule_route_once()
        return out

    t0 = time.time()
    group_batch = None
    if (
        (cuda_group_eligible or cuda_prefill_group_eligible)
        and fetch_ids
        and fetch_v2 is not None
    ):
        try:
            if cuda_group_eligible:
                group_batch = fetch_v2.begin_layer_groups_eager(
                    li, fetch_ids, CUDA_GROUP_SIZE
                )
            else:
                group_batch = fetch_v2.begin_layer_groups_windowed(
                    li,
                    fetch_ids,
                    CUDA_PREFILL_GROUP_SIZE,
                    CUDA_PREFILL_SLOTS,
                    globals().get(
                        "CUDA_PREFILL_COMPLETION_ORDER", False
                    ),
                )
        except Exception as exc:
            return cpu_retry(exc)
    if group_batch is not None:
        try:
            with group_batch:
                if cuda_group_eligible:
                    return consume_grouped(group_batch)
                return consume_prefill_grouped(group_batch)
        except Exception as exc:
            return cpu_retry(exc)

    direct_batch = None
    if _CUDA_MOE_ACTIVE and fetch_ids and fetch_v2 is not None:
        try:
            direct_attempt = fetch_v2.begin_cuda_direct_pread(
                li, fetch_ids, dequant=False
            )
        except Exception as exc:
            direct_reason = (
                f"attempt_error:{type(exc).__name__}:{exc}"
            )
        else:
            direct_reason = direct_attempt.fallback_reason
            if direct_attempt.available:
                direct_batch = direct_attempt.batch
        if direct_batch is None:
            try:
                cuda_moe.note_direct_pread_fallback(DEV, direct_reason)
            except Exception:
                # Telemetry cannot change the established fetch fallback.
                pass

    if direct_batch is not None:
        try:
            with direct_batch:
                raw = {
                    expert: direct_batch.take(expert)
                    for expert in fetch_ids
                }
                TIMES["expert_fetch"] += time.time() - t0
                return consume(raw)
        except Exception as exc:
            return cpu_retry(exc)

    raw = (
        k3loader.fetch_experts(li, fetch_ids, dequant=not FAST_MOE)
        if fetch_ids else {}
    )
    TIMES["expert_fetch"] += time.time() - t0
    return consume(raw)


def _moe_infer_routed(self, x, topk_ids, topk_weight):
    """Run the routed path with the token-axis linear split suppressed.

    Gathered expert inputs are ``[n_e, H]`` where ``n_e`` can equal T, so a
    shape test cannot tell them apart from a flattened activation.  The routed
    CUDA kernel already reduces each output element in a fixed order whatever
    the row count, so splitting it would add launches without adding exactness
    and would break the single expert-union fetch.
    """
    with row_exact_t.routed_expert_scope():
        return moe_infer_lazy(self, x, topk_ids, topk_weight)


ml.KimiSparseMoeBlock.moe_infer = _moe_infer_routed

# Adaptive Top-K is pruning-worktree-only.  k3pkg/modeling_*.py is an ignored
# shared generated symlink, so patch its gate here rather than modifying the
# frozen exact worktree.  Candidate ranking and gate weights retain upstream
# semantics; only selected routed experts change, making this approximate.
_orig_moe_gate_forward = ml.KimiMoEGate.forward


def adaptive_moe_gate_forward(self, hidden_states):
    if ADAPTIVE_PRUNING is None:
        return _orig_moe_gate_forward(self, hidden_states)
    bsz, seq_len, h = hidden_states.shape
    flat_states = hidden_states.view(-1, h)
    logits = torch.nn.functional.linear(
        flat_states.type(torch.float32), self.weight.type(torch.float32), None
    )
    if self.moe_router_activation_func == "sigmoid":
        scores = logits.sigmoid()
    elif self.moe_router_activation_func == "softmax":
        scores = logits.softmax(dim=1)
    else:
        raise NotImplementedError(
            f"insupportable scoring function for MoE gating: {self.moe_router_activation_func}"
        )
    assert not self.training
    scores = scores.view(bsz * seq_len, -1)
    scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
    if self.num_expert_group > 1 and self.num_expert_group > self.topk_group:
        group_scores = scores_for_choice.view(
            bsz * seq_len, self.num_expert_group, -1
        ).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(
            group_scores, k=self.topk_group, dim=-1, sorted=False
        )[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(
            bsz * seq_len,
            self.num_expert_group,
            self.num_experts // self.num_expert_group,
        ).reshape(bsz * seq_len, -1)
        tmp_scores = scores_for_choice.masked_fill(
            ~score_mask.bool(), float("-inf")
        )
    else:
        tmp_scores = scores_for_choice
    # Sort only in this approximate path.  Router selection uses the upstream
    # corrected-score ranking; retained mass uses raw gate scores over its
    # original Top-16 candidates, avoiding meaningless normalization across
    # all 896 independent sigmoid scores.
    _, candidate_ids = torch.topk(
        tmp_scores, k=self.top_k, dim=-1, sorted=True
    )
    candidate_weights = scores.gather(1, candidate_ids)
    candidate_mass = candidate_weights.cumsum(dim=-1) / (
        candidate_weights.sum(dim=-1, keepdim=True) + 1e-20
    )
    reached = candidate_mass >= float(ADAPTIVE_PRUNING["mass"])
    selected_per_row = reached.to(torch.int64).argmax(dim=-1) + 1
    selected_per_row = selected_per_row.clamp(
        min=int(ADAPTIVE_PRUNING["min_k"]), max=self.top_k
    )
    # CUDA/fetch ABI is rectangular. Decode has one row; prefill uses maximum
    # requested K in this pass, never dropping a route for another position.
    selected_k = int(selected_per_row.max().item())
    topk_idx = candidate_ids[:, :selected_k]
    topk_weight = candidate_weights[:, :selected_k]
    if selected_k > 1 and self.moe_renormalize:
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_idx, topk_weight * self.routed_scaling_factor


if ADAPTIVE_PRUNING is not None:
    ml.KimiMoEGate.forward = adaptive_moe_gate_forward


class _LayerAwareTopKRuntime:
    """Trim only noncritical layers from upstream Top-16 routes."""

    def __init__(self, config):
        self.default_k = int(config["default_k"])
        self.critical_layers = set(config["critical_layers"])
        self.max_k = int(config["max_k"])
        self.calls_by_layer = {}
        self.routes_by_k = {}

    def select(self, gate, routed):
        ids, weights = routed
        layer = int(_step_ctx.get("layer", -1))
        selected = self.max_k if layer in self.critical_layers else self.default_k
        if int(ids.shape[-1]) != self.max_k:
            raise RuntimeError("layer-aware gate did not receive upstream Top-16")
        self.calls_by_layer[layer] = self.calls_by_layer.get(layer, 0) + 1
        self.routes_by_k[selected] = self.routes_by_k.get(selected, 0) + int(ids.shape[0])
        if selected == self.max_k:
            return ids, weights
        ids = ids[:, :selected]
        weights = weights[:, :selected]
        if selected > 1 and gate.moe_renormalize:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            # Upstream gate already applied this factor.  Renormalization
            # cancels it, so restore exactly one copy.  Without
            # renormalization, preserve upstream-scaled weights unchanged.
            weights = weights * gate.routed_scaling_factor
        return ids, weights

    def status(self):
        return {
            "active": True,
            "default_k": self.default_k,
            "critical_layers": sorted(self.critical_layers),
            "max_k": self.max_k,
            "calls_by_layer": {str(k): v for k, v in sorted(self.calls_by_layer.items())},
            "routes_by_k": {str(k): v for k, v in sorted(self.routes_by_k.items())},
        }


LAYER_AWARE_TOPK_RUNTIME = None
if LAYER_AWARE_TOPK is not None:
    LAYER_AWARE_TOPK_RUNTIME = _LayerAwareTopKRuntime(LAYER_AWARE_TOPK)
    _layer_aware_gate_forward = ml.KimiMoEGate.forward

    def layer_aware_moe_gate_forward(self, hidden_states):
        return LAYER_AWARE_TOPK_RUNTIME.select(
            self, _layer_aware_gate_forward(self, hidden_states)
        )

    ml.KimiMoEGate.forward = layer_aware_moe_gate_forward

# Router lookahead hooks the MoE block's entry, which is the one point in the
# graph that sits after layer L's attention and before any expert read.
_orig_moe_forward = ml.KimiSparseMoeBlock.forward


def moe_forward_pilot(self, hidden_states):
    if pilot.enabled():
        pilot.on_moe_entry(self, hidden_states, _step_ctx["layer"])
    return _orig_moe_forward(self, hidden_states)


ml.KimiSparseMoeBlock.forward = moe_forward_pilot

# Structural pruning is an explicit approximate, pruning-worktree-only layer
# around the existing pilot wrapper.  It never mutates model config or files:
# whole-layer skips happen in forward_pass before spine I/O, while this hook
# handles MoE-only bypass and shared-expert masking for active decoder layers.
import structural_pruning_runtime  # noqa: E402
STRUCTURAL_RUNTIME = structural_pruning_runtime.install(
    ml, STRUCTURAL_PLAN, _step_ctx
)

# --- multi-token speculation (K3_SPEC_DEPTH, default 1 = unchanged) -----------
# Drafts D tokens and verifies all D+1 positions in ONE forward pass, so the
# 53 GB spine read is amortised over up to D+1 emitted tokens. The hooks below
# are inert while capture is disarmed, which is always the case at depth 1 and
# during prefill. See tools/spec_decode.py for the partial-accept rollback
# argument (the crux) and the numerics-parity note.
import spec_decode  # noqa: E402
import spec_value_audit  # noqa: E402

spec_decode.install(ml, lambda: _step_ctx["layer"],
                    conv_kernel_size=config.linear_attn_config["short_conv_kernel_size"],
                    compiled=attn_fast.COMPILE != "0")
_SPEC_ACTIVE_LAYER_IDS = (
    tuple(STRUCTURAL_PLAN.active_layers)
    if STRUCTURAL_PLAN is not None else tuple(range(NL))
)
_EXPECTED_KDA_LAYER_IDS = tuple(
    i for i in _SPEC_ACTIVE_LAYER_IDS if config.is_kda_layer(i)
)
_EXPECTED_MLA_LAYER_IDS = tuple(
    i for i in _SPEC_ACTIVE_LAYER_IDS if not config.is_kda_layer(i)
)
_SPEC_AUDIT_MODE = os.environ.get("K3_SPEC_AUDIT", "auto").strip().lower()
if _SPEC_AUDIT_MODE not in {"auto", "0", "1", "false", "true", "off", "on"}:
    raise ValueError("K3_SPEC_AUDIT must be auto, on/1/true, or off/0/false")
_SPEC_VERIFIER_EVENTS = []
_SPEC_ORACLE = None
_SPEC_EVIDENCE_ENABLED = False
_SPEC_SKIP_FIRST_STEPS = int(
    os.environ.get("K3_DSPARK_SKIP_FIRST_STEPS", "0")
)
_TRACE_LAYER_ENV = os.environ.get("K3_DSPARK_TRACE_LAYER")
_TRACE_LAYER = (
    int(_TRACE_LAYER_ENV) if _TRACE_LAYER_ENV not in (None, "") else None
)
_ENV_TRUE = {"1", "true", "on", "yes", "enabled"}
_ENV_FALSE = {"0", "false", "off", "no", "disabled", ""}


def _env_flag(name, default=False):
    raw = os.environ.get(name, "1" if default else "0").strip().lower()
    if raw in _ENV_TRUE:
        return True
    if raw in _ENV_FALSE:
        return False
    raise ValueError(
        f"{name} must be one of "
        "1/true/on/yes/enabled or 0/false/off/no/disabled"
    )


def _self_draft_config():
    """Parse explicit layer-subset proposal config; target remains full K3."""
    raw = os.environ.get("K3_SELF_DRAFT_LAYERS", "").strip()
    if not raw:
        return None
    try:
        layers = tuple(sorted({
            int(token.strip())
            for token in raw.split(",")
            if token.strip()
        }))
        depth = int(os.environ.get("K3_SELF_DRAFT_DEPTH", "3"))
    except ValueError as exc:
        raise ValueError(
            "K3_SELF_DRAFT_LAYERS and K3_SELF_DRAFT_DEPTH must be integers"
        ) from exc
    if not layers:
        raise ValueError("K3_SELF_DRAFT_LAYERS cannot be empty")
    if layers[0] < 0 or layers[-1] >= NL:
        raise ValueError("K3_SELF_DRAFT_LAYERS contains an invalid layer")
    if depth < 1 or depth > MAX_EXACT_DRAFTS:
        raise ValueError(
            f"K3_SELF_DRAFT_DEPTH must be between 1 and {MAX_EXACT_DRAFTS}"
        )
    if not _env_flag("K3_SPEC", default=True):
        raise ValueError("K3 self-draft requires K3_SPEC=1")
    return {
        "type": "layer_subset_self_draft",
        "active_layers": layers,
        "skipped_layers": tuple(
            layer for layer in range(NL) if layer not in layers
        ),
        "depth": depth,
        "target_layers": NL,
        "target_top_k": MOE_TOP_K,
        "weight_sharing": True,
        "independent_state": True,
    }


def _spec_audit_enabled():
    if _SPEC_AUDIT_MODE in {"1", "true", "on"}:
        return True
    if _SPEC_AUDIT_MODE in {"0", "false", "off"}:
        return False
    return bool(
        spec_decode.enabled()
        or os.environ.get("K3_SPEC_ORACLE_MANIFEST")
    )


def _spec_runtime_status(verifier_events=None):
    oracle = globals().get("_SPEC_ORACLE")
    oracle_status = oracle.status() if oracle is not None else None
    return {
        "depth": int(spec_decode.DEPTH),
        "rollback": str(spec_decode.ROLLBACK),
        "audit": _spec_audit_enabled(),
        "value_audit": spec_value_audit.enabled(),
        "expected_kda_layers": len(_EXPECTED_KDA_LAYER_IDS),
        "expected_mla_layers": len(_EXPECTED_MLA_LAYER_IDS),
        "stats": dict(spec_decode.STATS),
        "oracle": oracle_status,
        "verifier_events": (
            list(verifier_events) if verifier_events is not None else []
        ),
    }


def _spec_exactness_config():
    source = k3loader.model_source
    shortconv_modules = attn_fast._fla_modules
    shortconv_requested = str(attn_fast.SHORTCONV)
    shortconv_resolved = str(
        shortconv_modules.resolve_shortconv_mode(
            DEV, shortconv_requested
        )
    )
    shortconv_auto_max_t = (
        int(shortconv_modules.shortconv_auto_max_t(DEV))
        if shortconv_requested == "auto" else None
    )
    shortconv_effective = {}
    for token_count in (1, 2, 4, 8):
        use_mulsum = bool(
            shortconv_resolved == "mulsum"
            and (
                shortconv_requested != "auto"
                or token_count <= shortconv_auto_max_t
            )
        )
        shortconv_effective[f"t{token_count}"] = (
            "mulsum" if use_mulsum else "conv1d"
        )
    return {
        "schema": "deltafin.spec-exactness-config.v1",
        "model_repository": source.MODEL_REPOSITORY,
        "model_revision": source.MODEL_REVISION,
        "model_inventory_sha256": (
            "sha256:" + source.PINNED_INVENTORY_SHA256
        ),
        "model_config_sha256": "sha256:" + hashlib.sha256(
            json.dumps(
                CFG_JSON, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest(),
        "device_type": DEV.type,
        "spine": SPINE,
        "dtype": str(DT),
        "approx": bool(APPROX),
        "moe_top_k": int(MOE_TOP_K),
        "num_routed_experts": int(config.num_experts),
        "num_shared_experts": int(config.num_shared_experts),
        "moe_backend": str(MOE_BACKEND),
        "cuda_moe_active": bool(_CUDA_MOE_ACTIVE),
        "int8_lm_head_requested": bool(_INT8_LM_HEAD_REQUESTED),
        "int8_lm_head": bool(INT8_LM_HEAD),
        "int8_lm_head_backend": {
            key: _PACKED_Q8_HEAD_BACKEND.status().get(key)
            for key in (
                "provider",
                "operator_name",
                "shape",
                "max_tokens",
                "require_dispatch",
                "canary",
            )
        },
        "int8_kda_qkv_requested": bool(_INT8_KDA_QKV_REQUESTED),
        "int8_kda_qkv": bool(INT8_KDA_QKV),
        "int8_kda_storage": str(_INT8_KDA_STORAGE_MODE),
        "int8_kda_stage_sync": str(_INT8_KDA_STAGE_SYNC_MODE),
        "spine_preload": bool(PRELOAD),
        "spine_preload_depth": int(SPINE_PRELOAD_DEPTH),
        "attention_recur": str(attn_fast.RECUR),
        "attention_shortconv": shortconv_requested,
        "attention_shortconv_resolved": shortconv_resolved,
        "attention_shortconv_auto_max_t": shortconv_auto_max_t,
        "attention_shortconv_effective": shortconv_effective,
        "attention_compile": str(attn_fast.COMPILE),
        "attention_compile_mode": str(attn_fast.COMPILE_MODE),
        "mla_cpu_sdpa_requested": bool(attn_fast.CPU_SDPA_REQUESTED),
        "mla_cpu_sdpa_installed": bool(
            getattr(attn_fast, "_CPU_SDPA_INSTALLED", False)
        ),
        "mla_query_alias_requested": bool(
            attn_fast.MLA_QUERY_ALIAS_REQUESTED
        ),
        "mla_query_alias_installed": bool(
            getattr(attn_fast, "_MLA_QUERY_ALIAS_INSTALLED", False)
        ),
        "cuda_group_size": int(CUDA_GROUP_SIZE),
    }


def _load_spec_oracle(input_token_ids, *, chat, max_new):
    """Load one explicit CLI-only deterministic case; default does no I/O."""
    path = os.environ.get("K3_SPEC_ORACLE_MANIFEST")
    case_id = os.environ.get("K3_SPEC_ORACLE_CASE")
    if bool(path) != bool(case_id):
        raise ValueError(
            "K3_SPEC_ORACLE_MANIFEST and K3_SPEC_ORACLE_CASE must be set together"
        )
    if not path:
        return None
    if not _env_flag("K3_SPEC", default=True):
        raise ValueError("exact-spec oracle requires K3_SPEC=1")
    if os.environ.get("K3_UAG_DRAFT", "auto").strip().lower() not in {
        "0", "false", "off", "no", "disabled", ""
    }:
        raise ValueError("exact-spec oracle requires explicit K3_UAG_DRAFT=off")
    if CUDA_GROUP_SIZE != 0:
        raise ValueError("exact-spec oracle requires K3_CUDA_GROUP_SIZE=0")
    if _SPEC_AUDIT_MODE in {"0", "false", "off"}:
        raise ValueError("exact-spec oracle cannot disable K3_SPEC_AUDIT")
    if DEV.type != "cuda":
        raise ValueError("exact-spec whole-model oracle requires K3_DEV=cuda")
    if MOE_BACKEND != "cuda" or not _CUDA_MOE_ACTIVE:
        raise ValueError(
            "exact-spec oracle requires active CUDA MoE backend; "
            f"selected={MOE_BACKEND!r}, active={bool(_CUDA_MOE_ACTIVE)}"
        )
    if (
        APPROX
        or DT != torch.float32
        or MOE_TOP_K != 16
        or int(config.num_experts) != 896
        or int(config.num_shared_experts) != 2
    ):
        raise ValueError(
            "exact-spec oracle requires fp32, approximation off, Top-16, "
            "896 routed and 2 shared experts"
        )
    import spec_exact_oracle

    runtime = spec_exact_oracle.load_case(
        path,
        case_id=case_id,
        rollback=spec_decode.ROLLBACK,
        vocab_size=int(config.vocab_size),
    )
    status = runtime.status()
    if int(spec_decode.DEPTH) != int(status["requested_d"]):
        raise ValueError(
            "K3_SPEC_DEPTH exact mismatch for oracle case: "
            f"expected {status['requested_d']}, got {spec_decode.DEPTH}"
        )
    runtime.validate_request(
        input_token_ids,
        chat=bool(chat),
        max_new=max_new,
        exactness_config=_spec_exactness_config(),
    )
    return runtime


def _compare_operand_trace(layer, wide_trace, oracle_parts):
    """Name the first (operand, token position) whose bits differ.

    `wide_trace` holds one digest list per operand, indexed by token position.
    `oracle_parts` holds one whole trace per control pass, each covering a
    single position, so the k-th part supplies position k.

    Fail-closed: an operand that cannot be paired is reported, not skipped.
    Skipping made an unpaired operand read exactly like a matching one, which
    is how two probe defects survived this comparator; a `first_divergent` of
    None then meant "nothing differed" and "nothing was compared" alike.
    """
    wide_trace = list(wide_trace or ())
    oracle_parts = [list(part) for part in (oracle_parts or ())]
    errors = []
    if not wide_trace:
        errors.append("pass recorded no operands")
    if not oracle_parts:
        errors.append("no control pass to compare against")
    wide_names = [name for name, _ in wide_trace]
    for index, part in enumerate(oracle_parts):
        names = [name for name, _ in part]
        if names != wide_names:
            errors.append(
                f"control pass {index} recorded a different operand sequence"
            )
    merged = []
    for index, (name, _rows) in enumerate(wide_trace):
        rows = []
        for part_index, part in enumerate(oracle_parts):
            if index >= len(part) or part[index][0] != name:
                continue
            digests = part[index][1]
            if len(digests) != 1:
                errors.append(
                    f"{name}: control pass {part_index} recorded "
                    f"{len(digests)} positions, expected 1"
                )
                continue
            rows.append(digests[0])
        merged.append((name, rows))
    first = None
    for (name, wide_rows), (_, oracle_rows) in zip(wide_trace, merged):
        if not wide_rows:
            errors.append(f"{name}: pass recorded no digest")
            continue
        if len(oracle_rows) != len(oracle_parts):
            errors.append(
                f"{name}: paired {len(oracle_rows)} of "
                f"{len(oracle_parts)} control passes"
            )
            continue
        if name.endswith("_final") or (
            name.endswith("_conv1d.out[1]")
            and any(part in name for part in (".q_", ".k_", ".v_"))
        ):
            # The pass reports the state after all T positions; the controls
            # report one state each, so their last one is the comparable value.
            if wide_rows[-1] != oracle_rows[-1]:
                first = {"operand": name, "position": len(oracle_rows) - 1}
                break
            continue
        if name.endswith("initial_state"):
            # A wide recurrent call receives one state at the transaction
            # boundary.  Consecutive T=1 controls naturally receive an evolved
            # state after position 0, so only the first control is comparable.
            if wide_rows[0] != oracle_rows[0]:
                first = {"operand": name, "position": 0}
                break
            continue
        if len(wide_rows) == 1:
            # No token axis: one value every control pass must agree with.
            for position, row in enumerate(oracle_rows):
                if row != wide_rows[0]:
                    first = {"operand": name, "position": position}
                    break
        elif len(wide_rows) < len(oracle_rows):
            errors.append(
                f"{name}: pass recorded {len(wide_rows)} positions, "
                f"controls recorded {len(oracle_rows)}"
            )
            continue
        else:
            # A partial accept rebuilds only the committed prefix.  Extra wide
            # rows are rejected drafts and intentionally have no T=1 control.
            for position, (lhs, rhs) in enumerate(
                zip(wide_rows[:len(oracle_rows)], oracle_rows)
            ):
                if lhs != rhs:
                    first = {"operand": name, "position": position}
                    break
        if first is not None:
            break
    if errors:
        # A pairing this comparator could not complete certifies nothing --
        # including any divergence it did find -- so surface the probe failure
        # itself as the finding rather than a bit-level verdict.
        first = {"operand": "<probe-error>", "position": -1}
    return {
        "layer": layer,
        "first_divergent": first,
        "trusted": not errors,
        "probe_errors": errors,
        "wide": wide_trace,
        "oracle": merged,
    }


def _validate_spec_oracle_step(
    runtime,
    evidence,
    tail_index,
    committed_prefix,
):
    """Reject target evidence that differs from selected manifest case."""
    source = evidence.get("source")
    status = runtime.status()

    if source == "oracle-tail":
        expected_tail = status["expected_tail_token_ids"]
        actual_tokens = evidence.get("committed_emitted_token_ids")
        if not isinstance(actual_tokens, list) or len(actual_tokens) != 1:
            raise RuntimeError(
                "oracle tail step must commit exactly one token, got "
                f"{actual_tokens!r}"
            )
        if (
            tail_index < len(expected_tail)
            and actual_tokens[0] != expected_tail[tail_index]
        ):
            raise RuntimeError(
                f"oracle tail token {tail_index} exact mismatch: expected "
                f"{expected_tail[tail_index]!r}, got {actual_tokens[0]!r}"
            )
        _validate_spec_oracle_prefix(runtime, committed_prefix)
        return tail_index + 1
    if source != "oracle":
        raise RuntimeError(f"unexpected exact-spec evidence source: {source!r}")
    expected = {
        "requested_d": status["requested_d"],
        "actual_d": status["requested_d"],
        "actual_verify_t": status["verify_t"],
        "accepted_drafts": status["expected_accepted_drafts"],
        "committed_accepted_drafts": status["expected_accepted_drafts"],
        "emitted_token_ids": status["expected_emitted_token_ids"],
        "committed_emitted_token_ids": status[
            "expected_emitted_token_ids"
        ],
    }
    for field, wanted in expected.items():
        actual = evidence.get(field)
        if type(actual) is not type(wanted) or actual != wanted:
            raise RuntimeError(
                f"oracle {field} exact mismatch: "
                f"expected {wanted!r}, got {actual!r}"
            )
    if status.get("used") is not True:
        raise RuntimeError("oracle case was not marked used after verifier")
    _validate_spec_oracle_prefix(runtime, committed_prefix)
    return tail_index


def _validate_spec_oracle_prefix(runtime, committed_prefix):
    expected = runtime.status()["expected_completion_token_ids"]
    wanted = expected[:len(committed_prefix)]
    if len(committed_prefix) > len(expected) or committed_prefix != wanted:
        raise RuntimeError(
            "oracle completion_token_ids exact mismatch: expected prefix "
            f"{wanted!r}, got {committed_prefix!r}"
        )


def _validate_spec_oracle_completion(runtime, generated, tail_count):
    status = runtime.status()
    expected = status["expected_completion_token_ids"]
    if len(generated) != len(expected):
        raise RuntimeError(
            "oracle completion length exact mismatch: expected "
            f"{len(expected)}, got {len(generated)}"
        )
    if generated != expected:
        raise RuntimeError(
            "oracle completion_token_ids exact mismatch: expected "
            f"{expected!r}, got {generated!r}"
        )
    expected_tail = status["expected_tail_token_ids"]
    if tail_count < len(expected_tail):
        raise RuntimeError(
            "oracle tail evidence incomplete: expected at least "
            f"{len(expected_tail)} T1 steps, got {tail_count}"
        )
    if status.get("used") is not True:
        raise RuntimeError("oracle case completed without verifier use")


if spec_decode.enabled():
    print(f"[spec] {spec_decode.describe()}", flush=True)

def _pilot_load(full):
    """The resident loader the layer templates use — so a cached gate is the
    exact tensor the model routes with (int8-dequantized under K3_SPINE=int8)."""
    t = _load_int8(full) if QUANT else None
    if t is None:
        t = k3loader.load_resident(full).to(DEV, DT)
    return t


# --- embeddings via memmap (row reads only) -----------------------------------
class LazyEmbed:
    """bf16 embedding rows from a persistent local fd, else HTTP Range."""
    NAME = PFX + "embed_tokens.weight"

    def __init__(self):
        self.path = os.path.join(ROOT, "k3-resident/tensors", self.NAME)
        self.meta = k3loader.INV[self.NAME]
        self.rowbytes = H * 2
        self._fd = None
        self._ensure_fd()

    def _ensure_fd(self):
        if self._fd is None:
            try:
                self._fd = os.open(self.path, os.O_RDONLY)
            except FileNotFoundError:
                pass
        return self._fd

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __del__(self):
        try:
            self.close()
        except OSError:
            pass

    def _local_rows(self, tids):
        """Read sorted unique ids, coalescing adjacent rows into one pread."""
        rows = {}
        uniq = sorted(set(tids))
        i = 0
        while i < len(uniq):
            j = i + 1
            while j < len(uniq) and uniq[j] == uniq[j - 1] + 1:
                j += 1
            first, count = uniq[i], j - i
            want = count * self.rowbytes
            data = os.pread(self._fd, want, first * self.rowbytes)
            if len(data) != want:
                raise IOError(f"short embedding read {len(data)}/{want}")
            for k, tid in enumerate(uniq[i:j]):
                lo = k * self.rowbytes
                rows[tid] = data[lo:lo + self.rowbytes]
            i = j
        return b"".join(rows[tid] for tid in tids)

    def _local_row_buffer(self, tid):
        """Read one row directly into its final mutable tensor owner.

        ``pread`` returns immutable bytes, which the frombuffer handoff must
        copy into a bytearray. macOS and Linux expose ``preadv``; filling that
        bytearray in place removes the common T=1 copy. The loop retains the
        old error contract and completes a positive partial read.
        """
        if _PREADV is None:
            return None
        result = bytearray(self.rowbytes)
        view = memoryview(result)
        done = 0
        while done < self.rowbytes:
            count = _PREADV(
                self._fd,
                [view[done:]],
                tid * self.rowbytes + done,
            )
            if count <= 0:
                raise IOError(
                    f"short embedding read {done}/{self.rowbytes}"
                )
            done += count
        return result

    def _row(self, tid):
        if self._ensure_fd() is not None:
            buf = os.pread(self._fd, self.rowbytes, tid * self.rowbytes)
            if len(buf) != self.rowbytes:
                raise IOError(f"short embedding read {len(buf)}/{self.rowbytes}")
            return buf
        m = self.meta
        start = 8 + m["hlen"] + m["offsets"][0] + tid * self.rowbytes
        import urllib.request
        req = urllib.request.Request(
            k3loader.BASE + m["shard"],
            headers={"Range": f"bytes={start}-{start+self.rowbytes-1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def __call__(self, ids):
        tids = [int(t) for t in ids]
        local = self._ensure_fd() is not None
        owner = (
            self._local_row_buffer(tids[0])
            if local and len(tids) == 1
            else None
        )
        if owner is None:
            buf = (
                self._local_rows(tids)
                if local
                else b"".join(self._row(tid) for tid in tids)
            )
            owner = bytearray(buf)
        t = torch.frombuffer(owner, dtype=torch.bfloat16).reshape(len(tids), H)
        return t.to(DEV, DT).unsqueeze(0)  # [1, T, H]

    def batch(self, rows):
        """Load an equal-length token batch as ``[B, T, H]``.

        This is deliberately separate from ``__call__`` so existing callers
        cannot accidentally reinterpret a flat token list as a batch. One
        coalesced read over the flattened rows also preserves the same local
        embedding ownership and dtype contract as single-request generation.
        """
        normalized = [[int(token) for token in row] for row in rows]
        if not normalized or not normalized[0]:
            raise ValueError("embedding batch must contain non-empty rows")
        width = len(normalized[0])
        if any(len(row) != width for row in normalized):
            raise ValueError("embedding batch rows must have equal length")
        flat = [token for row in normalized for token in row]
        return self(flat).reshape(len(normalized), width, H)


def build_layers():
    global _INT8_KDA_QKV_CONTROLLERS, _INT8_SHARED_CONTROLLERS
    layers = []
    if not TEMPLATES:
        with torch.device("meta"):
            for i in range(NL):
                layers.append(ml.KimiDecoderLayer(config, i).eval())
        return layers
    with torch.device("meta"):
        l0 = ml.KimiDecoderLayer(config, 0).eval()        # dense KDA (unique shape)
        tpl_kda = ml.KimiDecoderLayer(config, 1).eval()   # KDA + MoE class
        tpl_mla = ml.KimiDecoderLayer(config, 3).eval()   # MLA + MoE class
    if INT8_KDA_QKV and _INT8_KDA_QKV_STATE.enabled:
        installed = []
        try:
            # The reusable KDA template executes 68 layers per pass. Layer 0
            # executes once and stays on the dense fallback: giving it another
            # 337.7 MiB packed arena is a poor memory/I/O trade, while attempting
            # to register one MPS arena on both modules caused the original
            # full-model candidate to disable itself before its first call.
            # A future backend with an explicitly supported shared-storage
            # contract can reconsider layer 0 independently.
            if tpl_kda.is_linear_attn:
                installed.append(
                    spine_fast.install_dynamic_q8_qkv(
                        tpl_kda,
                        DEV,
                        _INT8_KDA_QKV_STATE,
                        _PACKED_Q8_BACKEND,
                        o_backend=(
                            _PACKED_Q8_O_BACKEND
                            if _PACKED_Q8_O_BACKEND.available
                            else None
                        ),
                        storage_mode=_INT8_KDA_STORAGE_MODE,
                        stage_sync_mode=_INT8_KDA_STAGE_SYNC_MODE,
                    )
                )
        except (RuntimeError, ValueError, MemoryError) as exc:
            for controller in reversed(installed):
                controller.uninstall()
            _INT8_KDA_QKV_STATE.disable(exc)
        else:
            _INT8_KDA_QKV_CONTROLLERS = installed
            packed_bytes = sum(
                controller.nbytes for controller in installed
            )
            packed_o = any(
                "o" in getattr(controller, "independent_roles", ())
                for controller in installed
            )
            print(
                f"[kda-bundle] native packed-int8 active for "
                f"{len(installed)} KDA template(s), "
                f"{packed_bytes/2**20:.1f} MiB persistent storage, "
                f"device={DEV.type}, max_T={_PACKED_Q8_BACKEND.max_tokens}, "
                f"fused_bundle={int(_PACKED_Q8_BACKEND.fuse_qkv)}, "
                f"o_proj={int(packed_o)}, "
                f"storage={_INT8_KDA_STORAGE_MODE}, "
                f"stage_sync={_INT8_KDA_STAGE_SYNC_MODE}",
                flush=True,
            )
    if INT8_SHARED_EXPERTS and _INT8_SHARED_STATE.enabled:
        installed = []
        try:
            for template in (tpl_kda, tpl_mla):
                if getattr(getattr(template, "block_sparse_moe", None),
                           "shared_experts", None) is not None:
                    installed.append(spine_fast.install_dynamic_q8_shared(
                        template,
                        DEV,
                        _INT8_SHARED_STATE,
                        _PACKED_Q8_SHARED_BACKEND,
                        stage_sync_mode=_INT8_SHARED_STAGE_SYNC_MODE,
                    ))
            if not installed:
                raise RuntimeError("no reusable sparse-MoE shared template found")
        except (RuntimeError, ValueError, MemoryError) as exc:
            for controller in reversed(installed):
                controller.uninstall()
            _INT8_SHARED_STATE.disable(exc)
            raise
        _INT8_SHARED_CONTROLLERS = installed
        print(
            f"[shared-int8] native direct-stage active for {len(installed)} "
            f"template(s), max_T={_PACKED_Q8_SHARED_BACKEND.max_tokens}, "
            f"device={DEV.type}, persistent=0",
            flush=True,
        )
    if TEMPLATE_ARENA:
        _bind_template_arena(((0, l0), (1, tpl_kda), (3, tpl_mla)))
    for i in range(NL):
        layers.append(l0 if i == 0 else
                      tpl_kda if config.is_kda_layer(i) else tpl_mla)
    return layers


def prewarm_shared_resident(layers):
    """Load active layers' shared packed bytes before service readiness."""
    if SPINE != "int8" or not spine_fast.PACK:
        raise RuntimeError("shared-resident prewarm requires packed INT8 spine")
    active = (
        STRUCTURAL_PLAN.active_layers
        if STRUCTURAL_PLAN is not None else tuple(range(NL))
    )
    layouts = []
    for index in active:
        if index == 0:
            continue
        prefix = f"{PFX}layers.{index}."
        layouts.append((
            prefix,
            spine_fast.plan_layout(
                layers[index], prefix, INT8_DIR, k3loader.RES,
                k3loader.INV, SPINE,
            ),
        ))
    status = spine_fast.prewarm_shared_resident(
        layouts,
        nocache=os.environ.get("K3_PREAD_NOCACHE", "0") == "1",
    )
    required = int(os.environ.get("K3_REQUIRE_SHARED_RESIDENT_BYTES", "0"))
    if required and status["resident_bytes"] != required:
        raise RuntimeError(
            "shared-resident prewarm byte contract failed: "
            f"expected {required}, got {status['resident_bytes']}"
        )
    return status


def _template_layout(layer_idx, module):
    """Real checkpoint shapes and aligned offsets for one template."""
    align_elems = max(1, 256 // torch.empty((), dtype=DT).element_size())
    offset = 0
    layout = []
    packed_qkv = spine_fast.dynamic_q8_qkv(module)
    packed_shared = spine_fast.dynamic_q8_shared(module)
    for name, p in module.named_parameters():
        if ".experts." in name:
            continue
        if packed_qkv is not None and packed_qkv.consumes(name):
            # The patched projection reads its shared packed arena directly.
            # Leave the dense Parameter on meta unless a guarded fallback must
            # reconstruct it after a backend failure.
            continue
        if packed_shared is not None and packed_shared.consumes(name):
            # The direct-stage shared MLP reads this layer's packed int8 rows;
            # allocating a dense template slot would defeat its memory contract.
            continue
        full = f"{PFX}layers.{layer_idx}.{name}"
        meta = k3loader.INV.get(full)
        shape = tuple(meta["shape"]) if meta is not None else tuple(p.shape)
        offset = (offset + align_elems - 1) // align_elems * align_elems
        n = math.prod(shape)
        layout.append((name, shape, offset, n))
        offset += n
    offset = (offset + align_elems - 1) // align_elems * align_elems
    return layout, offset


def _bind_template_arena(indexed_modules):
    """Bind all serial template parameters to overlapping views of one arena."""
    global _TEMPLATE_ARENA_STORAGE, _TEMPLATE_ARENA_INFO
    plans = []
    for layer_idx, module in indexed_modules:
        layout, elems = _template_layout(layer_idx, module)
        plans.append((layer_idx, module, layout, elems))
    max_elems = max(row[3] for row in plans)
    arena_bytes = max_elems * torch.empty((), dtype=DT).element_size()
    decision = apple_silicon.gate_experiment(
        TEMPLATE_ARENA_MODE,
        capabilities=APPLE_CAPS,
        require_metal=DEV.type == "mps",
        min_max_buffer_bytes=arena_bytes if DEV.type == "mps" else 0,
    )
    if not decision.enabled:
        print(
            f"[templates] shared arena unavailable ({decision.reason}); "
            "using separate template allocations",
            flush=True,
        )
        return False
    try:
        storage = torch.empty(max_elems, dtype=DT, device=DEV)
    except (RuntimeError, MemoryError) as exc:
        print(
            f"[templates] shared arena allocation failed ({exc}); "
            "using separate template allocations",
            flush=True,
        )
        return False
    for _layer_idx, module, layout, _elems in plans:
        for name, shape, offset, n in layout:
            set_param(module, name, storage[offset:offset + n].view(shape))
    _TEMPLATE_ARENA_STORAGE = storage
    separate = sum(row[3] for row in plans)
    _TEMPLATE_ARENA_INFO = {
        "arena_bytes": arena_bytes,
        "separate_bytes": separate * storage.element_size(),
        "saved_bytes": (separate - max_elems) * storage.element_size(),
        "layers": [row[0] for row in plans],
        "capability_gate": decision.reason,
    }
    print(
        f"[templates] shared arena {_TEMPLATE_ARENA_INFO['arena_bytes']/2**30:.2f} "
        f"GiB, saves {_TEMPLATE_ARENA_INFO['saved_bytes']/2**30:.2f} GiB "
        "across dense/KDA/MLA templates",
        flush=True,
    )
    return True


def copy_resident(module, prefix, blobs):
    """Like _apply_resident but copies into the module's EXISTING buffers
    (first touch still allocates; A_log's checkpoint shape [128] replaces the
    constructor's [96] once, then copies match)."""
    t0 = time.time()
    for name, p in list(module.named_parameters()):
        if ".experts." in name:
            continue
        full = prefix + name
        rec = blobs.get(full)
        if rec is None:
            t = k3loader.load_resident(full).to(DEV, DT)
        elif rec[0] == "i8":
            shape = k3loader.INV[full]["shape"]
            q = torch.frombuffer(bytearray(rec[1]), dtype=torch.int8).reshape(shape)
            sc = torch.frombuffer(bytearray(rec[2]), dtype=torch.float16).reshape(shape[0], 1)
            qd, scd = q.to(DEV), sc.to(DEV)
            # K3_SPINE_DEQ=metal: fuse int8->fp32 + row-scale + the copy_ into one
            # bit-exact kernel writing straight into the template buffer.
            if (spine_fast.DEQ != "torch" and p.device.type == DEV.type
                    and p.shape == torch.Size(shape) and p.dtype == torch.float32
                    and DT == torch.float32):
                if spine_fast.DEQ == "metal" and spine_fast.dequant_into(
                        p.data, qd, scd.view(-1)):
                    continue
                torch.mul(qd, scd.to(torch.float32), out=p.data)
                continue
            t = (qd.to(torch.float32) * scd.to(torch.float32)).to(DT)
        else:
            meta = k3loader.INV[full]
            t = torch.frombuffer(bytearray(rec[1]),
                                 dtype=k3loader._DT[meta["dtype"]]).reshape(meta["shape"]).to(DEV, DT)
        if p.device.type == "meta" or p.shape != t.shape:
            set_param(module, name, t)
        else:
            p.data.copy_(t)
    TIMES["resident_io"] += time.time() - t0


# --- resident read/apply dispatch --------------------------------------------
# K3_SPINE_PACK=1 routes a layer through spine_fast (one packed readinto, one
# H2D, fused dequant). Default 0 = the existing per-tensor path, unchanged.
# --- resident spine RAM cache (K3_SPINE_CACHE_GB) ----------------------------
# The spine is re-read from disk every token (53 GB int8). Once compute got fast
# enough, that read stopped hiding behind it and showed up as preload_wait. Any
# layer we can hold in RAM never touches the disk again.
# The original inline version sized itself from "free + inactive" and, at
# 29.7 GB on this 64 GB box, took a decode token from 14 s to 122 s: `inactive`
# counted anonymous pages that can only be reclaimed by COMPRESSING them, so
# claiming them walked the machine into the memory compressor. It has been
# replaced by tools/spine_cache.py, which (a) computes headroom only from pages
# the kernel can reclaim for free and (b) watches host_statistics64's compressor
# and swap counters at runtime and hands memory back when they move. Default is
# still OFF (K3_SPINE_CACHE_GB unset) — byte-for-byte today's behaviour.
import spine_cache  # noqa: E402

_SPINE_CACHE = spine_cache.SpineCache(spine_fast, n_layers=NL)
if _SPINE_CACHE.enabled:
    print(f"[spine-cache] {spine_cache.describe_env()}", flush=True)


def _pack_bytes(pack):
    n = 0
    try:
        for v in (pack.values() if isinstance(pack, dict) else pack):
            for item in (v if isinstance(v, (tuple, list)) else (v,)):
                n += len(item) if isinstance(item, (bytes, bytearray, memoryview)) \
                    else getattr(item, "nbytes", 0)
    except Exception:
        return 0
    return n


# --- page-cache resident tier (K3_SPINE_RESIDENT_GB + K3_SPINE_STREAM_NOCACHE)
# Decode scans the 53 GB spine cyclically, the worst case for LRU: a page cache
# smaller than the working set gets a ~0% hit rate. Pinning a fixed subset and
# keeping the streaming tier out of cache turns that into a hit rate equal to
# the fraction that fits, using clean file pages rather than swappable heap.
_RESIDENT_SPEC = os.environ.get("K3_SPINE_RESIDENT_GB")
_STREAM_SPEC = os.environ.get("K3_SPINE_STREAM_NOCACHE", "auto").strip().lower()
_STREAM_FALSE = {"0", "false", "off", "no", "disabled"}
_STREAM_TRUE = {"1", "true", "on", "yes", "enabled"}
if _STREAM_SPEC in _STREAM_FALSE:
    _SPINE_STREAM_NOCACHE = False
    _AUTO_RESIDENT_BYTES = 0
    _SPINE_CACHE_POLICY = "explicitly disabled"
elif _STREAM_SPEC in _STREAM_TRUE:
    _SPINE_STREAM_NOCACHE = True
    _AUTO_RESIDENT_BYTES = 0
    _SPINE_CACHE_POLICY = "explicitly enabled"
elif _STREAM_SPEC == "auto":
    _layer_sizes = (
        spine_cache.layer_bytes(INT8_DIR, PFX, NL)
        if SPINE == "int8" and spine_fast.PACK else []
    )
    _recommended_ws = APPLE_CAPS.metal.get(
        "recommended_max_working_set_bytes"
    )
    (
        _SPINE_STREAM_NOCACHE,
        _AUTO_RESIDENT_BYTES,
        _SPINE_CACHE_POLICY,
    ) = spine_cache.automatic_stream_policy(
        system=APPLE_CAPS.system,
        physical_bytes=APPLE_CAPS.physical_memory_bytes,
        recommended_working_set_bytes=_recommended_ws,
        spine_bytes=sum(_layer_sizes),
    )
else:
    raise ValueError(
        "K3_SPINE_STREAM_NOCACHE must be auto, 0/1, false/true, or off/on"
    )

if _RESIDENT_SPEC is not None:
    _RESIDENT_GB = float(_RESIDENT_SPEC or 0)
    if _RESIDENT_GB < 0:
        raise ValueError("K3_SPINE_RESIDENT_GB must be non-negative")
    _RESIDENT_BYTES = int(_RESIDENT_GB * 1e9)
else:
    _RESIDENT_BYTES = _AUTO_RESIDENT_BYTES


def _packed_spine_fd_requirement():
    """Count the complete installed packed-reader descriptor working set."""
    if SPINE != "int8" or not spine_fast.PACK:
        return None
    paths = set()
    layer_prefix = f"{PFX}layers."
    for full in k3loader.INV:
        if not full.startswith(layer_prefix) or ".experts." in full:
            continue
        int8_path = os.path.join(INT8_DIR, full + ".i8")
        if os.path.exists(int8_path):
            paths.add(int8_path)
            scale_path = os.path.join(INT8_DIR, full + ".sc")
            if os.path.exists(scale_path):
                paths.add(scale_path)
            continue
        resident_path = os.path.join(k3loader.RES, full)
        if os.path.exists(resident_path):
            paths.add(resident_path)
    # Darwin F_NOCACHE is an fd attribute. If read-ahead is also enabled, the
    # same streaming path can occupy both the normal and no-cache tables.
    if (
        sys.platform == "darwin"
        and spine_io.RDADVISE
        and _SPINE_STREAM_NOCACHE
    ):
        return len(paths) * 2
    return len(paths)


_SPINE_FD_REQUIRED = _packed_spine_fd_requirement()

# Reader width and chunk size depend on the storage controller.  Ask the pure
# capability policy for a measured tuple rather than applying this M1 result to
# a newer Mac (or any Linux host). Explicit controls remain authoritative.
_SPINE_READER_AUTO_TUNED = False
if "K3_SPINE_FDCACHE" in os.environ:
    _explicit_fdcache = os.environ.get("K3_SPINE_FDCACHE", "0") == "1"
    spine_io.configure_reader_shape(
        fdcache=_explicit_fdcache,
        required_fds=_SPINE_FD_REQUIRED,
    )
    if _explicit_fdcache and not spine_io.FDCACHE:
        print(
            "[spine] descriptor cache disabled safely: "
            f"{spine_io.FDCACHE_REASON}",
            flush=True,
        )
if _STREAM_SPEC == "auto" and _SPINE_STREAM_NOCACHE:
    (
        _auto_reader_threads,
        _auto_reader_fdcache,
        _auto_reader_chunk,
        _SPINE_READER_POLICY,
    ) = spine_cache.automatic_reader_policy(
        system=APPLE_CAPS.system,
        physical_bytes=APPLE_CAPS.physical_memory_bytes,
        effective_cpu_count=runtime_platform.available_cpu_count(),
        recommended_working_set_bytes=APPLE_CAPS.metal.get(
            "recommended_max_working_set_bytes"
        ),
        max_buffer_length_bytes=APPLE_CAPS.metal.get(
            "max_buffer_length_bytes"
        ),
        stream_nocache=_SPINE_STREAM_NOCACHE,
    )
    if (
        _auto_reader_fdcache is not None
        and "K3_SPINE_FDCACHE" not in os.environ
    ):
        spine_io.configure_reader_shape(
            fdcache=_auto_reader_fdcache,
            required_fds=_SPINE_FD_REQUIRED,
        )
        _SPINE_READER_AUTO_TUNED = True
        if _auto_reader_fdcache and not spine_io.FDCACHE:
            print(
                "[spine] descriptor cache disabled safely: "
                f"{spine_io.FDCACHE_REASON}",
                flush=True,
            )
    if (
        _auto_reader_chunk is not None
        and "K3_SPINE_CHUNK_MB" not in os.environ
    ):
        spine_io.configure_reader_shape(chunk_bytes=_auto_reader_chunk)
        _SPINE_READER_AUTO_TUNED = True
    if (
        _auto_reader_threads is not None
        and "K3_SPINE_READ_THREADS" not in os.environ
    ):
        spine_fast.configure_read_threads(_auto_reader_threads)
        _SPINE_READER_AUTO_TUNED = True
else:
    _SPINE_READER_POLICY = "automatic reader tuning is inactive"

_rset, _rbytes = set(), 0
_runtime_resident_tier = None
if _SPINE_STREAM_NOCACHE and SPINE == "int8" and spine_fast.PACK:
    _rset, _rbytes = spine_cache.resident_tier(
        INT8_DIR, PFX, NL, _RESIDENT_BYTES
    )
    _runtime_resident_tier = _rset
    _policy_label = "automatic" if _STREAM_SPEC == "auto" else "explicit"
    print(
        f"[spine] {_policy_label} page-cache policy: "
        f"{len(_rset)}/{NL} resident layers, {_rbytes/1e9:.1f} GB; "
        f"the rest stream without cache admission "
        f"({_SPINE_CACHE_POLICY}); reader="
        f"{spine_fast.READ_THREADS}t/fd{int(spine_io.FDCACHE)}/"
        f"{spine_io.CHUNK_MB:g}MiB",
        flush=True,
    )
_stream_tier_args = (
    {"resident_prefixes": _runtime_resident_tier}
    if _runtime_resident_tier is not None else {}
)
spine_io.configure_stream_tier(
    _SPINE_STREAM_NOCACHE, spine_mode=SPINE, **_stream_tier_args
)

_ROW_EXACT_BATCH_STATS = {
    "passes": 0,
    "linear_calls": 0,
    "linear_row_calls": 0,
    "mla_calls": 0,
    "mla_row_calls": 0,
}


def row_exact_batch_status():
    return dict(_ROW_EXACT_BATCH_STATS)


@contextlib.contextmanager
def _row_exact_batch_ops(batch, tokens, enabled):
    """Retain B1 reduction shapes inside one fixed-width batched pass.

    CUDA reduction plans can differ between B=1 and B>1. The resulting fp32
    drift can compound across a structural profile and flip a near-tied greedy
    token. This bounded bridge keeps one model pass and one batched cache while
    evaluating shape-sensitive dense projections and MLA contractions per row.
    """
    if not enabled or int(batch) <= 1:
        yield
        return
    batch = int(batch)
    tokens = int(tokens)
    original_linear = torch.nn.functional.linear
    original_attention = ml.eager_attention_forward

    def row_linear(value, weight, bias=None):
        _ROW_EXACT_BATCH_STATS["linear_calls"] += 1
        if value.ndim >= 3 and int(value.shape[0]) == batch:
            outputs = [
                original_linear(value[row:row + 1], weight, bias)
                for row in range(batch)
            ]
        elif value.ndim == 2 and int(value.shape[0]) == batch * tokens:
            outputs = [
                original_linear(
                    value[row * tokens:(row + 1) * tokens], weight, bias
                )
                for row in range(batch)
            ]
        else:
            return original_linear(value, weight, bias)
        _ROW_EXACT_BATCH_STATS["linear_row_calls"] += len(outputs)
        return torch.cat(outputs, dim=0)

    def row_attention(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling,
        dropout=0.0,
        **kwargs,
    ):
        if int(query.shape[0]) != batch:
            return original_attention(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling,
                dropout=dropout,
                **kwargs,
            )
        _ROW_EXACT_BATCH_STATS["mla_calls"] += 1
        outputs = []
        probabilities = []
        for row in range(batch):
            row_mask = attention_mask
            if attention_mask is not None and int(attention_mask.shape[0]) == batch:
                row_mask = attention_mask[row:row + 1]
            output, probs = original_attention(
                module,
                query[row:row + 1],
                key[row:row + 1],
                value[row:row + 1],
                row_mask,
                scaling,
                dropout=dropout,
                **kwargs,
            )
            outputs.append(output)
            probabilities.append(probs)
        _ROW_EXACT_BATCH_STATS["mla_row_calls"] += batch
        return torch.cat(outputs, dim=0), torch.cat(probabilities, dim=0)

    torch.nn.functional.linear = row_linear
    ml.eager_attention_forward = row_attention
    _ROW_EXACT_BATCH_STATS["passes"] += 1
    try:
        yield
    finally:
        ml.eager_attention_forward = original_attention
        torch.nn.functional.linear = original_linear


def _spine_read(module, prefix):
    cached = _SPINE_CACHE.get(prefix)
    if cached is not None:
        return cached
    if spine_fast.PACK:
        pack = spine_fast.read_pack(module, prefix, INT8_DIR, k3loader.RES,
                                    k3loader.INV, SPINE, k3loader.load_resident)
    else:
        pack = _read_resident_bytes(module, prefix)
    if (
        _SPINE_CACHE.enabled
        and spine_fast.PACK
        and isinstance(pack, dict)
    ):
        if not _SPINE_CACHE.admit(prefix, pack, _pack_bytes(pack)):
            _SPINE_CACHE.poll()
    return pack


def _spine_apply(module, prefix, pack):
    if spine_fast.PACK:
        t0 = time.time()
        spine_fast.apply_pack(module, prefix, pack, DEV, DT, k3loader.INV,
                              k3loader._DT, set_param, k3loader.load_resident)
        TIMES["resident_io"] += time.time() - t0
        return
    (copy_resident if TEMPLATES else _apply_resident)(module, prefix, pack)


def causal_mask(T, past=0, dtype=None):
    """Return [1, 1, T, past+T] without allocating a full context square."""
    dtype = dtype or DT
    width = past + T
    m = torch.zeros(1, 1, T, width, dtype=dtype, device=DEV)
    future = torch.triu(
        torch.ones(T, T, dtype=torch.bool, device=DEV), diagonal=1)
    m[:, :, :, past:].masked_fill_(future, torch.finfo(dtype).min)
    return m


def forward_pass(
    layers,
    cache,
    hidden,
    step,
    verbose=True,
    *,
    active_layer_ids=None,
    row_exact_batched=False,
    target_tap_capture=None,
    value_audit_capture=None,
    token_exact=False,
):
    """hidden: [B, T, H] fp32. Returns logits [B, T, vocab]."""
    if hidden.ndim != 3 or hidden.shape[2] != H:
        raise ValueError(
            f"forward_pass hidden must have shape [B, T, {H}]"
        )
    B = hidden.shape[0]
    T = hidden.shape[1]
    if pilot.PILOT:
        pilot.init(config, DEV, _pilot_load, PFX,
                   load_packed=_load_int8_packed if QUANT else None,
                   native_int8=(
                       _PACKED_Q8_BACKEND
                       if (
                           _PACKED_Q8_BACKEND.available
                           and DEV.type == "mps"
                       )
                       else False
                   ))
        pilot.begin_pass(fetch_v2)
        if PREAD:
            fetch_v2.drop_prefetch()    # nothing from the previous pass is valid
            if pilot.ASYNC_DRAIN:
                pilot.install_async_drain(fetch_v2.reader())
    elif EXPERT_PREFETCH:
        global _PREV_SEL
        _PREV_SEL = dict(_LAST_SEL)     # last token's routing = this pass's oracle
        fetch_v2.drop_prefetch()        # nothing from the previous pass is valid
    past = cache.get_seq_length() or 0
    mask = causal_mask(T, past) if T > 1 else None
    block_residual = hidden.new_zeros(B * T, 0, H)

    active_layers = (
        (
            frozenset(STRUCTURAL_PLAN.active_layers)
            if STRUCTURAL_PLAN is not None else frozenset(range(NL))
        )
        if active_layer_ids is None
        else frozenset(int(layer) for layer in active_layer_ids)
    )
    if not active_layers:
        raise ValueError("forward_pass active_layer_ids cannot be empty")
    if min(active_layers) < 0 or max(active_layers) >= NL:
        raise ValueError("forward_pass active layer is outside model range")
    target_tap_layers = (
        tuple(getattr(target_tap_capture, "layer_ids", ()))
        if target_tap_capture is not None else ()
    )
    if target_tap_layers and not set(target_tap_layers).issubset(active_layers):
        raise RuntimeError("DSpark target taps are not all active physical layers")
    value_audit_layers = (
        tuple(getattr(value_audit_capture, "layer_ids", ()))
        if value_audit_capture is not None else ()
    )
    if value_audit_layers and set(value_audit_layers) != set(active_layers):
        raise RuntimeError(
            "value-audit layers must equal the active physical layer set"
        )
    read_indices = (
        i for i, layer in enumerate(layers)
        if i in active_layers
        if not (i < PIN_N and getattr(layer, "_k3_res", False))
    )

    def _read_streamed_spine_layer(index):
        if STRUCTURAL_RUNTIME is not None:
            STRUCTURAL_RUNTIME.record_streamed_spine_read(index)
        return _spine_read(layers[index], f"{PFX}layers.{index}.")

    read_ahead = (
        spine_io.OrderedReadAhead(
            _PRELOADER,
            indices=read_indices,
            depth=SPINE_PRELOAD_DEPTH,
            load=_read_streamed_spine_layer,
        )
        if PRELOAD else None
    )
    for i, layer in enumerate(layers):
        if i not in active_layers:
            # Do this before readahead.take/materialization.  A skipped layer
            # must contribute neither resident spine bytes nor attention/MoE
            # compute, and runtime telemetry proves that fact downstream.
            if STRUCTURAL_RUNTIME is not None:
                STRUCTURAL_RUNTIME.record_layer_skip(i)
            continue
        _step_ctx["layer"] = i
        if TEMPLATES:
            layer.layer_idx = i
            layer.self_attn.layer_idx = i
        pinned = i < PIN_N and getattr(layer, "_k3_res", False)
        if STRUCTURAL_RUNTIME is not None:
            STRUCTURAL_RUNTIME.record_active_layer(i, pinned=pinned)
        _layer_phase_add(i, "calls", 1)
        if not pinned:
            if read_ahead is not None:
                _tw = time.time()
                blobs = read_ahead.take(i)
                wait_elapsed = time.time() - _tw
                TIMES["preload_wait"] += wait_elapsed
                _layer_phase_add(i, "preload_wait_s", wait_elapsed)
                _ta = time.time()
                _spine_apply(layer, f"{PFX}layers.{i}.", blobs)
                _layer_phase_add(i, "resident_apply_s", time.time() - _ta)
            else:
                if TEMPLATES or spine_fast.PACK:
                    pfx = f"{PFX}layers.{i}."
                    _ta = time.time()
                    _spine_apply(layer, pfx, _read_streamed_spine_layer(i))
                    _layer_phase_add(i, "resident_apply_s", time.time() - _ta)
                else:
                    _ta = time.time()
                    materialize_resident(layer, f"{PFX}layers.{i}.")
                    _layer_phase_add(i, "resident_apply_s", time.time() - _ta)
            if i < PIN_N:
                layer._k3_res = True   # pinned from now on
        if pilot.enabled():
            pilot.arm(layer)
        if PROFILE and DEV.type in ("mps", "cuda"):
            _device_synchronize()
        t0 = time.time()
        hidden_before = hidden.detach().clone() if (
            STRUCTURAL_RUNTIME is not None and STRUCTURAL_PLAN.calibration
        ) else None
        trace_this_layer = _TRACE_LAYER is not None and i == _TRACE_LAYER
        with _row_exact_batch_ops(B, T, row_exact_batched):
            with row_exact_t.boundary_trace_scope(layer, trace_this_layer):
                if trace_this_layer:
                    # The operand trace previously hashed a second `embed()` call,
                    # not the tensor this loop hands the layer.  Hash the real one,
                    # and the layer's own output beside it, so a divergence that
                    # appears only downstream is attributable to this layer.
                    row_exact_t.note_digest("layer.in_hidden", hidden)
                with row_exact_t.token_exact_ops(torch, B, T, token_exact):
                    hidden, block_residual = layer(
                        hidden, attention_mask=mask, position_ids=None,
                        past_key_values=cache, use_cache=True,
                        block_residual=block_residual)
                if trace_this_layer:
                    row_exact_t.note_digest("layer.out_hidden", hidden)
        if target_tap_capture is not None and i in target_tap_layers:
            target_tap_capture.capture(i, hidden)
        if value_audit_capture is not None:
            value_audit_capture.capture(i, hidden)
        if hidden_before is not None:
            STRUCTURAL_RUNTIME.record_layer_delta(i, hidden_before, hidden)
        if PROFILE and DEV.type in ("mps", "cuda"):
            _device_synchronize()
        dt_layer = time.time() - t0
        TIMES["compute"] += dt_layer
        _layer_phase_add(i, "compute_s", dt_layer)
        if PROFILE:
            k = "kda" if layer.is_linear_attn else "mla"
            PROF[k] += dt_layer
            PROF["n_" + k] += 1
        if not TEMPLATES and not (i < PIN_N):
            dematerialize(layer)
        if verbose and (i % 10 == 0 or i == NL - 1):
            print(f"    layer {i:2d}/92 done  (res_io {TIMES['resident_io']:.0f}s "
                  f"exp {TIMES['expert_fetch']:.0f}s comp {TIMES['compute']:.0f}s)",
                  flush=True)
    if read_ahead is not None:
        read_ahead.close()
        preload_status = read_ahead.snapshot()
        _SPINE_PRELOAD_STATS["passes"] += 1
        for key in ("submitted", "completed", "canceled"):
            _SPINE_PRELOAD_STATS[key] += preload_status[key]
        _SPINE_PRELOAD_STATS["max_pending"] = max(
            _SPINE_PRELOAD_STATS["max_pending"],
            preload_status["max_pending"],
        )
    TRACE.end_pass()
    if PROFILE:
        mk = TIMES["moe_kernel"]
        print(f"[prof] KDA {PROF['kda']:.1f}s/{PROF['n_kda']} MLA {PROF['mla']:.1f}s/{PROF['n_mla']} "
              f"| moe_kernel {mk:.1f}s | fetch {TIMES['expert_fetch']:.1f}s "
              f"| apply {TIMES['resident_io']:.1f}s"
              f"| preload_wait {TIMES['preload_wait']:.1f}s", flush=True)
        rep = spine_fast.phase_report()
        if rep:
            print(rep, flush=True)
        rep = _SPINE_CACHE.report()
        if rep:
            print(rep, flush=True)
        rep = pilot.report(fetch_v2.stats if fetch_v2 is not None else None)
        if rep:
            print(rep, flush=True)
        if grouped_moe.enabled():
            print(f"[grouped-moe] {grouped_moe.STATS}", flush=True)
    # tail: output attn-res -> final norm -> lm_head
    tail = _tail_module()
    apply_res = getattr(ml, "_apply_attn_res", None) or ml.KimiDecoderLayer._apply_attn_res
    flat = apply_res(hidden.view(-1, H), block_residual,
                     tail.output_attn_res_proj, tail.output_attn_res_norm)
    hidden = tail.norm(flat.view(B, T, H))
    t0 = time.time()
    _ensure_lm_head_loaded()
    TIMES["resident_io"] += time.time() - t0
    # Generation consumes only the final prompt logit. Speculative/decode
    # passes still need every position for verification.
    head_hidden = (hidden[:, -1:, :] if PREFILL_LAST_LOGIT and step == 0
                   and T > 1 else hidden)
    if not row_exact_batched:
        logits = _lm_head_forward(head_hidden)
    else:
        logits = torch.cat(
            [_lm_head_forward(head_hidden[row:row + 1]) for row in range(B)],
            dim=0,
        )
    return logits


_LM_W = None
_LM_Q = None
_LM_SC = None
_LM_PACKED_CALLS = 0
_LM_NATIVE_TOKENS = 0
_LM_NATIVE_T1_CALLS = 0
_LM_NATIVE_WIDE_CALLS = 0
_LM_CHUNKED_CALLS = 0
_LM_DENSE_CALLS = 0
_LM_DENSE_CROSSOVERS = 0
_LM_RUNTIME_FAILURES = 0
_LM_FALLBACK_CALLS = 0
_LM_DISABLE_REASON = None


def _ensure_lm_head_loaded():
    """Load one head representation; explicit packed mode fails closed."""
    global _LM_W, _LM_Q, _LM_SC
    if INT8_LM_HEAD and _LM_Q is None and _LM_W is None:
        packed = _load_int8_packed("language_model.lm_head.weight")
        if packed is not None:
            _LM_Q, _LM_SC = packed
        elif _INT8_LM_HEAD_REQUIRED:
            raise FileNotFoundError(
                "explicit packed-int8 LM head files are missing"
            )
    if _LM_Q is None and _LM_W is None:
        if _INT8_LM_HEAD_REQUIRED:
            raise RuntimeError(
                "explicit packed-int8 LM head cannot materialize dense weights"
            )
        # Legacy path: resident across tokens, 2.35-4.7 GB on DEV.
        _LM_W = (
            _load_int8("language_model.lm_head.weight")
            if QUANT else None
        )
        if _LM_W is None:
            _LM_W = k3loader.load_resident(
                "language_model.lm_head.weight"
            ).to(DEV, DT)


# --- n-gram speculative 2-token decode ----------------------------------------
# Resident I/O + compute dominate a token and amortize across batch positions,
# so an accepted free n-gram draft yields 2 tokens for ~1.2x one pass.
def ngram_draft(ids, max_n=6, min_n=2):
    for n in range(min(max_n, len(ids) - 1), min_n - 1, -1):
        suf = ids[-n:]
        for j in range(len(ids) - n - 1, -1, -1):
            if ids[j:j + n] == suf:
                return ids[j + n]
    return None


_MLA_ABSENT = object()


def snapshot_states(cache, expected_mla_layers=None):
    """Retain pre-pass cache objects without cloning their storage.

    KDA recurrence and ShortConvolution return new storage. MLA's geometric
    slab may reuse storage, but only writes beyond the old view; the old prefix
    remains immutable and its shape records the rollback length. The contracts
    are exercised by tools/test_snapshot_refs.py and tools/test_kv_slab.py.
    Keeping the old objects is therefore exact and avoids ~475 MB of clones.
    """
    snap = {"rec": {}, "conv": {}, "mla": {}}
    for i in range(NL):
        if cache.recurrent_states[i] is not None:
            snap["rec"][i] = cache.recurrent_states[i]
        if cache.conv_states[i] is not None:
            snap["conv"][i] = cache.conv_states[i]
    mla_layers = (
        range(NL) if expected_mla_layers is None
        else tuple(int(layer) for layer in expected_mla_layers)
    )
    for i in mla_layers:
        old_key = cache.key_cache[i]
        old_value = cache.value_cache[i]
        if old_key is None and old_value is None:
            if expected_mla_layers is not None:
                snap["mla"][i] = _MLA_ABSENT
        elif old_key is not None and old_value is not None:
            snap["mla"][i] = (old_key, old_value)
        else:
            raise RuntimeError(
                f"MLA cache layer {i} has unpaired key/value state"
            )
    return snap


def restore_states(cache, snap, keep=0):
    """Undo a speculative pass. `keep` extra MLA positions are retained (used
    only by the deep-spec `rerun` path, which re-feeds the accepted prefix);
    keep=0 is the shipped all-the-way-back behaviour."""
    for i, t in snap["rec"].items():
        cache.recurrent_states[i] = t
    for i, c in snap["conv"].items():
        cache.conv_states[i] = c
    for i, saved in snap["mla"].items():
        if saved is _MLA_ABSENT:
            cache.key_cache[i] = None
            cache.value_cache[i] = None
            continue
        old_key, old_value = saved
        if keep:
            L = old_key.shape[2]
            if hasattr(cache, "truncate_mla"):
                cache.truncate_mla(i, L + keep)
            else:
                cache.key_cache[i] = cache.key_cache[i][
                    :, :, :L + keep].contiguous()
                cache.value_cache[i] = cache.value_cache[i][
                    :, :, :L + keep].contiguous()
        else:
            if hasattr(cache, "restore_mla"):
                cache.restore_mla(i, old_key, old_value)
            else:
                cache.key_cache[i] = old_key
                cache.value_cache[i] = old_value


EOS_ID = 163586  # <|end_of_msg|> — K3's generation stop token
# In the official non-thinking template generation begins inside the response
# tag.  Closing that response is semantically identical to a message stop; it
# is not assistant-visible text.  Keep this separate from EOS because a
# thinking-enabled response must first close its thinking channel.
CHAT_RESPONSE_CLOSE_ID = 163588  # <|close|>
# Eight drafts form the T=9 ceiling that has passed a whole-model sequential
# token oracle. An isolated packed-head probe also looked safe through T=16,
# but a T=13 whole-model verifier changed a greedy token and is rejected.
MAX_EXACT_DRAFTS = 8


class ExactVerifierRestoreError(RuntimeError):
    """The target cache could not be proven restored after verifier failure."""


def _store_spec_verifier_event(
    event,
    evidence=None,
    verifier_events=None,
):
    if event is None:
        return
    record = dict(event)
    if verifier_events is not None:
        verifier_events.append(record)
    if evidence is not None:
        evidence.clear()
        evidence.update(record)


def _status_counter_delta(before, after, *path):
    left = before
    right = after
    for key in path:
        left = left.get(key) if isinstance(left, dict) else None
        right = right.get(key) if isinstance(right, dict) else None
    if type(left) is not int or type(right) is not int:
        return None
    return right - left


def _spec_phase_evidence(started_ns, io_before, cuda_before):
    io_after = runtime_io_telemetry.snapshot()
    cuda_after = _cuda_moe_runtime_status()
    return {
        "duration_ns": time.perf_counter_ns() - started_ns,
        "runtime_io_before": io_before,
        "runtime_io_after": io_after,
        "runtime_io_delta": runtime_io_telemetry.delta(io_before, io_after),
        "cuda_counter_delta": {
            key: _status_counter_delta(cuda_before, cuda_after, *path)
            for key, path in {
                "calls": ("calls",),
                "routes": ("routes",),
                "prefill_grouped_calls": ("prefill_grouped_calls",),
                "prefill_grouped_groups": ("prefill_grouped_groups",),
                "prefill_grouped_unique_experts": (
                    "prefill_grouped_unique_experts",
                ),
                "pread_bytes": ("fetch_v2", "pread_bytes"),
                "pread_experts": ("fetch_v2", "pread_experts"),
            }.items()
        },
    }


def _verify_draft_tokens_exact(
    layers,
    cache,
    embed,
    pending,
    drafts,
    s,
    *,
    remaining,
    source,
    record_spec_stats=False,
    evidence=None,
    verifier_events=None,
    target_tap_owner=None,
):
    """Certify externally supplied drafts with the ordinary K3 target.

    With ``argm[i] = argmax(logits[0, i])``, ``argm[0]`` is the true token
    after ``pending`` and ``argm[i]`` is valid iff every earlier draft matched.
    The target therefore emits the longest accepted prefix plus its own first
    mismatch/bonus token. Neither a draft model nor its tokenizer can directly
    emit output.

    The output budget and EOS are enforced inside the cache transaction. A
    cheap reference-only snapshot is retained so any unexpected verifier or
    rollback failure can restore the pristine target state before the caller
    falls back to ordinary T=1 decoding. Universal cross-tokenizer proposals
    use a narrow restore-and-rerun after any partial match: a deliberately wide
    MPS stress test proved that retaining a prefix computed inside a larger
    batch can perturb a later greedy token. Native DSpark always treats its
    wide pass as decision-only: production mode rebuilds KDA/ShortConv state
    and truncates MLA to the committed prefix, while the slower diagnostic mode
    replays every committed target input as T=1 against the mature P0 shape.
    """
    validated = []
    vocab_size = int(config.vocab_size)
    for index, token in enumerate(drafts):
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError(
                f"{source} draft {index} must be an integer token ID"
            )
        if not 0 <= token < vocab_size:
            raise ValueError(
                f"{source} draft {index} is outside vocabulary: {token}"
            )
        validated.append(token)
    drafts = validated
    if not drafts:
        raise ValueError("exact draft verifier requires at least one draft")
    if len(drafts) > MAX_EXACT_DRAFTS:
        raise ValueError(
            f"exact draft verifier supports at most "
            f"{MAX_EXACT_DRAFTS} drafts"
        )
    if (
        isinstance(pending, bool)
        or not isinstance(pending, int)
        or not 0 <= pending < vocab_size
    ):
        raise ValueError(f"invalid pending token ID: {pending!r}")
    remaining = int(remaining)
    if remaining < 1:
        raise ValueError("remaining output budget must be positive")
    inputs = [int(pending), *drafts]
    rerun = spec_decode.ROLLBACK == "rerun"
    safe_partial_rerun = (
        rerun
        or source in {"uag", "self-draft", "native-dspark"}
        or target_tap_owner is not None
    )
    combine_target_captures = getattr(
        target_tap_owner, "combine_target_captures", None
    )
    prefix_target_capture = getattr(
        target_tap_owner, "prefix_target_capture", None
    )
    target_commit_mode = getattr(
        target_tap_owner, "target_commit_mode", None
    )
    sequential_target_commit = (
        target_commit_mode == "sequential"
        and callable(combine_target_captures)
    )
    replay_target_commit = (
        target_commit_mode == "replay"
        and callable(prefix_target_capture)
    )
    # row-exact-T keeps replay's single wide pass and its state reconstruction,
    # and additionally restores the T=1 reduction shape for dense projections
    # inside that pass.  The value audit localised the first divergence to
    # physical layer 0 element [0,0,0] at 2.98e-8, and a GB10 probe showed a
    # token-axis slice is bitwise identical to a native [1,1,K] call while the
    # unsplit [1,T,K] call differs by up to 1.6e-4.
    row_exact_target_commit = (
        target_commit_mode == "row-exact-T"
        and callable(prefix_target_capture)
    )
    # Diagnostic override: the value audit is only emitted by the sequential
    # branch, so the token-axis split has to be switchable independently of the
    # commit mode to answer "is the wide pass exact once projections are
    # T=1-shaped?".  Does not change which state gets committed.
    row_exact_pass = row_exact_target_commit or _env_flag("K3_ROW_EXACT_T")
    # The wide pass runs chunk_kda while every committed T=1 step runs
    # fused_recurrent_kda.  Forcing the recurrent kernel makes the pass use the
    # same algorithm as the path it certifies.  Verify pass only, never prefill.
    kda_recurrent_pass = (
        row_exact_target_commit or _env_flag("K3_KDA_RECURRENT_T")
    )
    replay_oracle = (
        _env_flag("K3_DSPARK_REPLAY_ORACLE")
        and (replay_target_commit or row_exact_target_commit)
    )
    trace_layer = _TRACE_LAYER
    if target_commit_mode not in {None, "replay", "sequential", "row-exact-T"}:
        raise ValueError(f"unsupported target commit mode: {target_commit_mode}")
    value_audit_enabled = spec_value_audit.enabled()
    if value_audit_enabled and not (
        source == "native-dspark"
        and (sequential_target_commit or row_exact_target_commit)
    ):
        raise ValueError(
            "K3_DSPARK_VALUE_AUDIT requires native-dspark with the "
            "sequential or row-exact-T target commit"
        )
    if replay_target_commit or row_exact_target_commit:
        safe_partial_rerun = False
    if value_audit_enabled:
        safe_partial_rerun = False
    audit_enabled = _spec_audit_enabled()
    evidence_enabled = bool(
        audit_enabled
        or evidence is not None
        or _SPEC_EVIDENCE_ENABLED
        or _SPEC_ORACLE is not None
        or value_audit_enabled
    )
    event = None
    if evidence_enabled:
        event = {
            "step": int(s),
            "source": str(source),
            "requested_d": len(drafts),
            "actual_d": len(drafts),
            "actual_verify_t": len(inputs),
            "pending_token_id": int(pending),
            "draft_token_ids": list(drafts),
            "draft_sha256": "sha256:" + hashlib.sha256(
                json.dumps(drafts, separators=(",", ":")).encode("ascii")
            ).hexdigest(),
            "rollback_mode": str(spec_decode.ROLLBACK),
            "rollback_executed": "none",
            "capture_required": not safe_partial_rerun,
            "audit_enabled": audit_enabled,
            "value_audit_enabled": value_audit_enabled,
        }
        if safe_partial_rerun:
            event["capture"] = {
                "required": False,
                "reason": "narrow-rerun rollback path",
            }
    verifier_started_ns = time.perf_counter_ns()
    verifier_io_before = (
        runtime_io_telemetry.snapshot() if evidence_enabled else None
    )
    verifier_cuda_before = (
        _cuda_moe_runtime_status() if evidence_enabled else None
    )
    mla_len = spec_decode.snapshot_mla(
        cache,
        NL,
        expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
        phase=f"{source}-snapshot",
    )
    if audit_enabled:
        event["cache_before"] = spec_decode.audit_cache(
            cache,
            mla_len=mla_len,
            keep=0,
            expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
            expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
            phase=f"{source}-before",
        )
    snap = snapshot_states(
        cache, expected_mla_layers=_EXPECTED_MLA_LAYER_IDS
    )
    replay_armed = False
    target_capture = None
    try:
        if not safe_partial_rerun:
            if audit_enabled:
                spec_decode.arm(expected_layers=_EXPECTED_KDA_LAYER_IDS)
            else:
                spec_decode.arm()
            replay_armed = True
        capture_factory = getattr(
            target_tap_owner, "new_target_capture", None
        )
        if callable(capture_factory):
            target_capture = capture_factory(len(inputs))
        target_tap_kwargs = (
            {"target_tap_capture": target_capture}
            if target_capture is not None else {}
        )
        wide_value_capture = (
            spec_value_audit.LayerValueCapture(
                len(inputs), _SPEC_ACTIVE_LAYER_IDS
            )
            if value_audit_enabled else None
        )
        value_audit_kwargs = (
            {"value_audit_capture": wide_value_capture}
            if wide_value_capture is not None else {}
        )
        if row_exact_pass or kda_recurrent_pass:
            row_exact_t.reset()
        if trace_layer is not None:
            spec_decode.trace_enable(trace_layer, len(inputs))
            row_exact_t.trace_linear(0, len(inputs))
        with row_exact_t.kda_recurrent_scope(ml, kda_recurrent_pass), \
                row_exact_t.mla_attention_exact_scope(
                    torch, ml, len(inputs), row_exact_pass
                ), \
                row_exact_t.attn_res_exact_scope(
                    torch, ml, len(inputs), row_exact_pass
                ), \
                row_exact_t.norm_exact_scope(
                    torch, ml, len(inputs), row_exact_pass
                ), \
                row_exact_t.norm_trace_scope(ml, trace_layer is not None):
            logits = forward_pass(
                layers,
                cache,
                embed(inputs),
                step=s,
                verbose=False,
                token_exact=row_exact_pass,
                **target_tap_kwargs,
                **value_audit_kwargs,
            )
        wide_trace = (
            (spec_decode.trace_take() + row_exact_t.linear_trace_take())
            if trace_layer is not None else None
        )
        if kda_recurrent_pass and event is not None:
            event["kda_recurrent_t"] = row_exact_t.status()["kda_recurrent_calls"]
        if row_exact_pass:
            # Fail closed: an unsplit projection means the pass was not
            # T=1-shaped after all, so its state must not be committed.
            row_exact_t.assert_pass_invariants(len(inputs))
            if event is not None:
                event["row_exact_t"] = row_exact_t.status()
        if replay_armed and audit_enabled:
            event["capture"] = spec_decode.audit_capture(
                expected_layers=_EXPECTED_KDA_LAYER_IDS,
                phase=f"{source}-verify",
                expected_token_count=len(inputs),
            )
        # One device-to-host handoff for the complete verifier decision.
        argm = [
            int(token)
            for token in logits[0].argmax(-1).tolist()
        ]
        if event is not None:
            event["target_argmax_ids"] = list(argm)
        if len(argm) != len(inputs):
            raise RuntimeError(
                f"{source} verifier returned {len(argm)} rows for "
                f"{len(inputs)} inputs"
            )
        accepted = 0
        while (
            accepted < len(drafts)
            and argm[accepted] == drafts[accepted]
        ):
            accepted += 1
        keep = min(accepted + 1, remaining)
        try:
            eos_index = argm[:accepted + 1].index(EOS_ID)
        except ValueError:
            pass
        else:
            keep = min(keep, eos_index + 1)
        new = argm[:keep]
        if event is not None:
            if keep == len(inputs):
                event["rollback_reason"] = "full_accept"
            elif EOS_ID in argm[:accepted + 1] and keep <= eos_index + 1:
                event["rollback_reason"] = "eos"
            elif keep < accepted + 1:
                event["rollback_reason"] = "output_budget"
            else:
                event["rollback_reason"] = "partial_accept"

        if replay_target_commit or row_exact_target_commit:
            # A full draft accept certifies token decisions only.  It does not
            # prove the wide pass left the same cache values as the mature T=1
            # path.  Both replay modes therefore rebuild on every transaction;
            # a future approximate-fast profile must be a separately named
            # contract and must not silently weaken this exactness path.
            replay_telemetry = (
                spec_decode.rollback_replay(
                    cache,
                    keep,
                    mla_len,
                    expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                    expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                )
                if audit_enabled
                else spec_decode.rollback_replay(cache, keep, mla_len)
            )
            if event is not None:
                event["rollback_executed"] = (
                    "state-replay" if replay_target_commit
                    else "row-exact-T-replay"
                )
                event["state_exactness"] = "rebuilt"
                event["replay"] = replay_telemetry
            target_capture = prefix_target_capture(target_capture, keep)
            if replay_oracle:
                # Diagnostic: commit the replayed state as usual, then rebuild
                # the same prefix with real T=1 passes and report where the two
                # disagree.  This separates a wrong decision (the wide pass
                # chose a different token) from a wrong state (the decision was
                # right but rollback_replay rebuilt the cache differently).
                replay_digests = spec_value_audit.cache_digests(
                    cache, _EXPECTED_KDA_LAYER_IDS, _EXPECTED_MLA_LAYER_IDS
                )
                replay_snap = snapshot_states(
                    cache, expected_mla_layers=_EXPECTED_MLA_LAYER_IDS
                )
                spec_decode.release()
                replay_armed = False
                restore_states(cache, snap)
                oracle_ids = []
                oracle_parts = []
                if trace_layer is not None:
                    spec_decode.trace_enable(trace_layer, 1)
                    row_exact_t.trace_linear(0, 1)
                for committed_input in [int(pending), *new[:-1]]:
                    with row_exact_t.norm_trace_scope(
                        ml, trace_layer is not None
                    ):
                        oracle_logits = forward_pass(
                            layers,
                            cache,
                            embed([committed_input]),
                            step=s,
                            verbose=False,
                        )
                    oracle_ids.append(
                        int(oracle_logits[0].argmax(-1).tolist()[0])
                    )
                    if trace_layer is not None:
                        # One control pass per committed position: its single
                        # row is the wide pass's row at the same index.
                        oracle_parts.append(
                            spec_decode.trace_take()
                            + row_exact_t.linear_trace_take()
                        )
                        row_exact_t.trace_linear(0, 1)
                oracle_digests = spec_value_audit.cache_digests(
                    cache, _EXPECTED_KDA_LAYER_IDS, _EXPECTED_MLA_LAYER_IDS
                )
                restore_states(cache, replay_snap)
                if event is not None:
                    event["replay_oracle"] = {
                        "decisions_match": oracle_ids == list(new),
                        "oracle_argmax_ids": oracle_ids,
                        "committed_ids": list(new),
                        "cache": spec_value_audit.compare_cache_digests(
                            replay_digests, oracle_digests
                        ),
                    }
                    if trace_layer is not None:
                        event["replay_oracle"]["operand_trace"] = (
                            _compare_operand_trace(
                                trace_layer, wide_trace, oracle_parts
                            )
                        )
        elif sequential_target_commit:
            if audit_enabled:
                event["cache_after_verify"] = spec_decode.audit_cache(
                    cache,
                    mla_len=mla_len,
                    keep=len(inputs),
                    expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                    expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                    phase=f"{source}-sequential-wide",
                )
            replay_cache_digests = None
            if value_audit_enabled:
                value_replay = spec_decode.rollback_replay(
                    cache,
                    keep,
                    mla_len,
                    expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                    expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                )
                replay_cache_digests = spec_value_audit.cache_digests(
                    cache,
                    _EXPECTED_KDA_LAYER_IDS,
                    _EXPECTED_MLA_LAYER_IDS,
                )
                if event is not None:
                    event["value_audit_replay"] = value_replay
                spec_decode.release()
                replay_armed = False
            restore_states(cache, snap)
            if audit_enabled:
                event["cache_restored"] = spec_decode.audit_cache(
                    cache,
                    mla_len=mla_len,
                    keep=0,
                    expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                    expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                    phase=f"{source}-sequential-restored",
                )
            spec_decode.STATS["reruns"] += 1
            if event is not None:
                event["rollback_executed"] = "sequential-rerun"
            if target_capture is not None:
                target_capture.discard()
            sequential_captures = []
            sequential_value_captures = []
            sequential_logits = []
            rerun_ids = []
            committed_inputs = [int(pending), *new[:-1]]
            for committed_input in committed_inputs:
                capture = capture_factory(1)
                value_capture = (
                    spec_value_audit.LayerValueCapture(
                        1, _SPEC_ACTIVE_LAYER_IDS
                    )
                    if value_audit_enabled else None
                )
                value_kwargs = (
                    {"value_audit_capture": value_capture}
                    if value_capture is not None else {}
                )
                rerun_logits = forward_pass(
                    layers,
                    cache,
                    embed([committed_input]),
                    step=s,
                    verbose=False,
                    target_tap_capture=capture,
                    **value_kwargs,
                )
                row_ids = [
                    int(token)
                    for token in rerun_logits[0].argmax(-1).tolist()
                ]
                if len(row_ids) != 1:
                    raise RuntimeError(
                        f"{source} sequential rerun returned "
                        f"{len(row_ids)} rows"
                    )
                rerun_ids.append(row_ids[0])
                sequential_captures.append(capture)
                if value_capture is not None:
                    sequential_value_captures.append(value_capture)
                    sequential_logits.append(
                        rerun_logits.detach().to("cpu").contiguous()
                    )
            if event is not None:
                event["rerun_argmax_ids"] = list(rerun_ids)
            if rerun_ids != new:
                raise RuntimeError(
                    f"{source} sequential rerun changed verifier decisions"
                )
            if value_audit_enabled:
                sequential_cache_digests = spec_value_audit.cache_digests(
                    cache,
                    _EXPECTED_KDA_LAYER_IDS,
                    _EXPECTED_MLA_LAYER_IDS,
                )
                sequential_values = spec_value_audit.combine_layer_captures(
                    sequential_value_captures
                )
                event["value_audit"] = {
                    "schema": "deltafin.spec-value-audit.v1",
                    "committed_inputs": len(committed_inputs),
                    "layers": spec_value_audit.compare_layer_captures(
                        wide_value_capture, sequential_values
                    ),
                    "logits": spec_value_audit.compare_logits(
                        logits[:, :len(committed_inputs)],
                        torch.cat(sequential_logits, dim=1),
                    ),
                    "cache": spec_value_audit.compare_cache_digests(
                        replay_cache_digests, sequential_cache_digests
                    ),
                }
            target_capture = combine_target_captures(sequential_captures)
        elif keep < len(inputs):
            if safe_partial_rerun:
                if audit_enabled:
                    event["cache_after_verify"] = spec_decode.audit_cache(
                        cache,
                        mla_len=mla_len,
                        keep=len(inputs),
                        expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                        expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                        phase=f"{source}-rerun-wide",
                    )
                # Restore and re-feed the pending token plus every emitted
                # token except the last, which is precisely the next pending
                # token and therefore must not yet be present in the cache.
                # UAG always takes this branch on a partial match. It costs an
                # extra target pass only when a proposal misses, while keeping
                # successful full-accept passes free of replay capture.
                restore_states(cache, snap)
                if audit_enabled:
                    event["cache_restored"] = spec_decode.audit_cache(
                        cache,
                        mla_len=mla_len,
                        keep=0,
                        expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                        expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                        phase=f"{source}-rerun-restored",
                    )
                spec_decode.STATS["reruns"] += 1
                if event is not None:
                    event["rollback_executed"] = "rerun"
                if target_capture is not None:
                    target_capture.discard()
                    target_capture = capture_factory(len(new))
                target_tap_kwargs = (
                    {"target_tap_capture": target_capture}
                    if target_capture is not None else {}
                )
                rerun_logits = forward_pass(
                    layers,
                    cache,
                    embed([int(pending), *new[:-1]]),
                    step=s,
                    verbose=False,
                    **target_tap_kwargs,
                )
                rerun_ids = [
                    int(token)
                    for token in rerun_logits[0].argmax(-1).tolist()
                ]
                if event is not None:
                    event["rerun_argmax_ids"] = list(rerun_ids)
                if rerun_ids != new:
                    raise RuntimeError(
                        f"{source} narrow rerun changed verifier decisions"
                    )
            else:
                replay_telemetry = (
                    spec_decode.rollback_replay(
                        cache,
                        keep,
                        mla_len,
                        expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                        expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                    )
                    if audit_enabled
                    else spec_decode.rollback_replay(cache, keep, mla_len)
                )
                if event is not None:
                    event["rollback_executed"] = "replay"
                    event["replay"] = replay_telemetry
        if audit_enabled:
            event["cache_after"] = spec_decode.audit_cache(
                cache,
                mla_len=mla_len,
                keep=keep,
                expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                phase=f"{source}-committed",
            )
        stage_verified = getattr(
            target_tap_owner, "stage_verified_target", None
        )
        if callable(stage_verified):
            if target_capture is None:
                raise RuntimeError("DSpark verifier did not capture target taps")
            stage_verified(
                accepted=min(accepted, len(new)),
                drafts=drafts,
                emitted=new,
                committed_input_ids=[int(pending), *new[:-1]],
                rows=target_capture,
                verifier_seconds=(
                    time.perf_counter_ns() - verifier_started_ns
                ) / 1_000_000_000,
            )
    except BaseException as exc:
        if event is not None:
            event["error_type"] = type(exc).__name__
            event["error"] = str(exc)
            event["verifier_phase"] = _spec_phase_evidence(
                verifier_started_ns,
                verifier_io_before,
                verifier_cuda_before,
            )
        if replay_armed:
            spec_decode.release()
            replay_armed = False
        try:
            restore_states(cache, snap)
            if audit_enabled:
                event["cache_restored"] = spec_decode.audit_cache(
                    cache,
                    mla_len=mla_len,
                    keep=0,
                    expected_mla_layers=_EXPECTED_MLA_LAYER_IDS,
                    expected_kda_layers=_EXPECTED_KDA_LAYER_IDS,
                    phase=f"{source}-error-restored",
                )
        except BaseException as restore_error:
            if event is not None:
                event["restore_error_type"] = type(restore_error).__name__
                event["restore_error"] = str(restore_error)
            _store_spec_verifier_event(
                event, evidence, verifier_events
            )
            raise ExactVerifierRestoreError(
                f"{source} verifier failed and target-cache restoration "
                "also failed; refusing to continue generation"
            ) from restore_error
        _store_spec_verifier_event(event, evidence, verifier_events)
        raise
    finally:
        if replay_armed:
            spec_decode.release()
    committed_accepted = min(accepted, len(new))
    if event is not None:
        event.update({
            "accepted_drafts": int(accepted),
            "committed_accepted_drafts": int(committed_accepted),
            "keep": int(keep),
            "emitted_token_ids": list(new),
        })
        event["verifier_phase"] = _spec_phase_evidence(
            verifier_started_ns,
            verifier_io_before,
            verifier_cuda_before,
        )
    _store_spec_verifier_event(event, evidence, verifier_events)
    if record_spec_stats:
        spec_decode.record(
            committed_accepted, len(drafts), len(new)
        )
    return (
        new,
        f" {source}+{len(new)} "
        f"({committed_accepted}/{len(drafts)} draft)",
        committed_accepted,
    )


def _spec_step_deep(
    layers,
    cache,
    embed,
    ctx,
    pending,
    s,
    remaining=None,
    *,
    exact_spec_case=None,
    evidence=None,
    verifier_events=None,
):
    """One K3_SPEC_DEPTH>1 n-gram pass. Returns ``(new_tokens, tag)``."""
    if remaining is not None and remaining <= 1:
        depth = 0
    else:
        depth = spec_decode.next_depth()
        if remaining is not None:
            depth = min(depth, remaining - 1)
    drafts = (
        exact_spec_case.draft(ctx, depth)
        if exact_spec_case is not None
        else spec_decode.draft(ctx, depth, ngram_draft)
    )
    if not drafts:
        logits = forward_pass(
            layers, cache, embed([pending]), step=s, verbose=False
        )
        tok = int(logits[0, -1].argmax())
        spec_decode.record(0, 0, 1)
        if exact_spec_case is not None and evidence is not None:
            evidence.update({
                "step": int(s),
                "source": "oracle-tail",
                "requested_d": 0,
                "actual_d": 0,
                "actual_verify_t": 1,
                "pending_token_id": int(pending),
                "draft_token_ids": [],
                "target_argmax_ids": [tok],
                "accepted_drafts": 0,
                "committed_accepted_drafts": 0,
                "keep": 1,
                "emitted_token_ids": [tok],
                "rollback_mode": str(spec_decode.ROLLBACK),
                "rollback_executed": "none",
                "rollback_reason": "case_exhausted",
                "capture_required": False,
                "tail_continuation": True,
                "oracle": exact_spec_case.status(),
            })
        return [tok], (
            " oracle-tail" if exact_spec_case is not None else " spec-nodraft"
        )
    source = "oracle" if exact_spec_case is not None else "spec"
    new, tag, _accepted = _verify_draft_tokens_exact(
        layers,
        cache,
        embed,
        pending,
        drafts,
        s,
        remaining=(len(drafts) + 1 if remaining is None else remaining),
        source=source,
        record_spec_stats=True,
        evidence=evidence,
        verifier_events=verifier_events,
    )
    if exact_spec_case is not None and evidence is not None:
        evidence["oracle"] = exact_spec_case.status()
        evidence["tail_continuation"] = False
    return new, tag


def _generation_runtime(fn):
    """Run an entire generation with inference tensors and no cyclic-GC polls."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        disable_gc = os.environ.get("K3_DISABLE_GC", "1") == "1"
        restore_gc = disable_gc and gc.isenabled()
        if restore_gc:
            gc.disable()
        try:
            with torch.inference_mode():
                return fn(*args, **kwargs)
        finally:
            if restore_gc:
                gc.enable()
    return wrapped


@_generation_runtime
def _generate(
    layers,
    cache,
    embed,
    ids,
    max_new,
    spec=None,
    on_token=None,
    verbose_prefill=False,
    log=None,
    universal_drafter=None,
    on_notice=None,
    exact_spec_case=None,
    on_step_evidence=None,
    verifier_events=None,
    stop_token_ids=None,
    prefilled_tokens=0,
):
    """Greedy generation (+ certified-lossless n-gram speculation).

    Shared by the CLI and the OpenAI-compatible server. Calls on_token(token_id)
    as each token is emitted. Returns at most ``max_new`` tokens and never
    streams anything after a caller-selected stop token, including inside a
    speculative burst. Default remains K3's ``EOS_ID`` only.

    ``prefilled_tokens`` is an exact-service optimization. When non-zero, the
    caller must provide a cache whose state equals that prefix of ``ids``. At
    least one uncached suffix token is always run through the target before
    emission; full-prompt cached logits are outside this contract.
    """
    if spec is None:
        spec = _env_flag("K3_SPEC", default=True)
    if max_new <= 0:
        return []
    if exact_spec_case is not None and not spec:
        raise ValueError("exact-spec oracle requires speculation enabled")
    if exact_spec_case is not None and universal_drafter is not None:
        raise ValueError("exact-spec oracle cannot run with universal drafter")
    if isinstance(prefilled_tokens, bool) or not isinstance(
        prefilled_tokens, int
    ):
        raise TypeError("prefilled_tokens must be an integer")
    if prefilled_tokens < 0 or prefilled_tokens >= len(ids):
        if prefilled_tokens != 0:
            raise ValueError(
                "prefilled_tokens must leave at least one prompt suffix token"
            )
    if prefilled_tokens:
        get_seq_length = getattr(cache, "get_seq_length", None)
        if not callable(get_seq_length):
            raise TypeError("prefilled cache must expose get_seq_length()")
        actual_cached = int(get_seq_length() or 0)
        if actual_cached != prefilled_tokens:
            raise ValueError(
                "prefilled cache length mismatch: "
                f"expected {prefilled_tokens}, got {actual_cached}"
            )
    stop_ids = {EOS_ID} if stop_token_ids is None else {
        int(token) for token in stop_token_ids
    }
    if not stop_ids:
        raise ValueError("stop_token_ids must not be empty")
    if exact_spec_case is not None and stop_ids != {EOS_ID}:
        raise ValueError("exact-spec oracle supports EOS_ID-only stopping")
    generated = []
    oracle_tail_index = 0

    def notice(message):
        if on_notice is not None:
            on_notice(message)
        else:
            print(message, flush=True)

    drafter_lifecycle = universal_drafter
    target_tap_owner = (
        universal_drafter
        if (
            spec
            and callable(getattr(
                universal_drafter, "new_target_capture", None
            ))
        )
        else None
    )
    if target_tap_owner is not None and prefilled_tokens:
        notice(
            "[native-dspark] prefix-cache target rows are unavailable; "
            "using target-only decode for this request"
        )
        universal_drafter = None
        target_tap_owner = None

    drafter_finished = False

    def finish_drafter():
        nonlocal drafter_finished
        if drafter_finished:
            return
        drafter_finished = True
        finish = getattr(drafter_lifecycle, "finish_request", None)
        if callable(finish):
            try:
                finish()
            except Exception as exc:
                notice(
                    "[native-dspark] request cleanup failed safely "
                    f"({type(exc).__name__}: {exc})"
                )

    # Speculation needs the complete prompt+output history. Keep one private
    # rolling list instead of rebuilding ``ids + generated`` every pass, but
    # do not add even this one copy to the ordinary non-speculative path.
    history = list(ids) if spec else None

    def emit(t):
        generated.append(t)
        if history is not None:
            history.append(t)
        if on_token:
            on_token(t)

    _step_ctx["step"] = 0
    prefill_ids = ids[prefilled_tokens:]
    prefill_capture = (
        target_tap_owner.new_target_capture(len(prefill_ids))
        if target_tap_owner is not None else None
    )
    prefill_tap_kwargs = (
        {"target_tap_capture": prefill_capture}
        if prefill_capture is not None else {}
    )
    logits = forward_pass(
        layers,
        cache,
        embed(prefill_ids),
        step=0,
        verbose=verbose_prefill,
        **prefill_tap_kwargs,
    )
    if target_tap_owner is not None:
        try:
            target_tap_owner.prime_target_context(ids, prefill_capture)
        except Exception as exc:
            target_tap_owner.failures += 1
            notice(
                "[native-dspark] target prefill priming failed safely "
                f"({type(exc).__name__}: {exc}); using target-only decode"
            )
            universal_drafter = None
            target_tap_owner = None
    first = int(logits[0, -1].argmax())
    if exact_spec_case is not None:
        _validate_spec_oracle_prefix(exact_spec_case, [first])
    emit(first)
    if first in stop_ids:
        if exact_spec_case is not None:
            _validate_spec_oracle_completion(
                exact_spec_case, generated, oracle_tail_index
            )
        finish_drafter()
        return generated
    for _k in EXPERT_SEL:      # the union factor that matters is the decode one
        EXPERT_SEL[_k] = 0
    if len(generated) >= max_new:
        if exact_spec_case is not None:
            _validate_spec_oracle_completion(
                exact_spec_case, generated, oracle_tail_index
            )
        finish_drafter()
        return generated
    s = 1
    uag_active = bool(
        spec
        and universal_drafter is not None
        and exact_spec_case is None
    )
    uag_qualified = False
    uag_consecutive_misses = 0
    uag_probe_drafts = 2
    uag_max_drafts = 8
    uag_width = uag_probe_drafts
    fixed_draft_width = int(
        getattr(universal_drafter, "fixed_target_drafts", 0) or 0
    )
    if uag_active:
        if fixed_draft_width:
            if fixed_draft_width > MAX_EXACT_DRAFTS:
                raise ValueError(
                    "fixed assistant draft width exceeds exact verifier limit"
                )
            uag_probe_drafts = fixed_draft_width
            uag_max_drafts = fixed_draft_width
            uag_width = fixed_draft_width
            uag_qualified = True
        else:
            try:
                uag_probe_drafts = min(
                    MAX_EXACT_DRAFTS,
                    max(
                        1,
                        int(os.environ.get("K3_UAG_PROBE_DRAFTS", "2")),
                    ),
                )
                uag_max_drafts = min(
                    MAX_EXACT_DRAFTS,
                    max(
                        uag_probe_drafts,
                        int(os.environ.get("K3_UAG_MAX_DRAFTS", "8")),
                    ),
                )
                uag_width = uag_probe_drafts
            except ValueError as exc:
                raise ValueError(
                    "K3_UAG draft policy values must be integers"
                ) from exc
    deep = (
        spec
        and (spec_decode.enabled() or exact_spec_case is not None)
        and not uag_active
    )
    # The default threaded-pread reader intentionally handles prefetch at the
    # layer boundary; its whole-token helper is a guaranteed no-op. Avoid both
    # the Python call and even the environment lookup in that configuration.
    prefetch_enabled = (
        not PREAD and os.environ.get("K3_PREFETCH", "1") == "1"
    )
    decode_steps_taken = 0
    while len(generated) < max_new:
        decode_steps_taken += 1
        _step_ctx["step"] = s
        if prefetch_enabled:
            prefetch_prev_token()
        # The server does not request step logs. Avoid a clock read on every
        # pass when no consumer can observe it.
        t0 = time.perf_counter_ns() if log is not None else 0
        tag = ""
        step_evidence = (
            {} if on_step_evidence is not None or exact_spec_case is not None
            else None
        )
        remaining = max_new - len(generated)
        # A positive skip count leaves the corresponding early decode steps on
        # the plain T=1 path.  The qualified profile uses zero and speculates
        # immediately; this knob remains available for warm-up diagnostics.
        uag_active_this_step = (
            uag_active and decode_steps_taken > _SPEC_SKIP_FIRST_STEPS
        )
        if uag_active_this_step and remaining >= 2:
            width = min(remaining - 1, uag_width)
            draft_phase = None
            proposal_source = str(
                getattr(universal_drafter, "source", "uag")
            )
            try:
                proposal = universal_drafter.propose(history, width)
                drafts = list(proposal.token_ids)
                evidence_getter = getattr(
                    universal_drafter, "last_proposal_evidence", None
                )
                if callable(evidence_getter):
                    draft_phase = evidence_getter()
                confidence_skip = (
                    not drafts
                    and bool(getattr(
                        proposal, "confidence_stopped", False
                    ))
                )
                if not drafts and not confidence_skip:
                    raise RuntimeError("assistant proposed no target tokens")
            except Exception as exc:
                record_failure = getattr(
                    universal_drafter, "record_failure", None
                )
                if callable(record_failure):
                    record_failure()
                abort = getattr(universal_drafter, "abort_proposal", None)
                if callable(abort):
                    abort()
                elif (
                    not callable(record_failure)
                    and not getattr(
                        universal_drafter, "is_self_draft", False
                    )
                ):
                    universal_drafter.failures += 1
                uag_active = False
                notice(
                    f"[{proposal_source}] proposal failed safely "
                    f"({type(exc).__name__}: {exc}); using target-only decode "
                    "for the rest of this request"
                )
                logits = forward_pass(
                    layers,
                    cache,
                    embed([generated[-1]]),
                    step=s,
                    verbose=False,
                )
                new = [int(logits[0, -1].argmax())]
                tag = f" {proposal_source}-off"
            else:
                if confidence_skip:
                    # A low-confidence assistant token is evidence *against*
                    # paying for a wide verifier. Decode one ordinary target
                    # token, but retain request-local qualification: the next
                    # position can immediately use a wide proposal again.
                    logits = forward_pass(
                        layers,
                        cache,
                        embed([generated[-1]]),
                        step=s,
                        verbose=False,
                    )
                    new = [int(logits[0, -1].argmax())]
                    tag = " uag-confidence-skip"
                else:
                    try:
                        new, tag, accepted = _verify_draft_tokens_exact(
                            layers,
                            cache,
                            embed,
                            generated[-1],
                            drafts,
                            s,
                            remaining=remaining,
                            source=proposal_source,
                            evidence=step_evidence,
                            verifier_events=verifier_events,
                            target_tap_owner=universal_drafter,
                        )
                    except ExactVerifierRestoreError:
                        raise
                    except Exception as exc:
                        record_failure = getattr(
                            universal_drafter, "record_failure", None
                        )
                        if callable(record_failure):
                            record_failure()
                        abort = getattr(
                            universal_drafter, "abort_proposal", None
                        )
                        if callable(abort):
                            abort()
                        elif not callable(record_failure):
                            universal_drafter.failures += 1
                        uag_active = False
                        notice(
                            f"[{proposal_source}] verifier failed safely "
                            f"({type(exc).__name__}: {exc}); restored target "
                            "state and disabled drafts for this request"
                        )
                        logits = forward_pass(
                            layers,
                            cache,
                            embed([generated[-1]]),
                            step=s,
                            verbose=False,
                        )
                        new = [int(logits[0, -1].argmax())]
                        tag = f" {proposal_source}-off"
                    else:
                        # The target cache and ``new`` are committed now.
                        # Optional bookkeeping may disable later proposals,
                        # but it must never re-feed the old pending token.
                        try:
                            commit = getattr(
                                universal_drafter, "commit_verified", None
                            )
                            if callable(commit):
                                draft_decision = commit(
                                    accepted, drafts, new
                                )
                            else:
                                universal_drafter.record_verified(
                                    accepted, len(new)
                                )
                                draft_decision = None
                            if (
                                isinstance(draft_decision, dict)
                                and draft_decision.get(
                                    "proposals_enabled"
                                ) is False
                            ):
                                uag_active = False
                                tag += " runtime-disabled"
                            if step_evidence is not None and draft_phase:
                                step_evidence["draft_phase"] = draft_phase
                            if verifier_events and draft_phase:
                                verifier_events[-1]["draft_phase"] = draft_phase
                            if accepted == 0:
                                uag_consecutive_misses += 1
                            else:
                                uag_consecutive_misses = 0
                            if fixed_draft_width:
                                uag_width = fixed_draft_width
                                tag += " fixed"
                            elif not uag_qualified:
                                if (
                                    accepted == len(drafts)
                                    and accepted >= 2
                                ):
                                    uag_qualified = True
                                    uag_width = uag_max_drafts
                                    tag += " qualified"
                                elif accepted == 0:
                                    uag_active = False
                                    tag += " disabled"
                                else:
                                    uag_width = uag_probe_drafts
                                    tag += " probing"
                            elif accepted == len(drafts):
                                uag_width = uag_max_drafts
                            elif accepted == 0:
                                if uag_consecutive_misses >= 2:
                                    uag_active = False
                                    tag += " disabled"
                                else:
                                    uag_width = uag_probe_drafts
                                    tag += " reprobe"
                            else:
                                uag_width = max(
                                    uag_probe_drafts,
                                    min(uag_max_drafts, 2 * accepted),
                                )
                        except Exception as exc:
                            record_failure = getattr(
                                universal_drafter, "record_failure", None
                            )
                            if callable(record_failure):
                                record_failure()
                            abort = getattr(
                                universal_drafter, "abort_proposal", None
                            )
                            if callable(abort):
                                abort()
                            elif not callable(record_failure):
                                universal_drafter.failures += 1
                            uag_active = False
                            tag += " bookkeeping-off"
                            notice(
                                f"[{proposal_source}] post-verifier "
                                "bookkeeping failed "
                                f"({type(exc).__name__}: {exc}); keeping "
                                "certified tokens and disabling future drafts"
                            )
        elif uag_active:
            # There is no room for a draft plus a verifier bonus. Finish with
            # the ordinary target and leave the reusable assistant resident.
            logits = forward_pass(
                layers,
                cache,
                embed([generated[-1]]),
                step=s,
                verbose=False,
            )
            new = [int(logits[0, -1].argmax())]
            tag = " uag-tail"
        elif deep:
            if exact_spec_case is not None or step_evidence is not None:
                new, tag = _spec_step_deep(
                    layers,
                    cache,
                    embed,
                    history,
                    generated[-1],
                    s,
                    remaining,
                    exact_spec_case=exact_spec_case,
                    evidence=step_evidence,
                    verifier_events=verifier_events,
                )
            else:
                if verifier_events is None:
                    new, tag = _spec_step_deep(
                        layers,
                        cache,
                        embed,
                        history,
                        generated[-1],
                        s,
                        remaining,
                    )
                else:
                    new, tag = _spec_step_deep(
                        layers,
                        cache,
                        embed,
                        history,
                        generated[-1],
                        s,
                        remaining,
                        verifier_events=verifier_events,
                    )
        else:
            draft = (
                ngram_draft(history)
                if spec and remaining >= 2
                else None
            )
            if draft is not None:
                new, tag, _accepted = _verify_draft_tokens_exact(
                    layers,
                    cache,
                    embed,
                    generated[-1],
                    [draft],
                    s,
                    remaining=remaining,
                    source="spec",
                    record_spec_stats=True,
                    evidence=step_evidence,
                    verifier_events=verifier_events,
                )
            else:
                logits = forward_pass(layers, cache, embed([generated[-1]]),
                                      step=s, verbose=False)
                new = [int(logits[0, -1].argmax())]
        # A verifier can accept several tokens in one pass. Bound the burst
        # before invoking callbacks or structured logging so max_new remains a
        # real API contract and throughput cannot be inflated by over-emission.
        stop_at = next((i for i, token in enumerate(new)
                        if token in stop_ids), None)
        if stop_at is not None:
            new = new[:stop_at + 1]
        new = new[:max_new - len(generated)]
        if step_evidence is not None and step_evidence:
            step_evidence["committed_emitted_token_ids"] = list(new)
            if exact_spec_case is not None:
                oracle_tail_index = _validate_spec_oracle_step(
                    exact_spec_case,
                    step_evidence,
                    oracle_tail_index,
                    [*generated, *new],
                )
        for t in new:
            emit(t)
        if step_evidence is not None and step_evidence:
            if on_step_evidence is not None:
                on_step_evidence(s, dict(step_evidence))
        if log is not None:
            # A callback may retain or mutate its argument; keep the generation
            # state private while avoiding this snapshot entirely when no
            # logger was requested (the OpenAI server's normal path).
            log(s, tag, t0, list(generated))
        s += 1
        if any(token in stop_ids for token in new):
            break
    if exact_spec_case is not None:
        _validate_spec_oracle_completion(
            exact_spec_case, generated, oracle_tail_index
        )
    finish_drafter()
    return generated


def generate(
    layers,
    cache,
    embed,
    ids,
    max_new,
    spec=None,
    on_token=None,
    verbose_prefill=False,
    log=None,
    universal_drafter=None,
    on_notice=None,
    exact_spec_case=None,
    on_step_evidence=None,
    verifier_events=None,
    stop_token_ids=None,
    prefilled_tokens=0,
):
    """Public generation entrypoint with fail-safe drafter cleanup."""
    try:
        return _generate(
            layers,
            cache,
            embed,
            ids,
            max_new,
            spec=spec,
            on_token=on_token,
            verbose_prefill=verbose_prefill,
            log=log,
            universal_drafter=universal_drafter,
            on_notice=on_notice,
            exact_spec_case=exact_spec_case,
            on_step_evidence=on_step_evidence,
            verifier_events=verifier_events,
            stop_token_ids=stop_token_ids,
            prefilled_tokens=prefilled_tokens,
        )
    except BaseException:
        finish = getattr(universal_drafter, "finish_request", None)
        if callable(finish):
            try:
                finish()
            except Exception as cleanup_error:
                message = (
                    "[native-dspark] request cleanup failed safely "
                    f"({type(cleanup_error).__name__}: {cleanup_error})"
                )
                try:
                    on_notice(message) if on_notice is not None else print(
                        message, flush=True
                    )
                except Exception:
                    pass
        raise


TOTAL_EXPERTS = 82432
EXPERT_SPAN = 17547264


def check_expert_pool():
    """Streaming is the fallback, not the goal. Warn clearly when the expert pool
    isn't fully local, because every novel prompt pays for it over the network."""
    import shutil
    n, _ = k3loader.cache_totals()
    if n >= TOTAL_EXPERTS:
        return
    missing = TOTAL_EXPERTS - n
    need = missing * EXPERT_SPAN
    free = shutil.disk_usage(ROOT).free
    print("=" * 72)
    print(f"  STREAMING MODE — {n:,} of {TOTAL_EXPERTS:,} experts are local "
          f"({n/TOTAL_EXPERTS*100:.1f}%)")
    print()
    print("  Experts that aren't on disk get fetched from Hugging Face while you")
    print("  generate. Every token needs 25.8 GB of expert data:")
    print("      from local disk   ~4 s      ->  roughly 60-76 s per token")
    print("      over the network  minutes   ->  roughly 3+ min per token")
    print()
    if free - need > 100e9:
        print(f"  Downloading the rest is a one-time cost ({need/1e12:.2f} TB, you have "
              f"{free/1e12:.2f} TB free)")
        print("  and makes every prompt run at full speed:")
        print()
        print("      python tools/fetch_experts_all.py        # resumable, run anytime")
    else:
        short = (need + 100e9 - free) / 1e12
        print(f"  Finishing the download needs {need/1e12:.2f} TB + 100 GB headroom, but only")
        print(f"  {free/1e12:.2f} TB is free — about {short:.2f} TB short. Freeing that space is")
        print("  the single biggest speedup available here. Partial helps too:")
        print()
        print("      python tools/fetch_experts_all.py --layers 1-40")
    print("=" * 72, flush=True)


def _build_cli_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=None,
                    help="cap on generated tokens; default: run until the model "
                         "finishes (chat mode) or until Ctrl-C — both stop cleanly")
    ap.add_argument("--chat", action="store_true", help="use the K3 chat template")
    ap.add_argument(
        "--chat-no-thinking",
        action="store_true",
        help=(
            "render the authoritative K3 chat template with thinking=False; "
            "requires --chat and is useful for bounded final-answer smoke tests"
        ),
    )
    ap.add_argument(
        "--stats",
        action="store_true",
        help="show live cumulative decode speed and draft acceptance",
    )
    ap.add_argument("--events-jsonl",
                    help="write an exclusive, flushed JSONL run-event stream "
                         "(used by tools/bench.py)")
    return ap


def _clean_chat_output(args):
    """Whether stdout should be a normal uninterrupted chat response."""
    # K3_PROFILE explicitly requests per-pass diagnostics, so it behaves like
    # --stats rather than silently buffering the requested live profiler.
    return bool(args.chat and not args.stats and not PROFILE)


class _CleanChatDisplay:
    """Write decoded chat fragments contiguously, without diagnostic framing."""

    def __init__(self, enabled, stream=None):
        self.enabled = bool(enabled)
        self.stream = stream if stream is not None else sys.stdout
        self.started = False
        self.finished = False
        self.pending = []

    def queue(self, text):
        if not self.enabled or self.finished:
            return
        self.pending.append(text)

    def flush(self):
        if not self.enabled or self.finished or not self.pending:
            return
        if not self.started:
            self.stream.write("\n=== RESPONSE ===\n")
            self.started = True
        self.stream.write("".join(self.pending))
        self.pending.clear()
        self.stream.flush()

    def finish(self, tail=""):
        if not self.enabled or self.finished:
            return
        if tail:
            self.queue(tail)
        if not self.pending and not self.started:
            self.queue("")
        self.flush()
        self.stream.write("\n")
        self.stream.flush()
        self.finished = True


class _CleanRuntimeStdout:
    """Pass prefill logs through, then hold diagnostics until chat is complete."""

    def __init__(self, display, stream=None):
        self.display = display
        self.stream = stream if stream is not None else sys.stdout
        self.pending = []

    def write(self, text):
        if self.display.started:
            self.pending.append(text)
            return len(text)
        return self.stream.write(text)

    def flush(self):
        if not self.display.started:
            self.stream.flush()

    def drain(self):
        text = "".join(self.pending)
        self.pending.clear()
        return text

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    global _SPEC_EVIDENCE_ENABLED, _SPEC_ORACLE
    ap = _build_cli_parser()
    args = ap.parse_args()
    events = EventLog(args.events_jsonl)
    runtime_io_run_start = (
        runtime_io_telemetry.snapshot() if events.enabled else None
    )
    clean_chat = _clean_chat_output(args)

    from transformers import AutoTokenizer
    import universal_draft

    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "k3-meta"), trust_remote_code=True)
    if args.chat_no_thinking and not args.chat:
        ap.error("--chat-no-thinking requires --chat")
    if args.chat:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            thinking=not args.chat_no_thinking,
        )
    else:
        ids = tok.encode(args.prompt)
    if args.max_new is not None and args.max_new < 0:
        ap.error("--max-new must be non-negative")
    max_new = (
        args.max_new if args.max_new is not None else 1_000_000
    )  # effectively: until EOS or Ctrl-C
    _SPEC_EVIDENCE_ENABLED = events.enabled
    _SPEC_VERIFIER_EVENTS.clear()
    _SPEC_ORACLE = _load_spec_oracle(
        ids, chat=args.chat, max_new=max_new
    )
    self_draft_config = _self_draft_config()
    uag_mode = os.environ.get("K3_UAG_DRAFT", "auto").strip().lower()
    native_dspark_requested = uag_mode == "native-dspark"
    if self_draft_config is not None and (
        native_dspark_requested or universal_draft.requested()
    ):
        raise ValueError(
            "K3_SELF_DRAFT_LAYERS and K3_UAG_DRAFT cannot be enabled together"
        )
    if _SPEC_ORACLE is not None or self_draft_config is not None:
        universal_drafter = None
    elif native_dspark_requested:
        if DEV.type != "cuda":
            raise RuntimeError("native-dspark P1 currently requires CUDA")
        import dspark_draft
        universal_drafter = dspark_draft.NativeDSparkDrafter.from_environment(
            ROOT
        )
    else:
        universal_drafter = universal_draft.load_local_drafter(ROOT, tok, DEV)
    run_started_ns = time.perf_counter_ns()
    events.emit(
        "run_start",
        argv=sys.argv,
        prompt=args.prompt,
        chat=args.chat,
        chat_thinking=(not args.chat_no_thinking) if args.chat else None,
        max_new=max_new,
        input_token_ids=ids,
        runtime_io=runtime_io_run_start,
        config={
            "device": str(DEV),
            "spine": SPINE,
            "dtype": str(DT),
            "approx": APPROX,
            "templates": TEMPLATES,
            "template_arena": bool(_TEMPLATE_ARENA_STORAGE is not None),
            "int8_kda_qkv_requested": _INT8_KDA_QKV_REQUESTED,
            "int8_kda_qkv_eligible": INT8_KDA_QKV,
            "int8_kda_storage": _INT8_KDA_STORAGE_MODE,
            "int8_kda_stage_sync": _INT8_KDA_STAGE_SYNC_MODE,
            "int8_shared_experts_requested": _INT8_SHARED_REQUESTED,
            "int8_shared_experts_eligible": INT8_SHARED_EXPERTS,
            "int8_shared_stage_sync": _INT8_SHARED_STAGE_SYNC_MODE,
            "int8_lm_head_requested": _INT8_LM_HEAD_REQUESTED,
            "int8_lm_head_eligible": INT8_LM_HEAD,
            "universal_draft_requested": bool(
                native_dspark_requested or universal_draft.requested()
            ),
            "universal_draft_loaded": universal_drafter is not None,
            "self_draft_requested": self_draft_config is not None,
            "self_draft": (
                {
                    **self_draft_config,
                    "active_layers": list(
                        self_draft_config["active_layers"]
                    ),
                    "skipped_layers": list(
                        self_draft_config["skipped_layers"]
                    ),
                }
                if self_draft_config is not None else None
            ),
            "packed_q8_backend": _PACKED_Q8_BACKEND.status(),
            "packed_q8_head_backend": _PACKED_Q8_HEAD_BACKEND.status(),
            "packed_q8_shared_backend": _PACKED_Q8_SHARED_BACKEND.status(),
            "packed_q8_shared_down_backend": _PACKED_Q8_SHARED_DOWN_BACKEND.status(),
            "mla_cpu_sdpa": attn_fast.cpu_sdpa_status(),
            "preload": PRELOAD,
            "spine_preload": PRELOAD,
            "spine_preload_depth": SPINE_PRELOAD_DEPTH,
            "pin_layers": PIN_N,
            "spine_stream_nocache": _SPINE_STREAM_NOCACHE,
            "spine_stream_nocache_requested": _STREAM_SPEC,
            "spine_resident_requested_bytes": _RESIDENT_BYTES,
            "spine_resident_layers": len(_rset),
            "spine_resident_bytes": _rbytes,
            "spine_anonymous_cache_requested": os.environ.get(
                "K3_SPINE_CACHE_GB"
            ),
            "spine_cache_policy": _SPINE_CACHE_POLICY,
            "spine_reader_threads": spine_fast.READ_THREADS,
            "spine_reader_fdcache": spine_io.FDCACHE,
            "spine_reader_chunk_bytes": spine_io.CHUNK,
            "spine_reader_auto_tuned": _SPINE_READER_AUTO_TUNED,
            "spine_reader_policy": _SPINE_READER_POLICY,
            "cuda_int8_dequant": spine_fast.cuda_dequant_status(DEV),
            "fast_moe": FAST_MOE,
            "moe_backend": MOE_BACKEND,
            "moe_top_k": MOE_TOP_K,
            "base_moe_top_k": BASE_MOE_TOP_K,
            "prune_mode": PRUNE_MODE or None,
            "adaptive_pruning": ADAPTIVE_PRUNING,
            "layer_aware_topk": (
                LAYER_AWARE_TOPK_RUNTIME.status()
                if LAYER_AWARE_TOPK_RUNTIME is not None else None
            ),
            "structural_pruning": (
                STRUCTURAL_RUNTIME.status()
                if STRUCTURAL_RUNTIME is not None else None
            ),
            "num_routed_experts": int(config.num_experts),
            "num_shared_experts": int(config.num_shared_experts),
            "spec": _spec_runtime_status(),
            "spec_exactness_config": _spec_exactness_config(),
            "cpu_moe_batch": CPU_BATCH_ACTIVE,
            "moe_group_size": grouped_moe.GROUP_SIZE,
            "cuda_group_size": CUDA_GROUP_SIZE,
            "cuda_grouped_active": CUDA_GROUPED_ACTIVE,
            "cuda_prefill_grouped_requested": (
                CUDA_PREFILL_GROUPED_REQUESTED
            ),
            "cuda_prefill_grouped_active": CUDA_PREFILL_GROUPED_ACTIVE,
            "cuda_prefill_group_size": CUDA_PREFILL_GROUP_SIZE,
            "cuda_prefill_slots": CUDA_PREFILL_SLOTS,
            "cuda_prefill_completion_order": (
                CUDA_PREFILL_COMPLETION_ORDER
            ),
            "apple_silicon_capability_fingerprint": APPLE_CAPS.fingerprint(),
            "performance_environment": _performance_env(),
            "runtime_io_evidence": bool(
                isinstance(runtime_io_run_start, dict)
                and runtime_io_run_start.get("process_io", {}).get(
                    "available"
                ) is True
            ),
            "layer_io_telemetry": os.environ.get(
                "K3_LAYER_IO_TELEMETRY", "0"
            ) == "1",
            "shared_resident": spine_fast.shared_resident_status(),
            "required_shared_resident_bytes": int(os.environ.get(
                "K3_REQUIRE_SHARED_RESIDENT_BYTES", "0"
            ) or 0),
        },
    )
    check_expert_pool()
    print(f"prompt tokens ({len(ids)}): {ids}", flush=True)

    layers = build_layers()
    cache = ml.KimiDynamicCache(config)
    embed = LazyEmbed()
    if self_draft_config is not None:
        def self_draft_forward(
            draft_cache,
            token_ids,
            active_layers,
            phase,
        ):
            del phase
            return forward_pass(
                layers,
                draft_cache,
                embed(token_ids),
                step=int(_step_ctx.get("step", 0)),
                verbose=False,
                active_layer_ids=active_layers,
            )

        universal_drafter = self_draft.LayerSubsetSelfDrafter(
            total_layers=NL,
            active_layers=self_draft_config["active_layers"],
            fixed_target_drafts=self_draft_config["depth"],
            make_cache=lambda: ml.KimiDynamicCache(config),
            forward_tokens=self_draft_forward,
            snapshot_states=snapshot_states,
            restore_states=restore_states,
            io_snapshot=(
                runtime_io_telemetry.snapshot if events.enabled else None
            ),
            io_delta=(
                runtime_io_telemetry.delta if events.enabled else None
            ),
            cuda_status=(
                _cuda_moe_runtime_status if events.enabled else None
            ),
            device=str(DEV),
        )
    prefill_started_ns = time.perf_counter_ns()
    if args.max_new is None and not args.chat:
        print("note: raw completions have no natural end — press Ctrl-C to stop "
              "cleanly, or pass --max-new N", flush=True)
    print(f"=== prefill: {len(ids)} tokens through 93 layers ===", flush=True)
    state = {"first": True}
    generated = []   # mirrored via on_token so Ctrl-C still has the text
    stream_decoder = IncrementalTokenDecoder(tok)
    step_deltas = []
    step_spec_evidence = {}
    clean_display = _CleanChatDisplay(clean_chat)
    runtime_stdout = _CleanRuntimeStdout(clean_display)
    chat_stop_ids = (
        {EOS_ID, CHAT_RESPONSE_CLOSE_ID}
        if args.chat_no_thinking else {EOS_ID}
    )
    track_step_deltas = not clean_chat or events.enabled
    # Keep the ordinary benchmark path free of formatter calls and status
    # snapshots; the display is strictly opt-in.
    live_stats = LiveDecodeStats(True) if args.stats else None

    def on_token(t):
        generated.append(t)
        # The chat stop marker controls generation but is not assistant text.
        # Preserve the established diagnostic rendering in raw/stats modes.
        delta = (
            ""
            if clean_chat and t in chat_stop_ids
            else stream_decoder.append(t)
        )
        if clean_chat:
            # Queue before timing, token formatting, or evidence writes so a
            # later interruption cannot hide text K3 already emitted.
            clean_display.queue(delta)
        if track_step_deltas:
            step_deltas.append(delta)
        if state["first"]:
            state["first"] = False
            state["logged_count"] = 1
            duration_ns = time.perf_counter_ns() - prefill_started_ns
            text = tok.decode([t])
            events.emit(
                "prefill_done",
                duration_ns=duration_ns,
                emitted_token_ids=[t],
                emitted_token_text=[text],
                runtime_io=(
                    runtime_io_telemetry.snapshot() if events.enabled else None
                ),
                cuda_moe=(
                    _cuda_moe_runtime_status() if events.enabled else None
                ),
            )
            if not clean_chat:
                print(f"[prefill done in {duration_ns/1e9:.6f}s] "
                      f"first token: {t!r} = {delta!r}", flush=True)
                if live_stats is not None:
                    print(
                        live_stats.record_prefill(duration_ns, len(ids)),
                        flush=True,
                    )
            step_deltas.clear()
            if clean_chat:
                clean_display.flush()
        elif clean_chat and not events.enabled:
            # With no evidence logger there is no decode timestamp to protect;
            # stream each token immediately and avoid enabling per-pass clocks.
            clean_display.flush()

    def log(s, tag, t0, gen):
        duration_ns = time.perf_counter_ns() - t0
        start = state.get("logged_count", 0)
        emitted = gen[start:]
        state["logged_count"] = len(gen)
        delta = "".join(step_deltas)
        step_deltas.clear()
        if events.enabled:
            # Evidence mode intentionally pays for a cumulative decode; the
            # default performance path never does quadratic prefix rendering.
            events.emit("decode_step", step=s, duration_ns=duration_ns, tag=tag,
                        emitted_token_ids=emitted,
                        emitted_token_text=[tok.decode([t]) for t in emitted],
                        cumulative_token_ids=gen, cumulative_text=tok.decode(gen),
                        runtime_io=runtime_io_telemetry.snapshot(),
                        cuda_moe=_cuda_moe_runtime_status(),
                        spec=_spec_runtime_status(),
                        speculation=step_spec_evidence.pop(s, None))
        if clean_chat:
            # duration_ns and the JSONL event are complete before terminal I/O,
            # preserving the benchmark timing contract.
            clean_display.flush()
            return
        print(f"[token {s}: {duration_ns/1e9:.6f}s{tag}] "
              f"+{delta!r}", flush=True)
        if live_stats is not None:
            print(
                live_stats.record_decode(
                    duration_ns,
                    len(emitted),
                    (
                        universal_drafter.status()
                        if universal_drafter is not None else None
                    ),
                ),
                flush=True,
            )
        print("   ", k3loader.cache_report(), flush=True)

    status = "ok"
    interrupted = False
    try:
        stdout_context = (
            contextlib.redirect_stdout(runtime_stdout)
            if clean_chat else contextlib.nullcontext()
        )
        with stdout_context:
            generate(
                layers,
                cache,
                embed,
                ids,
                max_new,
                on_token=on_token,
                verbose_prefill=True,
                log=log if (not clean_chat or events.enabled) else None,
                universal_drafter=universal_drafter,
                exact_spec_case=_SPEC_ORACLE,
                on_step_evidence=(
                    (lambda step, evidence: step_spec_evidence.__setitem__(
                        step, evidence
                    ))
                    if events.enabled else None
                ),
                verifier_events=_SPEC_VERIFIER_EVENTS,
                stop_token_ids=chat_stop_ids,
            )
    except KeyboardInterrupt:
        status = "interrupted"
        interrupted = True
        if not clean_chat:
            print("\n[stopped by Ctrl-C]", flush=True)
    except BaseException as exc:
        if clean_chat:
            try:
                clean_display.finish(stream_decoder.finish())
            except Exception:
                pass
            diagnostics = runtime_stdout.drain().strip()
            if diagnostics:
                try:
                    print(diagnostics, file=sys.stderr, flush=True)
                except Exception:
                    pass
        try:
            runtime_io_error = (
                runtime_io_telemetry.snapshot() if events.enabled else None
            )
            events.emit(
                "run_error",
                error_type=type(exc).__name__,
                message=str(exc),
                duration_ns=time.perf_counter_ns() - run_started_ns,
                emitted_token_ids=generated,
                runtime_io=runtime_io_error,
                runtime_io_deltas={
                    "process_lifetime": runtime_io_telemetry.delta(
                        _RUNTIME_IO_PROCESS_START, runtime_io_error
                    ),
                    "run": runtime_io_telemetry.delta(
                        runtime_io_run_start, runtime_io_error
                    ),
                } if runtime_io_error is not None else None,
                runtime={
                    "cuda_moe": _cuda_moe_runtime_status(),
                    "cuda_int8_dequant": spine_fast.cuda_dequant_status(DEV),
                    "spine_preload": _spine_preload_runtime_status(),
                    "int8_kda_qkv": _int8_kda_qkv_runtime_status(),
                    "int8_shared_experts": _int8_shared_runtime_status(),
                    "int8_lm_head": _lm_head_runtime_status(),
                    "layer_aware_topk": (
                        LAYER_AWARE_TOPK_RUNTIME.status()
                        if LAYER_AWARE_TOPK_RUNTIME is not None else None
                    ),
                    "structural_pruning": (
                        STRUCTURAL_RUNTIME.status()
                        if STRUCTURAL_RUNTIME is not None else None
                    ),
                    "spec": _spec_runtime_status(_SPEC_VERIFIER_EVENTS),
                    "mla_cpu_sdpa": attn_fast.cpu_sdpa_status(),
                },
            )
        except Exception:
            pass
        try:
            events.close()
        except Exception:
            pass
        raise
    decoder_tail = stream_decoder.finish()
    if clean_chat:
        clean_display.finish(decoder_tail)
        diagnostics = runtime_stdout.drain().strip()
        if diagnostics:
            print(diagnostics, file=sys.stderr, flush=True)
        if interrupted:
            print("[stopped by Ctrl-C]", flush=True)
    elif decoder_tail:
        print(f"[decoder tail] +{decoder_tail!r}", flush=True)
    # Stop tokens prove termination in emitted-token telemetry, but never form
    # part of assistant content or a quality oracle.  This matters for bounded
    # non-thinking chats where K3 emits ``</response>`` before end-of-message.
    emitted_with_eos = list(generated)
    stop_index = next((i for i, token in enumerate(generated)
                       if token in chat_stop_ids), None)
    if stop_index is not None:
        generated = generated[:stop_index]

    if not clean_chat:
        print("\n=== RESULT ===")
        print("completion:", tok.decode(generated))
        print("token ids:", generated)
        rep = spec_decode.report()
        if rep:
            print(rep)
        if universal_drafter is not None:
            uag = universal_drafter.status()
            draft_source = str(
                getattr(universal_drafter, "source", "uag")
            )
            draft_rate = (
                uag["accepted_drafts"] / uag["target_drafts"]
                if uag["target_drafts"]
                else 0.0
            )
            print(
                f"[{draft_source}] proposals {uag['proposals']} | "
                f"tokens {uag['emitted_tokens']} | drafts "
                f"{uag['accepted_drafts']}/{uag['target_drafts']} accepted "
                f"({draft_rate*100:.0f}%) | assistant "
                f"{uag['assistant_tokens']} tokens in {uag['seconds']:.2f}s | "
                f"failures {uag['failures']}"
            )
        es = EXPERT_SEL
        if es["layer_calls"]:
            tk = config.num_experts_per_token
            print(f"[experts] decode: "
                  f"{es['uniq']/es['layer_calls']:.1f} unique/layer "
                  f"over T={es['pos']/es['layer_calls']:.2f} positions "
                  f"= {es['uniq']/(es['layer_calls']*tk):.2f}x a single-token "
                  f"(top-{tk}) read")
    duration_ns = time.perf_counter_ns() - prefill_started_ns
    completion = tok.decode(generated)
    try:
        runtime_io_end = (
            runtime_io_telemetry.snapshot() if events.enabled else None
        )
        events.emit("run_end", status=status, duration_ns=duration_ns,
                    emitted_token_ids=emitted_with_eos,
                    completion_token_ids=generated, completion_text=completion,
                    phase_seconds=TIMES,
                    runtime_io=runtime_io_end,
                    runtime_io_deltas={
                        "process_lifetime": runtime_io_telemetry.delta(
                            _RUNTIME_IO_PROCESS_START, runtime_io_end
                        ),
                        "run": runtime_io_telemetry.delta(
                            runtime_io_run_start, runtime_io_end
                        ),
                    } if runtime_io_end is not None else None,
                    runtime={
                        "cuda_moe": _cuda_moe_runtime_status(),
                        "adaptive_routing": dict(ADAPTIVE_ROUTE_STATS),
                        "layer_aware_topk": (
                            LAYER_AWARE_TOPK_RUNTIME.status()
                            if LAYER_AWARE_TOPK_RUNTIME is not None else None
                        ),
                        "structural_pruning": (
                            STRUCTURAL_RUNTIME.status()
                            if STRUCTURAL_RUNTIME is not None else None
                        ),
                        "cuda_int8_dequant": spine_fast.cuda_dequant_status(DEV),
                        "spine_layer_io": spine_fast.layer_io_snapshot(),
                        "shared_resident": spine_fast.shared_resident_status(),
                        "expert_layer_io": (
                            fetch_v2.layer_expert_io_snapshot()
                            if fetch_v2 is not None else None
                        ),
                        "layer_phase": _layer_phase_status(),
                    "spine_preload": _spine_preload_runtime_status(),
                    "int8_kda_qkv": _int8_kda_qkv_runtime_status(),
                    "int8_shared_experts": _int8_shared_runtime_status(),
                    "int8_lm_head": _lm_head_runtime_status(),
                        "universal_draft": (
                            universal_drafter.status()
                            if universal_drafter is not None
                            and not getattr(
                                universal_drafter, "is_self_draft", False
                            )
                            else None
                        ),
                        "self_draft": (
                            universal_drafter.status()
                            if universal_drafter is not None
                            and getattr(
                                universal_drafter, "is_self_draft", False
                            )
                            else None
                        ),
                        "spec": _spec_runtime_status(_SPEC_VERIFIER_EVENTS),
                        "mla_cpu_sdpa": attn_fast.cpu_sdpa_status(),
                    })
    finally:
        events.close()
    if not clean_chat:
        print(f"total {duration_ns/1e9:.6f}s | times {TIMES}")
        if live_stats is not None:
            print(live_stats.final_line(duration_ns), flush=True)
        print(k3loader.cache_report())
    TRACE.close()


if __name__ == "__main__":
    main()
