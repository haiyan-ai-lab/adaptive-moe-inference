"""fetch_v2: coalesced, persistent-connection expert fetcher for lazy-K3.

Drop-in replacement for k3loader's expert fetch path:
    fetch_expert_raw(layer, eid) -> {"w1": (packed u8, scale u8), "w2": ..., "w3": ...}
    fetch_experts(layer, eids, workers=4, dequant=...)  (same signature/semantics)
    begin_cuda_direct_pread(layer, eids, dequant=False) -> explicit attempt/batch

Differences vs baseline (k3loader._range_fetch):
  * ONE Range request per expert (17.55 MB contiguous span) instead of 6.
  * The HF resolve -> CDN 302 redirect is resolved ONCE per shard and cached
    (signed URL, ~1h validity; auto re-resolve on 403/expiry).
  * Persistent keep-alive connections to the CDN host, small pool (default 4).
  * Optional multi-expert span coalescing in fetch_experts() when selected
    experts are file-adjacent (lexicographic eid order, zero-gap layout).
  * Optional httpx HTTP/2 backend (BACKEND="httpx") for benchmarking.
  * Opt-in CUDA pinned-pread leases with event-proven buffer reuse; disabled by
    default and isolated from every ordinary fetch API.

Expert layout facts (verified against tensor_inventory_offsets.json for all
82432 experts): each expert's 6 tensors are contiguous in-shard in order
w1_p, w1_s, w2_p, w2_s, w3_p, w3_s with fixed sizes; each MoE layer's 896
experts occupy ONE shard, back-to-back with zero gaps, sorted by str(eid).
"""
import atexit
import collections
import fcntl
import ctypes
import http.client
import json
import mmap
import os
import re
import ssl
import stat
import sys
import threading
import time
import urllib.parse
import concurrent.futures

import numpy as np

try:
    from cache_writer import AsyncCacheWriter, atomic_publish
    import model_source
    import runtime_platform
except ImportError:  # imported as tools.fetch_v2 instead of a top-level module
    from .cache_writer import AsyncCacheWriter, atomic_publish
    from . import model_source, runtime_platform

ROOT = os.environ.get("DELTAFIN_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INV_PATH = os.path.join(ROOT, "k3-meta/tensor_inventory_offsets.json")
BASE_HOST = model_source.hf_host()
BASE_PATH = model_source.hf_path()
ECACHE = os.path.join(ROOT, "k3-experts")
os.makedirs(ECACHE, exist_ok=True)

_HERE = os.path.dirname(os.path.abspath(__file__))
IDX_PATH = os.path.join(_HERE, "expert_index.npy")
IDX_META_PATH = os.path.join(_HERE, "expert_index.meta.json")

# ---- fixed intra-expert layout (offset, nbytes, shape) --------------------
EXPERT_SPAN = 17547264
_P, _S = 5505024, 344064
LAYOUT = [
    ("w1_p", 0,            _P, (3072, 1792)),
    ("w1_s", _P,           _S, (3072, 112)),
    ("w2_p", _P + _S,      _P, (3584, 1536)),
    ("w2_s", 2 * _P + _S,  _S, (3584, 96)),
    ("w3_p", 2 * (_P + _S), _P, (3072, 1792)),
    ("w3_s", 3 * _P + 2 * _S, _S, (3072, 112)),
]

USER_AGENT = "k3-lazy-fetch/2.0"
MAX_CONNS = int(os.environ.get("K3_FETCH_CONNS", "4"))
BACKEND = os.environ.get("K3_FETCH_BACKEND", "httpclient")  # or "httpx"
MAX_COALESCE = int(os.environ.get("K3_FETCH_COALESCE", "4"))  # experts per merged range

# ---- local read path (K3_EXPERT_READ) -------------------------------------
# "mmap"  : np.memmap views over the .bin cache; the pages are demand-faulted
#           later, inside the GEMV kernel. Measured 0.87-0.93 GB/s.
# "pread" : the whole layer's selected experts are pread() in parallel by a
#           persistent worker pool into reused page-aligned buffers, so the
#           kernel only ever touches resident memory. Measured ~7.0 GB/s.
EXPERT_READ = os.environ.get("K3_EXPERT_READ", "pread")
# Real F_NOCACHE grid on the 8 TB M1 Max SSD: 8 workers sustained 7.51
# logical GB/s versus 6.91/6.69/6.91 for 4/6/12.  Keep the env override: newer
# chips and different SSD widths must rerun tools/bench_expert_io_grid.py.
PREAD_WORKERS = runtime_platform.configured_cpu_workers(
    "K3_PREAD_WORKERS", 8
)
_IS_DARWIN = sys.platform == "darwin"
_IS_LINUX = sys.platform.startswith("linux")


def _pread_nocache_default(platform):
    return "1" if platform == "darwin" else "0"


# Darwin's proven default uses F_NOCACHE before the read. Linux stays buffered
# by default; an explicit override discards only these completed expert ranges
# with POSIX_FADV_DONTNEED rather than issuing a Darwin fcntl command number.
PREAD_NOCACHE = os.environ.get(
    "K3_PREAD_NOCACHE", _pread_nocache_default(sys.platform)
) == "1"
# Linux O_DIRECT PoC: preserve exact bytes while bypassing page-cache admission
# and writeback churn. Anonymous mmap slots are page-aligned and EXPERT_SPAN is
# 4096-byte aligned. Explicit opt-in only; unsupported platforms fail at import
# rather than silently falling back to buffered reads.
_PREAD_DIRECT_RAW = os.environ.get("K3_PREAD_DIRECT", "0")
if _PREAD_DIRECT_RAW not in ("0", "1"):
    raise ValueError("K3_PREAD_DIRECT must be 0 or 1")
PREAD_DIRECT = _PREAD_DIRECT_RAW == "1"
if PREAD_DIRECT and (not _IS_LINUX or not hasattr(os, "O_DIRECT")):
    raise RuntimeError("K3_PREAD_DIRECT=1 requires Linux os.O_DIRECT")
# free-slot high-water mark; prefill unions (up to 5 x 16 experts/layer) grow the
# pool transiently and are trimmed back to this after the layer is done.
PREAD_MAX_FREE = int(os.environ.get("K3_PREAD_MAX_FREE", "40"))
# how many read_layer() results stay valid at once (buffer recycling depth).
PREAD_DEPTH = int(os.environ.get("K3_PREAD_DEPTH", "2"))
# X4 opt-in: replace one concurrent.futures.Future per raw expert with a
# persistent fixed-width worker ring.  The default remains the proven
# ThreadPoolExecutor path until repeated physical-read layer benchmarks win on
# each hardware/SSD combination.  K3_PREAD_WORKERS remains the capability-keyed
# width knob; never inherit this M1's value blindly on M5.
PREAD_RING = os.environ.get("K3_PREAD_RING", "0") == "1"
# Linux exact decode PoC: use one native io_uring submission for small local
# expert sets (normally the 16 routed experts for one decode layer). Larger
# prefill unions keep the already qualified windowed/threaded pipeline. This is
# default-off and fail-closed; it never silently substitutes buffered reads.
_PREAD_IO_URING_RAW = os.environ.get("K3_PREAD_IO_URING", "0")
if _PREAD_IO_URING_RAW not in ("0", "1"):
    raise ValueError("K3_PREAD_IO_URING must be 0 or 1")
PREAD_IO_URING = _PREAD_IO_URING_RAW == "1"
_PREAD_IO_URING_DIRECT_RAW = os.environ.get(
    "K3_PREAD_IO_URING_DIRECT", "0"
)
if _PREAD_IO_URING_DIRECT_RAW not in ("0", "1"):
    raise ValueError("K3_PREAD_IO_URING_DIRECT must be 0 or 1")
PREAD_IO_URING_DIRECT = _PREAD_IO_URING_DIRECT_RAW == "1"
PREAD_IO_URING_MAX_JOBS = int(os.environ.get(
    "K3_PREAD_IO_URING_MAX_JOBS", "16"
))
_PREAD_IO_URING_PERSISTENT_RAW = os.environ.get(
    "K3_PREAD_IO_URING_PERSISTENT", "0"
)
if _PREAD_IO_URING_PERSISTENT_RAW not in ("0", "1"):
    raise ValueError("K3_PREAD_IO_URING_PERSISTENT must be 0 or 1")
PREAD_IO_URING_PERSISTENT = _PREAD_IO_URING_PERSISTENT_RAW == "1"
PREAD_IO_URING_LANES = int(os.environ.get("K3_PREAD_IO_URING_LANES", "4"))
if PREAD_IO_URING and not _IS_LINUX:
    raise RuntimeError("K3_PREAD_IO_URING=1 requires Linux")
if PREAD_IO_URING_MAX_JOBS <= 0 or PREAD_IO_URING_MAX_JOBS > 64:
    raise ValueError("K3_PREAD_IO_URING_MAX_JOBS must be in 1..64")
if PREAD_IO_URING_PERSISTENT and not PREAD_IO_URING:
    raise ValueError(
        "K3_PREAD_IO_URING_PERSISTENT=1 requires K3_PREAD_IO_URING=1"
    )
if PREAD_IO_URING_LANES <= 0 or PREAD_IO_URING_LANES > 8:
    raise ValueError("K3_PREAD_IO_URING_LANES must be in 1..8")
PREAD_IO_URING_LIB = os.environ.get(
    "K3_PREAD_IO_URING_LIB", os.path.join(_HERE, "libk3_io_uring.so")
)
# CUDA direct-pread is a separate, explicit handshake.  It never changes the
# ordinary fetch_experts()/Metal/HTTP paths: a CUDA consumer must opt in, obtain
# a lease, enqueue its H2D copies, and attach every completion event before the
# batch is cleaned up.  Slots are allocated lazily, so importing fetch_v2 does
# not import torch or initialize CUDA.
CUDA_DIRECT_PREAD = os.environ.get("K3_CUDA_DIRECT_PREAD", "0") == "1"
CUDA_DIRECT_WORKERS = runtime_platform.configured_cpu_workers(
    "K3_CUDA_DIRECT_WORKERS", PREAD_WORKERS
)
CUDA_DIRECT_MAX_SLOTS = max(
    1, int(os.environ.get("K3_CUDA_DIRECT_SLOTS", "32"))
)
# Cache-miss requests historically publish their downloaded bytes synchronously.
# Q13 is opt-in until a real miss-path/full-token A/B establishes that moving
# writes off the request thread beats the extra retained-buffer pressure.
ASYNC_CACHE_WRITE = os.environ.get("K3_ASYNC_CACHE_WRITE", "0") == "1"
CACHE_WRITE_QUEUE = max(1, int(os.environ.get("K3_CACHE_WRITE_QUEUE", "4")))
CACHE_WRITE_WORKERS = max(1, int(os.environ.get("K3_CACHE_WRITE_WORKERS", "1")))
if CACHE_WRITE_WORKERS > CACHE_WRITE_QUEUE:
    CACHE_WRITE_WORKERS = CACHE_WRITE_QUEUE
F_NOCACHE = 48          # <sys/fcntl.h>, Darwin: bypass the unified buffer cache

stats = {
    "expert_http": 0, "expert_disk": 0, "http_bytes": 0, "http_s": 0.0,
    "requests": 0, "new_conns": 0, "conn_s": 0.0, "resolves": 0,
    "resolve_s": 0.0, "retries": 0, "coalesced_spans": 0,
    "pread_experts": 0, "pread_bytes": 0, "pread_s": 0.0, "pread_slots": 0,
    "pread_direct_reads": 0,
    "prefetch_hits": 0, "prefetch_wasted": 0, "npz_experts": 0,
    "grouped_calls": 0, "grouped_yields": 0, "grouped_fallbacks": 0,
    "grouped_eager_batches": 0, "grouped_eager_submitted": 0,
    "grouped_eager_wait_ns": 0, "grouped_eager_first_ready_ns": 0,
    "grouped_eager_canceled": 0, "grouped_eager_drained": 0,
    "grouped_eager_retired": 0, "grouped_eager_failures": 0,
    "grouped_eager_max_inflight": 0,
    "grouped_window_batches": 0, "grouped_window_submitted": 0,
    "grouped_window_wait_ns": 0, "grouped_window_first_ready_ns": 0,
    "grouped_window_all_ready_ns": 0, "grouped_window_slot_high_water": 0,
    "grouped_window_canceled": 0, "grouped_window_drained": 0,
    "grouped_window_released": 0, "grouped_window_failures": 0,
    "grouped_window_completion_batches": 0,
    "grouped_window_completion_yields": 0,
    "grouped_window_reordered_yields": 0,
    "pread_ring_batches": 0, "pread_ring_jobs": 0,
    "pread_ring_canceled": 0, "pread_ring_failures": 0,
    "pread_io_uring_batches": 0, "pread_io_uring_jobs": 0,
    "pread_io_uring_completions": 0, "pread_io_uring_bytes": 0,
    "pread_io_uring_wait_ns": 0, "pread_io_uring_first_ready_ns": 0,
    "pread_io_uring_all_ready_ns": 0,
    "pread_io_uring_direct_jobs": 0, "pread_io_uring_failures": 0,
    "pread_io_uring_persistent_contexts": 0,
    "pread_io_uring_persistent_context_setup_ns": 0,
    "pread_io_uring_persistent_reuses": 0,
    "pread_io_uring_persistent_pool_wait_ns": 0,
    "pread_io_uring_persistent_submit_setup_ns": 0,
    "pread_retries": 0, "pread_local_failures": 0,
    "cache_write_enqueued": 0, "cache_write_sync": 0,
    "cache_write_sync_fallbacks": 0, "cache_write_completed": 0,
    "cache_write_failures": 0, "cache_write_bytes": 0,
    "cuda_direct_batches": 0, "cuda_direct_fallbacks": 0,
    "cuda_direct_reads": 0, "cuda_direct_bytes": 0, "cuda_direct_s": 0.0,
    "cuda_direct_slots": 0, "cuda_direct_read_failures": 0,
    "cuda_direct_fence_waits": 0, "cuda_direct_quarantines": 0,
}
_stats_lock = threading.Lock()
LAYER_IO_ENABLED = os.environ.get("K3_LAYER_IO_TELEMETRY", "0") == "1"
_layer_expert_io = {}
_layer_expert_io_lock = threading.Lock()
_cache_observer = None
_cache_writer_instance = None
_cache_writer_lock = threading.Lock()
_cache_writer_atexit_registered = False


def _apply_pread_nocache(fd):
    """Before-read Darwin cache bypass; command 48 is invalid on Linux."""
    if not (_IS_DARWIN and PREAD_NOCACHE):
        return False
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return True


def _drop_linux_pread_cache(fd):
    """After-read Linux cache eviction for the explicit nocache override."""
    if not (_IS_LINUX and PREAD_NOCACHE):
        return False
    advise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or dontneed is None:
        return False
    try:
        advise(fd, 0, 0, dontneed)
    except OSError:
        return False
    return True


def _initial_raw_presence():
    """Validate raw expert spans once; hot-path membership is then syscall-free."""
    present = set()
    try:
        entries = os.scandir(ECACHE)
    except FileNotFoundError:
        return present
    with entries:
        for ent in entries:
            if not ent.name.endswith(".bin"):
                continue
            try:
                info = ent.stat(follow_symlinks=False)
                if (
                    stat.S_ISREG(info.st_mode)
                    and info.st_size == EXPERT_SPAN
                ):
                    present.add(ent.name)
            except OSError:
                continue
    return present


_raw_presence = _initial_raw_presence()
_raw_presence_lock = threading.Lock()


def _bump(**kw):
    with _stats_lock:
        for k, v in kw.items():
            stats[k] += v


def _stat_max(key, value):
    with _stats_lock:
        stats[key] = max(stats[key], value)


def snapshot_stats():
    """Return one lock-consistent, detached copy of fetch telemetry."""
    with _stats_lock:
        return dict(stats)


def _record_layer_expert_io(
    layer, requested, completed, wait_ns, elapsed_ns, mode
):
    if not LAYER_IO_ENABLED:
        return
    layer = int(layer)
    requested = max(0, int(requested))
    completed = max(0, int(completed))
    with _layer_expert_io_lock:
        record = _layer_expert_io.setdefault(layer, {
            "calls": 0,
            "requested_experts": 0,
            "completed_experts": 0,
            "expert_bytes": 0,
            "wait_ns": 0,
            "elapsed_ns": 0,
            "modes": {},
        })
        record["calls"] += 1
        record["requested_experts"] += requested
        record["completed_experts"] += completed
        record["expert_bytes"] += completed * EXPERT_SPAN
        record["wait_ns"] += max(0, int(wait_ns))
        record["elapsed_ns"] += max(0, int(elapsed_ns))
        record["modes"][str(mode)] = record["modes"].get(str(mode), 0) + 1


def reset_layer_expert_io_stats():
    with _layer_expert_io_lock:
        _layer_expert_io.clear()


def layer_expert_io_snapshot():
    with _layer_expert_io_lock:
        by_layer = {
            str(layer): {
                **record,
                "modes": dict(sorted(record["modes"].items())),
            }
            for layer, record in sorted(_layer_expert_io.items())
        }
    totals = {
        "layers": len(by_layer),
        "calls": 0,
        "requested_experts": 0,
        "completed_experts": 0,
        "expert_bytes": 0,
        "wait_ns": 0,
        "elapsed_ns": 0,
    }
    for record in by_layer.values():
        for key in tuple(totals)[1:]:
            totals[key] += record[key]
    return {"enabled": LAYER_IO_ENABLED, "totals": totals, "by_layer": by_layer}


def set_cache_observer(observer):
    """Install a cheap callback invoked after an expert file is published."""
    global _cache_observer
    _cache_observer = observer


def _cache_write_published(path, nbytes):
    # Atomic rename is the visibility boundary. Presence and telemetry are
    # published only afterward, from the same writer thread.
    with _raw_presence_lock:
        _raw_presence.add(os.path.basename(path))
    _bump(cache_write_completed=1, cache_write_bytes=nbytes)
    if _cache_observer is not None:
        _cache_observer(path)


def _cache_write_error(path, stage, exc):
    # The demand request may already have returned its downloaded bytes. Keep
    # persistence failures observable; an unpublished path remains absent and
    # will be fetched again on the next demand.
    del path, stage, exc
    _bump(cache_write_failures=1)


def _shutdown_cache_writer_at_exit():
    try:
        status = shutdown_cache_writes(raise_errors=False)
        if status["failures"]:
            print(
                "[fetch_v2] asynchronous cache write failures: "
                f"{status['failures']} (inspect cache_write_status())",
                flush=True,
            )
    except Exception as exc:
        print(f"[fetch_v2] cache writer shutdown failed: {exc}", flush=True)


def _get_cache_writer():
    global _cache_writer_instance, _cache_writer_atexit_registered
    with _cache_writer_lock:
        if _cache_writer_instance is None:
            _cache_writer_instance = AsyncCacheWriter(
                max_pending=CACHE_WRITE_QUEUE,
                workers=CACHE_WRITE_WORKERS,
                name="k3-cache-write",
            )
        if not _cache_writer_atexit_registered:
            atexit.register(_shutdown_cache_writer_at_exit)
            _cache_writer_atexit_registered = True
        return _cache_writer_instance


def cache_write_status():
    """Return live async-publication state without blocking."""
    if _cache_writer_instance is None:
        return {
            "submitted": 0, "completed": 0, "publish_failures": 0,
            "callback_failures": 0, "failures": 0, "bytes": 0,
            "pending": 0, "pending_peak": 0, "backpressure_events": 0,
            "backpressure_s": 0.0, "recent_failures": [],
            "accepting": ASYNC_CACHE_WRITE, "stopped": False,
            "max_pending": CACHE_WRITE_QUEUE, "workers": CACHE_WRITE_WORKERS,
            "alive_workers": 0,
        }
    return _cache_writer_instance.snapshot()


def flush_cache_writes(raise_errors=True):
    """Drain accepted cache writes; synchronous mode is an immediate no-op."""
    if _cache_writer_instance is None:
        return cache_write_status()
    return _cache_writer_instance.flush(raise_errors=raise_errors)


def shutdown_cache_writes(raise_errors=True):
    """Permanently stop and drain this process's asynchronous cache writer."""
    if _cache_writer_instance is None:
        return cache_write_status()
    return _cache_writer_instance.shutdown(raise_errors=raise_errors)


# ---------------------------------------------------------------------------
# expert index: (layer, eid) -> (shard name, absolute byte start)
# ---------------------------------------------------------------------------
_index = None          # dict (L, E) -> (shard_num, start)
_shard_template = None
_index_lock = threading.Lock()


def _build_index():
    inv = json.load(open(INV_PATH))
    pat = re.compile(r"language_model\.model\.layers\.(\d+)\.block_sparse_moe"
                     r"\.experts\.(\d+)\.w1\.weight_packed$")
    rows, template = [], None
    for name, t in inv.items():
        m = pat.match(name)
        if not m:
            continue
        L, E = int(m.group(1)), int(m.group(2))
        start = 8 + t["hlen"] + t["offsets"][0]
        snum = int(t["shard"].split("-")[1])
        rows.append((L, E, snum, start, start + EXPERT_SPAN))
        if template is None:
            template = re.sub(r"(?<=model-)\d+", "{:05d}", t["shard"], count=1)
    arr = np.array(sorted(rows), dtype=np.int64)
    tmp = IDX_PATH + f".tmp{os.getpid()}"
    np.save(tmp, arr)
    os.replace(tmp + ".npy" if os.path.exists(tmp + ".npy") else tmp, IDX_PATH)
    json.dump({"shard_template": template}, open(IDX_META_PATH, "w"))
    return arr, template


def _get_index():
    global _index, _shard_template
    if _index is not None:
        return _index
    with _index_lock:
        if _index is None:
            if os.path.exists(IDX_PATH) and os.path.exists(IDX_META_PATH):
                arr = np.load(IDX_PATH)
                _shard_template = json.load(open(IDX_META_PATH))["shard_template"]
            else:
                arr, _shard_template = _build_index()
            _index = {(int(r[0]), int(r[1])): (int(r[2]), int(r[3])) for r in arr}
    return _index


def expert_span(layer, eid):
    """(shard_name, abs_start, abs_end) for one expert's contiguous 6-tensor span."""
    snum, start = _get_index()[(layer, eid)]
    return _shard_template.format(snum), start, start + EXPERT_SPAN


# ---------------------------------------------------------------------------
# redirect resolver: shard -> signed CDN URL (cached, thread-safe)
# ---------------------------------------------------------------------------
_ssl_ctx = ssl.create_default_context()
_resolved = {}          # shard -> (host, path_with_query, expires_epoch)
_resolve_lock = threading.Lock()


def _resolve(shard, force=False):
    now = time.time()
    with _resolve_lock:
        ent = _resolved.get(shard)
        if ent and not force and ent[2] - now > 300:
            return ent
    t0 = time.time()
    c = http.client.HTTPSConnection(BASE_HOST, timeout=30, context=_ssl_ctx)
    try:
        c.request("HEAD", BASE_PATH + shard,
                  headers={"User-Agent": USER_AGENT})
        r = c.getresponse()
        r.read()
        if r.status not in (301, 302, 303, 307, 308):
            raise IOError(f"resolve {shard}: expected redirect, got {r.status}")
        loc = r.getheader("Location")
    finally:
        c.close()
    u = urllib.parse.urlsplit(loc)
    q = urllib.parse.parse_qs(u.query)
    exp = int(q.get("Expires", [now + 2700])[0])
    path = u.path + ("?" + u.query if u.query else "")
    ent = (u.netloc, path, exp)
    with _resolve_lock:
        _resolved[shard] = ent
    _bump(resolves=1, resolve_s=time.time() - t0)
    return ent


# ---------------------------------------------------------------------------
# persistent connection pool (http.client backend)
# ---------------------------------------------------------------------------
class _Pool:
    def __init__(self, max_conns=MAX_CONNS):
        self._sem = threading.BoundedSemaphore(max_conns)
        self._idle = []          # [(host, conn)]
        self._lock = threading.Lock()

    def _get(self, host):
        self._sem.acquire()
        with self._lock:
            for i, (h, c) in enumerate(self._idle):
                if h == host:
                    self._idle.pop(i)
                    return c
            # evict one idle conn to a stale host if pool is saturated with them
            if self._idle:
                _, c = self._idle.pop(0)
                c.close()
        t0 = time.time()
        c = http.client.HTTPSConnection(host, timeout=120, context=_ssl_ctx)
        c.connect()
        _bump(new_conns=1, conn_s=time.time() - t0)
        return c

    def _put(self, host, conn, reusable):
        with self._lock:
            if reusable:
                self._idle.append((host, conn))
        if not reusable:
            try:
                conn.close()
            except Exception:
                pass
        self._sem.release()

    def range_get(self, shard, start, size, retries=6):
        """Fetch [start, start+size) of shard via persistent conn; returns bytes."""
        last = None
        for attempt in range(retries):
            host, path, _ = _resolve(shard, force=attempt >= 2)
            conn = self._get(host)
            reusable = False
            try:
                t0 = time.time()
                conn.request("GET", path, headers={
                    "Range": f"bytes={start}-{start + size - 1}",
                    "User-Agent": USER_AGENT,
                })
                r = conn.getresponse()
                if r.status == 403:          # signed URL expired
                    r.read()
                    _resolve(shard, force=True)
                    raise IOError("403 signed-url expired")
                if r.status != 206:
                    r.read()
                    raise IOError(f"status {r.status}")
                buf = r.read(size)
                if len(buf) != size:
                    raise IOError(f"short read {len(buf)}/{size}")
                reusable = not r.will_close
                _bump(requests=1, http_bytes=size, http_s=time.time() - t0)
                return buf
            except Exception as e:
                last = e
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
                _bump(retries=1)
                if attempt == retries - 1:
                    raise
                time.sleep(min(1.5 * attempt, 6.0))
            finally:
                if conn is not None:
                    self._put(host, conn, reusable)
                else:
                    self._sem.release()
        raise last


_pool = _Pool()

# ---------------------------------------------------------------------------
# optional httpx HTTP/2 backend
# ---------------------------------------------------------------------------
_httpx_client = None
_httpx_lock = threading.Lock()


def _get_httpx():
    global _httpx_client
    if _httpx_client is None:
        with _httpx_lock:
            if _httpx_client is None:
                import httpx
                _httpx_client = httpx.Client(
                    http2=True, timeout=120.0,
                    limits=httpx.Limits(max_connections=MAX_CONNS,
                                        max_keepalive_connections=MAX_CONNS),
                    headers={"User-Agent": USER_AGENT})
    return _httpx_client


def _httpx_range_get(shard, start, size, retries=6):
    last = None
    for attempt in range(retries):
        host, path, _ = _resolve(shard, force=attempt >= 2)
        try:
            t0 = time.time()
            r = _get_httpx().get(
                f"https://{host}{path}",
                headers={"Range": f"bytes={start}-{start + size - 1}"})
            if r.status_code == 403:
                _resolve(shard, force=True)
                raise IOError("403 signed-url expired")
            if r.status_code != 206:
                raise IOError(f"status {r.status_code}")
            buf = r.content
            if len(buf) != size:
                raise IOError(f"short read {len(buf)}/{size}")
            _bump(requests=1, http_bytes=size, http_s=time.time() - t0)
            return buf
        except Exception as e:
            last = e
            _bump(retries=1)
            if attempt == retries - 1:
                raise
            time.sleep(min(1.5 * attempt, 6.0))
    raise last


def _range_get(shard, start, size):
    if BACKEND == "httpx":
        return _httpx_range_get(shard, start, size)
    return _pool.range_get(shard, start, size)


# ---------------------------------------------------------------------------
# threaded pread reader (K3_EXPERT_READ=pread)
# ---------------------------------------------------------------------------
# Why this exists: the mmap path hands the GEMV kernel views over file-backed
# pages that are still on disk, so the kernel demand-faults them while it
# computes — measured 0.87-0.93 GB/s against 7.0 GB/s for a threaded pread pool
# on the same files.  Here the whole layer's 16 experts (281 MB) are read in
# parallel before the kernel starts, into page-aligned buffers that are recycled
# across layers.  F_NOCACHE keeps 25.8 GB/token of expert traffic from evicting
# the page cache the resident spine relies on.
#
# EXPERT_SPAN and every intra-expert offset are exact multiples of 16 KB
# (17547264 = 1071*16K, _P = 336*16K, _S = 21*16K), so an anonymous-mmap slot is
# always correctly aligned for an unbuffered read and metal_moe's zero-copy
# contiguity test (base + off) still holds on these buffers.
#
# CAVEAT for tools/metal_moe.py: it caches MTLBuffer wraps keyed by base pointer
# and assumes one pointer == one expert forever. Slots here are recycled, so the
# same pointer carries a different expert a couple of layers later. The wrap
# aliases the same memory so the GPU does read the fresh bytes, but the pin LRU
# in metal_moe becomes meaningless — use metal_moe.raw_from_cache() (persistent
# per-expert mmaps) rather than these buffers if that path is ever wired up.


CUDA_SLOT_FREE_READY = "FREE_READY"
CUDA_SLOT_READING = "READING"
CUDA_SLOT_LEASED = "LEASED"
CUDA_SLOT_FREE_FENCED = "FREE_FENCED"
CUDA_SLOT_QUARANTINED = "QUARANTINED"
CUDA_SLOT_CLOSED = "CLOSED"


class CudaDirectPreadError(RuntimeError):
    """Base error for the explicit CUDA direct-pread handshake."""


class CudaDirectPreadUnavailable(CudaDirectPreadError):
    """Pinned storage, worker capacity, or another required facility failed."""


class CudaDirectPreadCapacityError(CudaDirectPreadUnavailable):
    """Every bounded slot is still owned by a read, lease, or quarantine."""


class CudaDirectPreadReadError(CudaDirectPreadError):
    """A validated all-local expert failed while being read into pinned RAM."""


class CudaDirectPreadFenceError(CudaDirectPreadError):
    """A consumer failed to attach a trustworthy CUDA completion fence."""


class CudaDirectPreadAttempt:
    """Result of :func:`begin_cuda_direct_pread`.

    ``available`` is true only when ``batch`` owns pinned slots for every
    requested expert.  Otherwise ``fallback_reason`` is stable, explicit, and
    the caller must use the unchanged ordinary fetch path.
    """

    __slots__ = ("batch", "fallback_reason")

    def __init__(self, batch=None, fallback_reason=None):
        self.batch = batch
        self.fallback_reason = fallback_reason

    @property
    def available(self):
        return self.batch is not None

    def __bool__(self):
        return self.available


def _cuda_pinned_backing(span):
    """Allocate one byte tensor lazily; importing fetch_v2 never imports torch."""
    import torch

    tensor = torch.empty(span, dtype=torch.uint8, pin_memory=True)
    return tensor, tensor.numpy()


def _cuda_direct_synchronize_all():
    """Last-resort safety barrier for a lease whose event attach failed."""
    import torch

    torch.cuda.synchronize()


class _CudaDirectSlot:
    """One pinned byte span and its explicit read/DMA ownership state."""

    __slots__ = (
        "tensor", "array", "mv", "span", "state", "generation", "events",
        "quarantine_reason", "draining", "path",
    )

    def __init__(self, span=EXPERT_SPAN, backing_factory=None):
        factory = backing_factory or _cuda_pinned_backing
        tensor, array = factory(span)
        view = memoryview(array)
        if not view.c_contiguous:
            view.release()
            raise CudaDirectPreadUnavailable(
                "pinned backing must expose contiguous writable bytes"
            )
        if view.format != "B" or view.ndim != 1:
            view = view.cast("B")
        nbytes = view.nbytes
        if view.readonly or nbytes != span:
            view.release()
            raise CudaDirectPreadUnavailable(
                f"pinned backing has {nbytes} bytes; expected {span}"
            )
        self.tensor = tensor
        self.array = array
        self.mv = view
        self.span = span
        self.state = CUDA_SLOT_FREE_READY
        self.generation = 0
        self.events = ()
        self.quarantine_reason = None
        self.draining = False
        self.path = None

    def read(self, path):
        flags = os.O_RDONLY
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode)
                    or info.st_size != self.span):
                raise IOError(
                    "direct pread requires one complete regular file: "
                    f"{path} is {info.st_size} bytes; expected {self.span}"
                )
            _apply_pread_nocache(fd)
            offset = 0
            while offset < self.span:
                count = os.preadv(fd, [self.mv[offset:]], offset)
                if count <= 0:
                    raise IOError(
                        f"short direct pread {offset}/{self.span} from {path}"
                    )
                offset += count
            _drop_linux_pread_cache(fd)
        finally:
            os.close(fd)

    def close(self):
        if self.state == CUDA_SLOT_CLOSED:
            return
        self.events = ()
        self.path = None
        try:
            self.mv.release()
        except (AttributeError, ValueError):
            pass
        self.mv = None
        self.array = None
        self.tensor = None
        self.state = CUDA_SLOT_CLOSED


class _CudaDirectJob:
    __slots__ = ("eid", "path", "slot", "generation", "future", "status")

    def __init__(self, eid, path, slot, generation, future):
        self.eid = eid
        self.path = path
        self.slot = slot
        self.generation = generation
        self.future = future
        self.status = "pending"


class _CudaDirectPool:
    """Bounded pinned-slot pool with event-proven reuse.

    No polling thread exists.  Completed fences are queried only while a caller
    takes another slot.  At the bounded-capacity edge, the caller synchronizes
    one fenced slot before reuse; an unfinished DMA is never evicted.
    """

    def __init__(
        self,
        max_slots=CUDA_DIRECT_MAX_SLOTS,
        workers=CUDA_DIRECT_WORKERS,
        span=EXPERT_SPAN,
        backing_factory=None,
        synchronize_all=None,
    ):
        if max_slots <= 0 or workers <= 0 or span <= 0:
            raise ValueError("CUDA direct pool sizes must be positive")
        self.max_slots = int(max_slots)
        self.workers = int(workers)
        self.span = int(span)
        self._backing_factory = backing_factory or _cuda_pinned_backing
        self._synchronize_all = synchronize_all or _cuda_direct_synchronize_all
        self._executor = concurrent.futures.ThreadPoolExecutor(
            self.workers, thread_name_prefix="k3cuda-pread"
        )
        self._slots = []
        self._lock = threading.Lock()
        self._closed = False
        self._shutdown_done = False
        self._shutdown_result = None

    def snapshot(self):
        with self._lock:
            states = collections.Counter(slot.state for slot in self._slots)
            return {
                "closed": self._closed,
                "shutdown_done": self._shutdown_done,
                "slots": len(self._slots),
                "states": dict(states),
                "max_slots": self.max_slots,
                "span": self.span,
            }

    def _quarantine_locked(self, slot, generation, reason, events=()):
        if slot.generation != generation or slot.state == CUDA_SLOT_CLOSED:
            return False
        slot.state = CUDA_SLOT_QUARANTINED
        slot.events = tuple(events)
        slot.quarantine_reason = str(reason)
        slot.draining = False
        _bump(cuda_direct_quarantines=1)
        return True

    def _ready_locked(self, slot):
        slot.state = CUDA_SLOT_FREE_READY
        slot.events = ()
        slot.quarantine_reason = None
        slot.draining = False
        slot.path = None

    def _reap_fenced_locked(self):
        """Nonblocking event query, called only by a foreground slot take."""
        for slot in self._slots:
            if slot.state != CUDA_SLOT_FREE_FENCED or slot.draining:
                continue
            try:
                complete = all(bool(event.query()) for event in slot.events)
            except BaseException as exc:
                self._quarantine_locked(
                    slot, slot.generation,
                    f"event query failed: {type(exc).__name__}: {exc}",
                    slot.events,
                )
                continue
            if complete:
                self._ready_locked(slot)

    def _new_slot_locked(self):
        try:
            slot = _CudaDirectSlot(
                span=self.span, backing_factory=self._backing_factory
            )
        except CudaDirectPreadError:
            raise
        except BaseException as exc:
            raise CudaDirectPreadUnavailable(
                f"pinned slot allocation failed: {type(exc).__name__}: {exc}"
            ) from exc
        self._slots.append(slot)
        _bump(cuda_direct_slots=1)
        return slot

    def _acquire_one(self):
        while True:
            candidate = None
            candidate_generation = None
            events = ()
            with self._lock:
                if self._closed:
                    raise CudaDirectPreadUnavailable(
                        "CUDA direct-pread pool is closed"
                    )
                self._reap_fenced_locked()
                slot = next(
                    (item for item in self._slots
                     if item.state == CUDA_SLOT_FREE_READY),
                    None,
                )
                if slot is None and len(self._slots) < self.max_slots:
                    slot = self._new_slot_locked()
                if slot is not None:
                    slot.generation += 1
                    slot.state = CUDA_SLOT_READING
                    slot.path = None
                    return slot, slot.generation
                candidate = next(
                    (item for item in self._slots
                     if item.state == CUDA_SLOT_FREE_FENCED
                     and not item.draining),
                    None,
                )
                if candidate is None:
                    counts = collections.Counter(
                        item.state for item in self._slots
                    )
                    raise CudaDirectPreadCapacityError(
                        "CUDA direct-pread slot capacity exhausted: "
                        f"{dict(counts)}"
                    )
                candidate.draining = True
                candidate_generation = candidate.generation
                events = candidate.events

            # Capacity pressure may block, but never polls and never releases
            # the backing until every attached DMA event has synchronized.
            try:
                for event in events:
                    event.synchronize()
            except BaseException as exc:
                with self._lock:
                    self._quarantine_locked(
                        candidate,
                        candidate_generation,
                        f"event synchronize failed: {type(exc).__name__}: {exc}",
                        events,
                    )
                continue
            _bump(cuda_direct_fence_waits=1)
            with self._lock:
                if (candidate.generation == candidate_generation
                        and candidate.state == CUDA_SLOT_FREE_FENCED):
                    self._ready_locked(candidate)
                else:
                    candidate.draining = False

    def _reserve(self, count):
        if count > self.max_slots:
            raise CudaDirectPreadCapacityError(
                f"batch needs {count} slots; configured maximum is "
                f"{self.max_slots}"
            )
        acquired = []
        try:
            for _ in range(count):
                acquired.append(self._acquire_one())
        except BaseException:
            with self._lock:
                for slot, generation in acquired:
                    if (slot.generation == generation
                            and slot.state == CUDA_SLOT_READING):
                        self._ready_locked(slot)
            raise
        return acquired

    def _read_job(self, slot, path):
        started = time.perf_counter()
        slot.read(path)
        _bump(
            cuda_direct_reads=1,
            cuda_direct_bytes=self.span,
            cuda_direct_s=time.perf_counter() - started,
        )
        return slot

    def start(self, items):
        """Start ``[(eid, complete_local_path), ...]`` as one owned batch."""
        items = list(items)
        if not items:
            raise ValueError("CUDA direct-pread batch must not be empty")
        if len({eid for eid, _path in items}) != len(items):
            raise ValueError("CUDA direct-pread eids must be unique")
        reserved = self._reserve(len(items))
        jobs = []
        submitted = []
        try:
            for (eid, path), (slot, generation) in zip(items, reserved):
                slot.path = path
                future = self._executor.submit(self._read_job, slot, path)
                submitted.append(future)
                jobs.append(
                    _CudaDirectJob(
                        eid, path, slot, generation, future
                    )
                )
        except BaseException as exc:
            running = []
            for future in submitted:
                if not future.cancel():
                    running.append(future)
            for future in running:
                try:
                    future.result()
                except BaseException:
                    pass
            with self._lock:
                for slot, generation in reserved:
                    if (slot.generation == generation
                            and slot.state == CUDA_SLOT_READING):
                        self._ready_locked(slot)
            raise CudaDirectPreadUnavailable(
                f"direct pread submission failed: {type(exc).__name__}: {exc}"
            ) from exc
        _bump(cuda_direct_batches=1)
        return CudaDirectPreadBatch(self, jobs)

    def _mark_leased(self, slot, generation):
        with self._lock:
            if (slot.generation != generation
                    or slot.state != CUDA_SLOT_READING):
                raise CudaDirectPreadError(
                    "read completion no longer owns its pinned slot"
                )
            slot.state = CUDA_SLOT_LEASED

    def _read_failed(self, slot, generation):
        with self._lock:
            if (slot.generation == generation
                    and slot.state == CUDA_SLOT_READING):
                self._ready_locked(slot)
                _bump(cuda_direct_read_failures=1)

    def _abandon_read(self, slot, generation):
        """Return an unconsumed slot after its write was canceled or settled."""
        with self._lock:
            if (slot.generation == generation
                    and slot.state == CUDA_SLOT_READING):
                self._ready_locked(slot)
                return True
            return False

    def attach_fences(self, slot, generation, events):
        """LEASED -> FREE_FENCED, or quarantine on an invalid attachment."""
        with self._lock:
            if (slot.generation != generation
                    or slot.state != CUDA_SLOT_LEASED):
                return False

        collected = []
        try:
            for event in events:
                if (not callable(getattr(event, "query", None))
                        or not callable(getattr(event, "synchronize", None))):
                    raise TypeError(
                        "each fence must provide query() and synchronize()"
                    )
                collected.append(event)
            if not collected:
                raise ValueError("at least one CUDA completion event is required")
        except BaseException as exc:
            with self._lock:
                self._quarantine_locked(
                    slot,
                    generation,
                    f"fence attach failed: {type(exc).__name__}: {exc}",
                    collected,
                )
            raise CudaDirectPreadFenceError(
                f"fence attach failed; slot quarantined: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        with self._lock:
            if (slot.generation != generation
                    or slot.state != CUDA_SLOT_LEASED):
                return False
            slot.events = tuple(collected)
            slot.state = CUDA_SLOT_FREE_FENCED
            slot.quarantine_reason = None
            return True

    def _cleanup_lease(self, slot, generation):
        """A consumed lease without fences is unsafe until global shutdown."""
        with self._lock:
            if (slot.generation == generation
                    and slot.state == CUDA_SLOT_LEASED):
                return self._quarantine_locked(
                    slot, generation,
                    "batch cleaned up before consumer attached DMA fences",
                )
            return False

    def shutdown(self):
        """Drain reads and DMA fences before dropping any pinned allocation."""
        with self._lock:
            if self._shutdown_done:
                return dict(self._shutdown_result)
            self._closed = True

        # No pinned buffer is released until every writer thread has stopped.
        self._executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            slots = list(self._slots)
            fenced_events = []
            unsafe = False
            seen = set()
            for slot in slots:
                if slot.state in (
                    CUDA_SLOT_FREE_FENCED, CUDA_SLOT_QUARANTINED
                ):
                    for event in slot.events:
                        marker = id(event)
                        if marker not in seen:
                            seen.add(marker)
                            fenced_events.append(event)
                if slot.state in (
                    CUDA_SLOT_LEASED, CUDA_SLOT_QUARANTINED
                ):
                    unsafe = True

        event_syncs = 0
        event_failure = None
        for event in fenced_events:
            try:
                event.synchronize()
                event_syncs += 1
            except BaseException as exc:
                event_failure = exc
                unsafe = True

        used_global_sync = False
        if unsafe:
            try:
                self._synchronize_all()
                used_global_sync = True
            except BaseException as exc:
                # Keep every backing alive after a failed safety barrier.
                raise CudaDirectPreadError(
                    "CUDA direct-pread shutdown could not prove DMA complete: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

        with self._lock:
            for slot in self._slots:
                slot.close()
            released = len(self._slots)
            self._slots.clear()
            self._shutdown_done = True
            self._shutdown_result = {
                "released_slots": released,
                "event_syncs": event_syncs,
                "used_global_sync": used_global_sync,
                "event_sync_failure": (
                    None if event_failure is None
                    else f"{type(event_failure).__name__}: {event_failure}"
                ),
            }
            return dict(self._shutdown_result)


class CudaDirectPreadLease:
    """Generation-scoped ownership of one pinned expert span."""

    __slots__ = ("_pool", "_slot", "generation", "eid", "path", "_done")

    def __init__(self, pool, job):
        self._pool = pool
        self._slot = job.slot
        self.generation = job.generation
        self.eid = job.eid
        self.path = job.path
        self._done = False

    @property
    def tensor(self):
        return self._slot.tensor

    @property
    def nbytes(self):
        return self._slot.span

    def attach_fences(self, events):
        """Attach every H2D completion event; returns false for stale release."""
        if self._done:
            return False
        try:
            attached = self._pool.attach_fences(
                self._slot, self.generation, events
            )
        except CudaDirectPreadFenceError:
            self._done = True
            raise
        if attached:
            self._done = True
        return attached

    def release_after(self, *events):
        """Convenience form for one or more CUDA events."""
        return self.attach_fences(events)


class CudaDirectPreadBatch:
    """One all-local read batch; cleanup is blocking, safe, and idempotent."""

    __slots__ = ("_pool", "_jobs", "_lock", "_cleanup_started")

    def __init__(self, pool, jobs):
        self._pool = pool
        self._jobs = {job.eid: job for job in jobs}
        self._lock = threading.Lock()
        self._cleanup_started = False

    @property
    def eids(self):
        return tuple(self._jobs)

    def take(self, eid):
        """Wait for one read, then return its generation-scoped pinned lease."""
        read_error = None
        with self._lock:
            if self._cleanup_started:
                raise CudaDirectPreadError("CUDA direct-pread batch is closed")
            try:
                job = self._jobs[eid]
            except KeyError as exc:
                raise KeyError(f"expert {eid} is not in this batch") from exc
            if job.status != "pending":
                raise CudaDirectPreadError(
                    f"expert {eid} was already taken or failed"
                )
            try:
                job.future.result()
            except BaseException as exc:
                job.status = "read_failed"
                self._pool._read_failed(job.slot, job.generation)
                read_error = exc
            else:
                self._pool._mark_leased(job.slot, job.generation)
                job.status = "taken"
                lease = CudaDirectPreadLease(self._pool, job)
        if read_error is not None:
            # Fail closed and settle every sibling even when the caller forgot
            # to use a context manager around the batch.
            self.cleanup()
            raise CudaDirectPreadReadError(
                f"direct pinned pread failed for E{eid} at {job.path}: "
                f"{type(read_error).__name__}: {read_error}"
            ) from read_error
        return lease

    def cleanup(self):
        """Cancel/drain unconsumed reads; quarantine consumed unfenced leases."""
        with self._lock:
            if self._cleanup_started:
                return False
            self._cleanup_started = True
            jobs = list(self._jobs.values())

        pending = [job for job in jobs if job.status == "pending"]
        running = []
        for job in pending:
            if not job.future.cancel():
                running.append(job)
        for job in running:
            try:
                job.future.result()
            except BaseException:
                pass
        for job in pending:
            self._pool._abandon_read(job.slot, job.generation)
            job.status = "abandoned"
        for job in jobs:
            if job.status == "taken":
                self._pool._cleanup_lease(job.slot, job.generation)
        return True

    close = cleanup

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.cleanup()
        return False


_cuda_direct_pool = None
_cuda_direct_pool_lock = threading.Lock()
_cuda_direct_atexit_registered = False


def _shutdown_cuda_direct_at_exit():
    try:
        shutdown_cuda_direct_pread()
    except BaseException as exc:
        print(
            "[fetch_v2] CUDA direct-pread shutdown failed: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )


def _get_cuda_direct_pool():
    global _cuda_direct_pool, _cuda_direct_atexit_registered
    if _cuda_direct_pool is None:
        with _cuda_direct_pool_lock:
            if _cuda_direct_pool is None:
                _cuda_direct_pool = _CudaDirectPool()
            if not _cuda_direct_atexit_registered:
                atexit.register(_shutdown_cuda_direct_at_exit)
                _cuda_direct_atexit_registered = True
    return _cuda_direct_pool


def _cuda_direct_fallback(reason):
    _bump(cuda_direct_fallbacks=1)
    return CudaDirectPreadAttempt(fallback_reason=reason)


def begin_cuda_direct_pread(layer, eids, *, dequant=False):
    """Try the opt-in all-local CUDA pinned-pread path.

    Contract for a future CUDA consumer::

        attempt = begin_cuda_direct_pread(layer, eids, dequant=False)
        if not attempt.available:
            # unchanged fetch_experts(...) fallback; inspect fallback_reason
            ...
        with attempt.batch as batch:
            lease = batch.take(eid)
            # enqueue one or more H2D copies from lease.tensor
            lease.release_after(copy_done_event, optional_second_event)

    No partial direct batch is returned.  Disabled mode, dequantization,
    duplicate/empty input, unavailable preadv, or any absent/non-regular/wrong
    sized .bin returns an explicit fallback without importing torch.
    """
    eids = list(eids)
    if not CUDA_DIRECT_PREAD:
        return _cuda_direct_fallback("disabled:K3_CUDA_DIRECT_PREAD!=1")
    if dequant is not False:
        return _cuda_direct_fallback("dequant_must_be_false")
    if not eids:
        return _cuda_direct_fallback("empty_eids")
    if len(set(eids)) != len(eids):
        return _cuda_direct_fallback("duplicate_eids")
    if not callable(getattr(os, "preadv", None)):
        return _cuda_direct_fallback("os_preadv_unavailable")
    items = []
    invalid = []
    for eid in eids:
        if not _raw_file_valid(layer, eid):
            invalid.append(eid)
        else:
            items.append((eid, _cache_path_bin(layer, eid)))
    if invalid:
        joined = ",".join(str(eid) for eid in invalid)
        return _cuda_direct_fallback(f"missing_or_invalid_bin:{joined}")
    try:
        batch = _get_cuda_direct_pool().start(items)
    except CudaDirectPreadUnavailable as exc:
        return _cuda_direct_fallback(
            f"pool_unavailable:{type(exc).__name__}:{exc}"
        )
    return CudaDirectPreadAttempt(batch=batch)


def cuda_direct_pread_status():
    """Read-only opt-in/pool state; does not import torch or create a pool."""
    pool = _cuda_direct_pool
    return {
        "enabled": CUDA_DIRECT_PREAD,
        "workers": CUDA_DIRECT_WORKERS,
        "max_slots": CUDA_DIRECT_MAX_SLOTS,
        "pool": None if pool is None else pool.snapshot(),
    }


def shutdown_cuda_direct_pread():
    """Synchronize all owned DMA/read work, then release pinned slots."""
    global _cuda_direct_pool
    with _cuda_direct_pool_lock:
        pool = _cuda_direct_pool
    if pool is None:
        return {
            "released_slots": 0,
            "event_syncs": 0,
            "used_global_sync": False,
            "event_sync_failure": None,
        }
    result = pool.shutdown()
    with _cuda_direct_pool_lock:
        if _cuda_direct_pool is pool:
            _cuda_direct_pool = None
    return result


class _Slot:
    """One recyclable page-aligned EXPERT_SPAN buffer + its numpy views."""
    __slots__ = ("mm", "mv", "arr", "raw")

    def __init__(self):
        self.mm = mmap.mmap(-1, EXPERT_SPAN)
        self.mv = memoryview(self.mm)
        self.arr = np.ndarray((EXPERT_SPAN,), dtype=np.uint8, buffer=self.mm)
        d = {}
        for name, off, nb, shape in LAYOUT:
            w, kind = name.split("_")
            d.setdefault(w, {})[kind] = self.arr[off:off + nb].reshape(shape)
        # stable dict: the views never move, so this is built once per slot
        self.raw = {w: (v["p"], v["s"]) for w, v in d.items()}
        _bump(pread_slots=1)

    def read(self, path):
        flags = os.O_RDONLY | (os.O_DIRECT if PREAD_DIRECT else 0)
        fd = os.open(path, flags)
        try:
            if not PREAD_DIRECT:
                _apply_pread_nocache(fd)
            off = 0
            while off < EXPERT_SPAN:
                n = os.preadv(fd, [self.mv[off:]], off)
                if n <= 0:
                    raise IOError(f"short read {off}/{EXPERT_SPAN} from {path}")
                off += n
            if PREAD_DIRECT:
                _bump(pread_direct_reads=1)
            else:
                _drop_linux_pread_cache(fd)
        finally:
            os.close(fd)


class GroupReadError(IOError):
    """A grouped local read failed after the pipeline had already started.

    Callers must discard partial output and take the ordinary fetch path.  The
    generator settles every outstanding future and retires its slots before
    propagating this exception.
    """


class LocalExpertReadError(IOError):
    """A known-valid local expert failed both its pooled read and retry."""


class _EagerLayerGroupBatch:
    """One immediately submitted, explicitly owned grouped-read batch."""

    def __init__(
        self,
        owner,
        layer,
        eids,
        group_size,
        jobs,
        *,
        submitted,
        started_ns,
        eager_telemetry,
    ):
        self._owner = owner
        self._layer = layer
        self.eids = tuple(eids)
        self.group_size = int(group_size)
        self._jobs = jobs
        self._slots = [jobs[eid][0] for eid in self.eids]
        self._cursor = 0
        self._settled = set()
        self._successful = set()
        self._close_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._closed = False
        self._telemetry = bool(eager_telemetry)
        self._started_ns = int(started_ns)
        self._submitted = int(submitted)
        self._wait_ns = 0
        self._first_ready_ns = 0
        self._first_ready_recorded = False
        self._canceled = 0
        self._drained = 0
        self._retired = 0
        self._failures = 0
        self._failure_recorded = False
        self._max_inflight = len(jobs)
        if self._telemetry:
            _bump(
                grouped_eager_batches=1,
                grouped_eager_submitted=self._submitted,
            )
            _stat_max("grouped_eager_max_inflight", self._max_inflight)

    def __iter__(self):
        return self

    def iter(self):
        """Runtime-facing iterator accessor used by grouped CUDA MoE."""
        return self

    def _record_wait(self, elapsed_ns):
        elapsed_ns = max(0, int(elapsed_ns))
        with self._metrics_lock:
            self._wait_ns += elapsed_ns
        if self._telemetry:
            _bump(grouped_eager_wait_ns=elapsed_ns)

    def _record_first_ready(self):
        elapsed_ns = max(0, time.perf_counter_ns() - self._started_ns)
        with self._metrics_lock:
            if self._first_ready_recorded:
                return
            self._first_ready_recorded = True
            self._first_ready_ns = elapsed_ns
        if self._telemetry:
            _bump(grouped_eager_first_ready_ns=elapsed_ns)

    def _record_failure(self):
        with self._metrics_lock:
            if self._failure_recorded:
                return
            self._failure_recorded = True
            self._failures = 1
        if self._telemetry:
            _bump(grouped_eager_failures=1)

    def _read_one(self, eid):
        slot, future = self._jobs[eid]
        wait_started_ns = time.perf_counter_ns()
        try:
            try:
                future.result()
            except NativeIoUringReadError:
                self._settled.add(eid)
                _bump(pread_local_failures=1)
                raise
            except Exception as first_error:
                path = _cache_path_bin(self._layer, eid)
                if _raw_file_valid(self._layer, eid):
                    started = time.time()
                    try:
                        slot.read(path)
                    except Exception as retry_error:
                        self._settled.add(eid)
                        _bump(pread_local_failures=1)
                        raise LocalExpertReadError(
                            f"local expert L{self._layer}-E{eid} failed two "
                            f"grouped reads even though {path} remains a "
                            f"regular {EXPERT_SPAN}-byte file; refusing HTTP "
                            f"fallback (first: {type(first_error).__name__}: "
                            f"{first_error}; retry: "
                            f"{type(retry_error).__name__}: {retry_error})"
                        ) from retry_error
                    _bump(
                        pread_experts=1,
                        pread_bytes=EXPERT_SPAN,
                        pread_s=time.time() - started,
                        pread_retries=1,
                    )
                else:
                    _drop_bin(self._layer, eid)
                    self._settled.add(eid)
                    _bump(grouped_fallbacks=1)
                    raise GroupReadError(
                        f"grouped read failed for L{self._layer}-E{eid}"
                    ) from first_error
            self._settled.add(eid)
            self._successful.add(eid)
            return slot.raw
        finally:
            self._record_wait(time.perf_counter_ns() - wait_started_ns)

    def __next__(self):
        if self._closed or self._cursor >= len(self.eids):
            self.close()
            raise StopIteration
        group_ids = list(
            self.eids[self._cursor:self._cursor + self.group_size]
        )
        raw = {}
        try:
            for eid in group_ids:
                raw[eid] = self._read_one(eid)
        except Exception:
            self._record_failure()
            self.close()
            raise
        self._cursor += len(group_ids)
        if self._cursor == len(group_ids):
            self._record_first_ready()
        _bump(grouped_yields=1)
        return group_ids, raw

    def snapshot(self):
        """Return detached per-batch lifecycle and wait telemetry."""
        with self._metrics_lock:
            return {
                "submitted": self._submitted,
                "wait_ns": self._wait_ns,
                "first_ready_ns": self._first_ready_ns,
                "canceled": self._canceled,
                "drained": self._drained,
                "retired": self._retired,
                "failures": self._failures,
                "max_inflight": self._max_inflight,
                "closed": self._closed,
            }

    def close(self):
        """Cancel every queued job, then drain running jobs; retire once."""
        with self._close_lock:
            if self._closed:
                return False
            self._closed = True
            pending = [
                (eid, slot, future)
                for eid, (slot, future) in self._jobs.items()
                if eid not in self._settled
            ]
            running = []
            canceled = 0
            for eid, _slot, future in pending:
                if not future.cancel():
                    running.append((eid, future))
                else:
                    canceled += 1
                    self._settled.add(eid)
            drained = 0
            for eid, future in running:
                drained += 1
                try:
                    future.result()
                except Exception:
                    self._record_failure()
                    if not _raw_file_valid(self._layer, eid):
                        _drop_bin(self._layer, eid)
                else:
                    self._successful.add(eid)
                self._settled.add(eid)
            self._owner._retire(self._slots)
            retired = len(self._slots)
            with self._metrics_lock:
                self._canceled += canceled
                self._drained += drained
                self._retired += retired
            if self._telemetry:
                _bump(
                    grouped_eager_canceled=canceled,
                    grouped_eager_drained=drained,
                    grouped_eager_retired=retired,
                )
            _bump(expert_disk=len(self._successful))
            _record_layer_expert_io(
                self._layer,
                len(self.eids),
                len(self._successful),
                self._wait_ns,
                time.perf_counter_ns() - self._started_ns,
                "grouped_eager",
            )
            return True

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()
        return False


class _WindowedLayerGroupBatch:
    """Bounded raw-expert read window for exact multi-token prefill.

    A yielded group's raw views remain valid until iterator advances. CUDA
    consumer copies them into event-fenced pinned stages before asking for next
    group. At most ``group_size * window_groups`` raw slots exist.
    """

    def __init__(
        self, owner, layer, eids, group_size, window_groups,
        completion_order=False,
    ):
        self._owner = owner
        self._layer = int(layer)
        self.eids = tuple(eids)
        self.group_size = int(group_size)
        self.window_groups = int(window_groups)
        self.completion_order = bool(completion_order)
        self._groups = [
            self.eids[start:start + self.group_size]
            for start in range(0, len(self.eids), self.group_size)
        ]
        self._jobs = {}
        self._group_jobs = {}
        self._next_submit = 0
        self._cursor = 0
        self._next_ordered_group = 0
        self._previous = None
        self._closed = False
        self._close_lock = threading.Lock()
        self._started_ns = time.perf_counter_ns()
        self._wait_ns = 0
        self._first_ready_ns = 0
        self._all_ready_ns = 0
        self._submitted = 0
        self._released = 0
        self._canceled = 0
        self._drained = 0
        self._failures = 0
        self._slot_high_water = 0
        with owner._lock:
            pending = owner._pending.pop(self._layer, None)
        if pending:
            owner._drain(pending)
        self._fill_window()
        _bump(grouped_calls=1, grouped_window_batches=1)
        if self.completion_order:
            _bump(grouped_window_completion_batches=1)

    def __iter__(self):
        return self

    def iter(self):
        return self

    def _fill_window(self):
        while (
            self._next_submit < len(self._groups)
            and len(self._group_jobs) < self.window_groups
        ):
            group_index = self._next_submit
            group = list(self._groups[group_index])
            jobs = self._owner._submit(self._layer, group)
            self._group_jobs[group_index] = jobs
            self._jobs.update(jobs)
            self._next_submit += 1
            self._submitted += len(group)
            self._slot_high_water = max(
                self._slot_high_water, len(self._jobs)
            )
            _bump(grouped_window_submitted=len(group))
            _stat_max(
                "grouped_window_slot_high_water", self._slot_high_water
            )

    def _release_group(self, group_index):
        jobs = self._group_jobs.pop(group_index, {})
        slots = []
        for eid, (slot, _future) in jobs.items():
            self._jobs.pop(eid, None)
            slots.append(slot)
        if slots:
            self._owner._give(slots)
            self._released += len(slots)
            _bump(grouped_window_released=len(slots))

    def _read_one(self, eid):
        slot, future = self._jobs[eid]
        started_ns = time.perf_counter_ns()
        try:
            try:
                future.result()
            except NativeIoUringReadError:
                _bump(pread_local_failures=1)
                raise
            except Exception as first_error:
                path = _cache_path_bin(self._layer, eid)
                if _raw_file_valid(self._layer, eid):
                    started = time.time()
                    try:
                        slot.read(path)
                    except Exception as retry_error:
                        _bump(pread_local_failures=1)
                        raise LocalExpertReadError(
                            f"local expert L{self._layer}-E{eid} failed two "
                            "windowed reads despite a valid raw file "
                            f"(first: {type(first_error).__name__}: "
                            f"{first_error}; retry: "
                            f"{type(retry_error).__name__}: {retry_error})"
                        ) from retry_error
                    _bump(
                        pread_experts=1,
                        pread_bytes=EXPERT_SPAN,
                        pread_s=time.time() - started,
                        pread_retries=1,
                    )
                else:
                    _drop_bin(self._layer, eid)
                    _bump(grouped_fallbacks=1)
                    raise GroupReadError(
                        f"windowed grouped read failed for "
                        f"L{self._layer}-E{eid}"
                    ) from first_error
            return slot.raw
        finally:
            elapsed = time.perf_counter_ns() - started_ns
            self._wait_ns += elapsed
            _bump(grouped_window_wait_ns=elapsed)

    def _select_group(self):
        if not self.completion_order:
            group_index = self._next_ordered_group
            self._next_ordered_group += 1
            return group_index
        started_ns = time.perf_counter_ns()
        while True:
            for group_index in sorted(self._group_jobs):
                jobs = self._group_jobs[group_index]
                if all(future.done() for _slot, future in jobs.values()):
                    elapsed = time.perf_counter_ns() - started_ns
                    self._wait_ns += elapsed
                    _bump(grouped_window_wait_ns=elapsed)
                    return group_index
            futures = [
                future
                for jobs in self._group_jobs.values()
                for _slot, future in jobs.values()
            ]
            if not futures:
                raise RuntimeError("completion-ordered window has no jobs")
            # The low-overhead pread ring exposes Future-compatible handles,
            # not CPython Future internals. A short condition-friendly sleep
            # avoids depending on private ``_waiters`` while still removing
            # ordered head-of-line blocking.
            time.sleep(0.0002)

    def __next__(self):
        if self._closed:
            raise StopIteration
        if self._previous is not None:
            self._release_group(self._previous)
            self._previous = None
            self._fill_window()
        if self._cursor >= len(self._groups):
            self._all_ready_ns = time.perf_counter_ns() - self._started_ns
            _bump(grouped_window_all_ready_ns=self._all_ready_ns)
            self.close()
            raise StopIteration
        group_index = self._select_group()
        group = list(self._groups[group_index])
        raw = {}
        try:
            for eid in group:
                raw[eid] = self._read_one(eid)
        except Exception:
            self._failures += 1
            _bump(grouped_window_failures=1)
            self.close()
            raise
        self._cursor += 1
        self._previous = group_index
        if self.completion_order:
            _bump(grouped_window_completion_yields=1)
            if group_index != self._cursor - 1:
                _bump(grouped_window_reordered_yields=1)
        _bump(expert_disk=len(group))
        if self._first_ready_ns == 0:
            self._first_ready_ns = time.perf_counter_ns() - self._started_ns
            _bump(grouped_window_first_ready_ns=self._first_ready_ns)
        _bump(grouped_yields=1)
        return group, raw

    def snapshot(self):
        return {
            "submitted": self._submitted,
            "wait_ns": self._wait_ns,
            "first_ready_ns": self._first_ready_ns,
            "all_ready_ns": self._all_ready_ns,
            "slot_high_water": self._slot_high_water,
            "window_groups": self.window_groups,
            "completion_order": self.completion_order,
            "released": self._released,
            "canceled": self._canceled,
            "drained": self._drained,
            "failures": self._failures,
            "closed": self._closed,
        }

    def close(self):
        with self._close_lock:
            if self._closed:
                return False
            self._closed = True
            if self._previous is not None:
                self._release_group(self._previous)
                self._previous = None
            pending = list(self._jobs.items())
            running = []
            canceled = 0
            for eid, (_slot, future) in pending:
                if future.cancel():
                    canceled += 1
                else:
                    running.append((eid, future))
            drained = 0
            for _eid, future in running:
                drained += 1
                try:
                    future.result()
                except Exception:
                    self._failures += 1
            slots = [slot for _eid, (slot, _future) in pending]
            if slots:
                self._owner._give(slots)
                self._released += len(slots)
            self._jobs.clear()
            self._group_jobs.clear()
            self._canceled += canceled
            self._drained += drained
            _bump(
                grouped_window_canceled=canceled,
                grouped_window_drained=drained,
                grouped_window_released=len(slots),
            )
            return True

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()
        return False


def _start_eager_layer_groups(
    owner, layer, eids, group_size, *, eager_telemetry=True
):
    """Submit every group job now; iteration and cleanup remain batch-owned."""
    started_ns = time.perf_counter_ns()
    with owner._lock:
        pending = owner._pending.pop(layer, None)
    jobs = {}
    if pending:
        hits = [eid for eid in eids if eid in pending]
        _bump(prefetch_hits=len(hits))
        for eid in hits:
            jobs[eid] = pending.pop(eid)
        if pending:
            owner._drain(pending)
    wanted = [eid for eid in eids if eid not in jobs]
    if wanted:
        jobs.update(owner._submit(layer, wanted, use_io_uring=True))
    _bump(grouped_calls=1)
    return _EagerLayerGroupBatch(
        owner,
        layer,
        eids,
        group_size,
        jobs,
        submitted=len(wanted),
        started_ns=started_ns,
        eager_telemetry=eager_telemetry,
    )


_RING_QUEUED = 0
_RING_RUNNING = 1
_RING_DONE = 2
_RING_CANCELED = 3
_RING_FAILED = 4


class _RingBatch:
    """One shared completion record for a submitted expert set.

    A ThreadPoolExecutor allocates one full ``Future`` per expert.  The ring
    instead allocates one condition and compact parallel state arrays per
    layer/prefetch set.  Handles are intentionally tiny and implement only the
    ``cancel``/``result`` contract used by the reader.
    """

    __slots__ = (
        "slots", "paths", "states", "errors", "condition", "remaining",
        "successes", "canceled", "failures", "read_s", "stats_published",
        "next_index",
    )

    def __init__(self, slots, paths):
        self.slots = tuple(slots)
        self.paths = tuple(paths)
        self.states = [_RING_QUEUED] * len(self.slots)
        self.errors = [None] * len(self.slots)
        self.condition = threading.Condition()
        self.remaining = len(self.slots)
        self.successes = 0
        self.canceled = 0
        self.failures = 0
        self.read_s = 0.0
        self.stats_published = False
        self.next_index = 0

    def _publish_if_complete_locked(self):
        if self.remaining or self.stats_published:
            return None
        self.stats_published = True
        return {
            "pread_experts": self.successes,
            "pread_bytes": self.successes * EXPERT_SPAN,
            "pread_s": self.read_s,
            "pread_ring_canceled": self.canceled,
            "pread_ring_failures": self.failures,
        }

    @staticmethod
    def _publish(metrics):
        if metrics is not None:
            _bump(**metrics)

    def claim(self):
        """Claim the next uncancelled expert for one persistent worker-drain."""
        with self.condition:
            while (self.next_index < len(self.states)
                   and self.states[self.next_index] != _RING_QUEUED):
                self.next_index += 1
            if self.next_index == len(self.states):
                return None
            index = self.next_index
            self.next_index += 1
            self.states[index] = _RING_RUNNING
            return index

    def finish(self, index, error, elapsed):
        metrics = None
        with self.condition:
            if self.states[index] != _RING_RUNNING:
                raise AssertionError("ring worker finished a non-running job")
            self.read_s += elapsed
            if error is None:
                self.states[index] = _RING_DONE
                self.successes += 1
            else:
                self.states[index] = _RING_FAILED
                self.errors[index] = error
                self.failures += 1
            self.remaining -= 1
            metrics = self._publish_if_complete_locked()
            self.condition.notify_all()
        self._publish(metrics)

    def cancel(self, index):
        metrics = None
        with self.condition:
            if self.states[index] != _RING_QUEUED:
                return False
            self.states[index] = _RING_CANCELED
            self.canceled += 1
            self.remaining -= 1
            metrics = self._publish_if_complete_locked()
            self.condition.notify_all()
        self._publish(metrics)
        return True

    def cancel_all_queued(self):
        """Cancel every expert not yet claimed by a worker."""
        for index in range(len(self.states)):
            self.cancel(index)

    def result(self, index, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.condition:
            while self.states[index] in (_RING_QUEUED, _RING_RUNNING):
                if deadline is None:
                    self.condition.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                self.condition.wait(remaining)
            state = self.states[index]
            if state == _RING_DONE:
                return self.slots[index]
            if state == _RING_CANCELED:
                raise concurrent.futures.CancelledError()
            if state == _RING_FAILED:
                raise self.errors[index]
            raise AssertionError(f"unexpected ring state {state}")


class _RingHandle:
    """Future-compatible view of one index in a shared ``_RingBatch``."""

    __slots__ = ("_batch", "_index")

    def __init__(self, batch, index):
        self._batch = batch
        self._index = index

    def cancel(self):
        return self._batch.cancel(self._index)

    def result(self, timeout=None):
        return self._batch.result(self._index, timeout=timeout)

    def cancelled(self):
        with self._batch.condition:
            return self._batch.states[self._index] == _RING_CANCELED

    def done(self):
        with self._batch.condition:
            return self._batch.states[self._index] not in (
                _RING_QUEUED, _RING_RUNNING
            )


class _PreadWorkerRing:
    """Persistent FIFO worker ring for complete-expert reads.

    Workers sleep on one condition and pull one drain ticket per participating
    worker, then claim experts from the batch's compact shared arrays.  Thus a
    16-expert layer queues at most ``workers`` records rather than 16 jobs or
    Futures. Cancellation marks unclaimed indices terminal; running reads remain
    non-cancelable, matching ``Future.cancel`` and the reader's two-phase drain.
    """

    def __init__(self, workers=PREAD_WORKERS, name="k3pread-ring"):
        if workers <= 0:
            raise ValueError("ring workers must be positive")
        self.workers = workers
        self._queue = collections.deque()
        self._condition = threading.Condition()
        self._closed = False
        self._threads = [
            threading.Thread(
                target=self._worker,
                name=f"{name}-{index}",
                daemon=True,
            )
            for index in range(workers)
        ]
        for thread in self._threads:
            thread.start()

    def submit(self, slots, paths):
        slots = list(slots)
        paths = list(paths)
        if len(slots) != len(paths):
            raise ValueError("slot/path count mismatch")
        if not slots:
            return []
        batch = _RingBatch(slots, paths)
        handles = [
            _RingHandle(batch, index) for index in range(len(slots))
        ]
        with self._condition:
            if self._closed:
                raise RuntimeError("expert worker ring is closed")
            self._queue.extend(
                batch for _ in range(min(self.workers, len(slots)))
            )
            self._condition.notify_all()
        # One scheduling-stat lock acquisition for the entire expert set.
        _bump(pread_ring_batches=1, pread_ring_jobs=len(slots))
        return handles

    def _worker(self):
        while True:
            with self._condition:
                while not self._queue and not self._closed:
                    self._condition.wait()
                if not self._queue:
                    return
                batch = self._queue.popleft()
            while True:
                index = batch.claim()
                if index is None:
                    break
                started = time.perf_counter()
                error = None
                try:
                    batch.slots[index].read(batch.paths[index])
                except BaseException as exc:
                    error = exc
                batch.finish(index, error, time.perf_counter() - started)

    def close(self, cancel_pending=True):
        queued = []
        with self._condition:
            if self._closed:
                threads = list(self._threads)
            else:
                self._closed = True
                queued = list(self._queue) if cancel_pending else []
                if cancel_pending:
                    self._queue.clear()
                threads = list(self._threads)
                self._condition.notify_all()
        for batch in queued:
            batch.cancel_all_queued()
        for thread in threads:
            thread.join()


class NativeIoUringReadError(IOError):
    """Explicit native io_uring failure; callers must not retry silently."""


_io_uring_lib = None
_io_uring_lib_lock = threading.Lock()


def _load_io_uring_lib():
    global _io_uring_lib
    if _io_uring_lib is not None:
        return _io_uring_lib
    with _io_uring_lib_lock:
        if _io_uring_lib is not None:
            return _io_uring_lib
        try:
            lib = ctypes.CDLL(PREAD_IO_URING_LIB)
        except OSError as exc:
            raise NativeIoUringReadError(
                f"cannot load native io_uring backend {PREAD_IO_URING_LIB}: "
                f"{exc}"
            ) from exc
        path_array = ctypes.POINTER(ctypes.c_char_p)
        pointer_array = ctypes.POINTER(ctypes.c_void_p)
        lib.k3_uring_submit.argtypes = [
            path_array, pointer_array, ctypes.c_int, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.k3_uring_submit.restype = ctypes.c_void_p
        lib.k3_uring_wait_index.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.k3_uring_wait_index.restype = ctypes.c_int
        lib.k3_uring_completed.argtypes = [ctypes.c_void_p]
        lib.k3_uring_completed.restype = ctypes.c_int
        lib.k3_uring_first_ready_ns.argtypes = [ctypes.c_void_p]
        lib.k3_uring_first_ready_ns.restype = ctypes.c_uint64
        lib.k3_uring_all_ready_ns.argtypes = [ctypes.c_void_p]
        lib.k3_uring_all_ready_ns.restype = ctypes.c_uint64
        lib.k3_uring_close.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.k3_uring_close.restype = ctypes.c_int
        lib.k3_uring_persistent_create.argtypes = [
            ctypes.c_int, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.k3_uring_persistent_create.restype = ctypes.c_void_p
        lib.k3_uring_persistent_buffer.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
        ]
        lib.k3_uring_persistent_buffer.restype = ctypes.c_void_p
        lib.k3_uring_persistent_submit.argtypes = [
            ctypes.c_void_p, path_array, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.k3_uring_persistent_submit.restype = ctypes.c_int
        lib.k3_uring_persistent_wait_index.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.k3_uring_persistent_wait_index.restype = ctypes.c_int
        lib.k3_uring_persistent_completed.argtypes = [ctypes.c_void_p]
        lib.k3_uring_persistent_completed.restype = ctypes.c_int
        lib.k3_uring_persistent_first_ready_ns.argtypes = [ctypes.c_void_p]
        lib.k3_uring_persistent_first_ready_ns.restype = ctypes.c_uint64
        lib.k3_uring_persistent_all_ready_ns.argtypes = [ctypes.c_void_p]
        lib.k3_uring_persistent_all_ready_ns.restype = ctypes.c_uint64
        lib.k3_uring_persistent_submit_setup_ns.argtypes = [ctypes.c_void_p]
        lib.k3_uring_persistent_submit_setup_ns.restype = ctypes.c_uint64
        lib.k3_uring_persistent_finish.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.k3_uring_persistent_finish.restype = ctypes.c_int
        lib.k3_uring_persistent_destroy.argtypes = [ctypes.c_void_p]
        lib.k3_uring_persistent_destroy.restype = None
        _io_uring_lib = lib
    return _io_uring_lib


class _NativeIoUringBatch:
    """One native submission with Future-compatible per-expert handles."""

    def __init__(self, slots, paths, direct=None):
        self.slots = tuple(slots)
        self.paths = tuple(paths)
        self.count = len(self.slots)
        self.direct = (
            PREAD_IO_URING_DIRECT if direct is None else bool(direct)
        )
        self._lock = threading.Lock()
        self._closed = False
        self._error = None
        self._published = False
        self._started_ns = time.perf_counter_ns()
        self._success = [False] * self.count
        self._buffers = [
            (ctypes.c_ubyte * EXPERT_SPAN).from_buffer(slot.mm)
            for slot in self.slots
        ]
        path_bytes = [os.fsencode(path) for path in self.paths]
        path_array = (ctypes.c_char_p * self.count)(*path_bytes)
        pointer_array = (ctypes.c_void_p * self.count)(*[
            ctypes.addressof(buf) for buf in self._buffers
        ])
        self._lib = _load_io_uring_lib()
        error = ctypes.create_string_buffer(512)
        self._handle = self._lib.k3_uring_submit(
            path_array,
            pointer_array,
            self.count,
            EXPERT_SPAN,
            int(self.direct),
            error,
            len(error),
        )
        if not self._handle:
            self._error = NativeIoUringReadError(
                error.value.decode("utf-8", "replace")
                or "native io_uring submit failed"
            )
            _bump(pread_io_uring_failures=1)
            raise self._error
        _bump(
            pread_io_uring_batches=1,
            pread_io_uring_jobs=self.count,
            pread_io_uring_direct_jobs=self.count if self.direct else 0,
        )

    def handles(self):
        return [
            _NativeIoUringHandle(self, index)
            for index in range(self.count)
        ]

    def _publish(self, successful, first_ready_ns, all_ready_ns):
        if self._published:
            return
        self._published = True
        elapsed_ns = max(0, time.perf_counter_ns() - self._started_ns)
        _bump(
            pread_experts=successful,
            pread_bytes=successful * EXPERT_SPAN,
            pread_s=elapsed_ns / 1_000_000_000,
            pread_direct_reads=successful if self.direct else 0,
            pread_io_uring_completions=successful,
            pread_io_uring_bytes=successful * EXPERT_SPAN,
            pread_io_uring_first_ready_ns=int(first_ready_ns),
            pread_io_uring_all_ready_ns=int(all_ready_ns),
        )

    def _close_locked(self):
        if self._closed:
            return
        error = ctypes.create_string_buffer(512)
        first_ready_ns = int(
            self._lib.k3_uring_first_ready_ns(self._handle)
        )
        all_ready_ns = int(
            self._lib.k3_uring_all_ready_ns(self._handle)
        )
        rc = self._lib.k3_uring_close(
            self._handle, error, len(error)
        )
        self._handle = None
        self._closed = True
        self._buffers = []
        if rc != 0 and self._error is None:
            self._error = NativeIoUringReadError(
                error.value.decode("utf-8", "replace")
                or "native io_uring close failed"
            )
            _bump(pread_io_uring_failures=1)
        successful = self.count if self._error is None else sum(self._success)
        if self._error is None:
            self._success = [True] * self.count
        self._publish(successful, first_ready_ns, all_ready_ns)

    def result(self, index):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._success[index]:
                return self.slots[index]
            if self._closed:
                raise NativeIoUringReadError(
                    "native io_uring batch closed before requested result"
                )
            error = ctypes.create_string_buffer(512)
            started_ns = time.perf_counter_ns()
            rc = self._lib.k3_uring_wait_index(
                self._handle, index, error, len(error)
            )
            _bump(
                pread_io_uring_wait_ns=max(
                    0, time.perf_counter_ns() - started_ns
                )
            )
            if rc != 0:
                self._error = NativeIoUringReadError(
                    error.value.decode("utf-8", "replace")
                    or f"native io_uring read failed at index {index}"
                )
                _bump(pread_io_uring_failures=1)
                self._close_locked()
                raise self._error
            self._success[index] = True
            if self._lib.k3_uring_completed(self._handle) == self.count:
                all_ready_ns = int(
                    self._lib.k3_uring_all_ready_ns(self._handle)
                )
                first_ready_ns = int(
                    self._lib.k3_uring_first_ready_ns(self._handle)
                )
                error = ctypes.create_string_buffer(512)
                rc = self._lib.k3_uring_close(
                    self._handle, error, len(error)
                )
                self._handle = None
                self._closed = True
                self._buffers = []
                if rc != 0:
                    self._error = NativeIoUringReadError(
                        error.value.decode("utf-8", "replace")
                        or "native io_uring close failed"
                    )
                    _bump(pread_io_uring_failures=1)
                    raise self._error
                self._success = [True] * self.count
                self._publish(self.count, first_ready_ns, all_ready_ns)
            return self.slots[index]

    def cancel(self, index):
        del index
        # Submitted io_uring reads are intentionally non-cancelable in this
        # bounded PoC. Batch cleanup drains before any slot is recycled.
        return False

    def done(self, index):
        with self._lock:
            return self._success[index] or self._error is not None

    def close(self):
        with self._lock:
            self._close_locked()
            if self._error is not None:
                raise self._error

    def __del__(self):
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass


class _NativeIoUringHandle:
    """Subset of concurrent.futures.Future used by the local reader."""

    __slots__ = ("_batch", "_index")

    def __init__(self, batch, index):
        self._batch = batch
        self._index = index

    def cancel(self):
        return self._batch.cancel(self._index)

    def result(self, timeout=None):
        if timeout is not None:
            raise ValueError("native io_uring result timeout is unsupported")
        return self._batch.result(self._index)

    def cancelled(self):
        return False

    def done(self):
        return self._batch.done(self._index)


class _PersistentNativeSlot:
    """Numpy/raw views over one C-owned, permanently registered buffer."""

    __slots__ = ("arr", "raw", "_ctypes_buffer", "_native_lane")

    def __init__(self, address, lane):
        if not address:
            raise NativeIoUringReadError(
                "persistent io_uring returned a null buffer"
            )
        self._ctypes_buffer = (
            ctypes.c_ubyte * EXPERT_SPAN
        ).from_address(address)
        self.arr = np.ctypeslib.as_array(self._ctypes_buffer)
        pieces = {}
        for name, off, nbytes, shape in LAYOUT:
            weight, kind = name.split("_")
            pieces.setdefault(weight, {})[kind] = self.arr[
                off:off + nbytes
            ].reshape(shape)
        self.raw = {
            weight: (value["p"], value["s"])
            for weight, value in pieces.items()
        }
        self._native_lane = lane


class _PersistentNativeBatch:
    """Future-compatible submission on one pre-registered native lane."""

    def __init__(self, lane, count, direct, setup_ns):
        self.lane = lane
        self.slots = tuple(lane.slots[:count])
        self.count = int(count)
        self.direct = bool(direct)
        self.setup_ns = int(setup_ns)
        self._lock = threading.Lock()
        self._closed = False
        self._error = None
        self._success = [False] * self.count
        self._published = False
        self._started_ns = time.perf_counter_ns()

    def handles(self):
        return [
            _PersistentNativeHandle(self, index)
            for index in range(self.count)
        ]

    def _publish(self, successful, first_ready_ns, all_ready_ns):
        if self._published:
            return
        self._published = True
        elapsed_ns = max(0, time.perf_counter_ns() - self._started_ns)
        _bump(
            pread_experts=successful,
            pread_bytes=successful * EXPERT_SPAN,
            pread_s=elapsed_ns / 1_000_000_000,
            pread_direct_reads=successful if self.direct else 0,
            pread_io_uring_completions=successful,
            pread_io_uring_bytes=successful * EXPERT_SPAN,
            pread_io_uring_first_ready_ns=int(first_ready_ns),
            pread_io_uring_all_ready_ns=int(all_ready_ns),
            pread_io_uring_persistent_submit_setup_ns=self.setup_ns,
        )

    def _finish_locked(self):
        if self._closed:
            return
        lib = self.lane.lib
        context = self.lane.context
        error = ctypes.create_string_buffer(512)
        rc = lib.k3_uring_persistent_finish(
            context, error, len(error)
        )
        first_ready_ns = int(
            lib.k3_uring_persistent_first_ready_ns(context)
        )
        all_ready_ns = int(
            lib.k3_uring_persistent_all_ready_ns(context)
        )
        self._closed = True
        if rc != 0 and self._error is None:
            self._error = NativeIoUringReadError(
                error.value.decode("utf-8", "replace")
                or "persistent native io_uring finish failed"
            )
            _bump(pread_io_uring_failures=1)
        successful = self.count if self._error is None else sum(self._success)
        if self._error is None:
            self._success = [True] * self.count
        self._publish(successful, first_ready_ns, all_ready_ns)

    def result(self, index):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._success[index]:
                return self.slots[index]
            if self._closed:
                raise NativeIoUringReadError(
                    "persistent io_uring closed before requested result"
                )
            error = ctypes.create_string_buffer(512)
            started_ns = time.perf_counter_ns()
            rc = self.lane.lib.k3_uring_persistent_wait_index(
                self.lane.context, index, error, len(error)
            )
            _bump(
                pread_io_uring_wait_ns=max(
                    0, time.perf_counter_ns() - started_ns
                )
            )
            if rc != 0:
                self._error = NativeIoUringReadError(
                    error.value.decode("utf-8", "replace")
                    or f"persistent io_uring failed at index {index}"
                )
                _bump(pread_io_uring_failures=1)
                self._finish_locked()
                raise self._error
            self._success[index] = True
            if (self.lane.lib.k3_uring_persistent_completed(
                    self.lane.context) == self.count):
                self._finish_locked()
                if self._error is not None:
                    raise self._error
            return self.slots[index]

    def cancel(self, index):
        del index
        return False

    def done(self, index):
        with self._lock:
            return self._success[index] or self._error is not None

    def close(self):
        with self._lock:
            self._finish_locked()
            if self._error is not None:
                raise self._error


class _PersistentNativeHandle:
    __slots__ = ("_batch", "_index")

    def __init__(self, batch, index):
        self._batch = batch
        self._index = index

    def cancel(self):
        return self._batch.cancel(self._index)

    def result(self, timeout=None):
        if timeout is not None:
            raise ValueError("persistent io_uring timeout is unsupported")
        return self._batch.result(self._index)

    def cancelled(self):
        return False

    def done(self):
        return self._batch.done(self._index)


class _PersistentNativeLane:
    def __init__(self, pool, index):
        self.pool = pool
        self.index = int(index)
        self.lib = _load_io_uring_lib()
        error = ctypes.create_string_buffer(512)
        started_ns = time.perf_counter_ns()
        self.context = self.lib.k3_uring_persistent_create(
            PREAD_IO_URING_MAX_JOBS,
            EXPERT_SPAN,
            error,
            len(error),
        )
        setup_ns = max(0, time.perf_counter_ns() - started_ns)
        if not self.context:
            _bump(pread_io_uring_failures=1)
            raise NativeIoUringReadError(
                error.value.decode("utf-8", "replace")
                or "persistent io_uring context creation failed"
            )
        try:
            self.slots = [
                _PersistentNativeSlot(
                    self.lib.k3_uring_persistent_buffer(
                        self.context, slot_index
                    ),
                    self,
                )
                for slot_index in range(PREAD_IO_URING_MAX_JOBS)
            ]
        except Exception:
            self.lib.k3_uring_persistent_destroy(self.context)
            self.context = None
            raise
        self.in_use = False
        self.batch = None
        self.uses = 0
        _bump(
            pread_io_uring_persistent_contexts=1,
            pread_io_uring_persistent_context_setup_ns=setup_ns,
        )

    def submit(self, paths, direct):
        if not self.in_use or self.batch is not None:
            raise AssertionError("persistent io_uring lane is not reserved")
        count = len(paths)
        path_bytes = [os.fsencode(path) for path in paths]
        path_array = (ctypes.c_char_p * count)(*path_bytes)
        error = ctypes.create_string_buffer(512)
        rc = self.lib.k3_uring_persistent_submit(
            self.context,
            path_array,
            count,
            int(bool(direct)),
            error,
            len(error),
        )
        if rc != 0:
            _bump(pread_io_uring_failures=1)
            raise NativeIoUringReadError(
                error.value.decode("utf-8", "replace")
                or "persistent io_uring submit failed"
            )
        self.uses += 1
        if self.uses > 1:
            _bump(pread_io_uring_persistent_reuses=1)
        setup_ns = int(
            self.lib.k3_uring_persistent_submit_setup_ns(self.context)
        )
        self.batch = _PersistentNativeBatch(
            self, count, direct, setup_ns
        )
        return self.batch

    def release(self):
        if not self.in_use:
            return False
        if self.batch is not None:
            self.batch.close()
        self.batch = None
        self.in_use = False
        self.pool._released()
        return True

    def destroy(self):
        if self.context:
            if self.batch is not None:
                try:
                    self.batch.close()
                except Exception:
                    pass
            self.batch = None
            self.in_use = False
            self.slots = []
            self.lib.k3_uring_persistent_destroy(self.context)
            self.context = None


class _PersistentNativePool:
    """Four bounded lanes cover PREAD_DEPTH=2 plus prefetch/demand overlap."""

    def __init__(self, lanes=PREAD_IO_URING_LANES):
        self._condition = threading.Condition()
        self._closed = False
        self.lanes = [
            _PersistentNativeLane(self, index) for index in range(lanes)
        ]

    def submit(self, paths, direct):
        started_ns = time.perf_counter_ns()
        with self._condition:
            while True:
                if self._closed:
                    raise NativeIoUringReadError(
                        "persistent io_uring pool is closed"
                    )
                lane = next(
                    (candidate for candidate in self.lanes
                     if not candidate.in_use),
                    None,
                )
                if lane is not None:
                    # Reserve under the pool lock; lane.submit replaces this
                    # sentinel with its real batch before another acquire.
                    lane.in_use = True
                    break
                self._condition.wait()
        _bump(
            pread_io_uring_persistent_pool_wait_ns=max(
                0, time.perf_counter_ns() - started_ns
            )
        )
        try:
            return lane.submit(paths, direct)
        except Exception:
            lane.in_use = False
            with self._condition:
                self._condition.notify()
            raise

    def _released(self):
        with self._condition:
            self._condition.notify()

    def shutdown(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for lane in self.lanes:
            lane.destroy()
        self.lanes = []


class _PreadReader:
    """Persistent worker pool + recycled slot pool. One instance per process."""

    def __init__(self, use_ring=None, workers=None):
        self._workers = workers or PREAD_WORKERS
        self._use_ring = PREAD_RING if use_ring is None else bool(use_ring)
        self._ring = (
            _PreadWorkerRing(self._workers)
            if self._use_ring else None
        )
        # The legacy path creates this eagerly. Ring mode keeps a lazy executor
        # only for legacy .npz fallbacks, so the all-.bin steady state really
        # uses exactly the fixed ring threads.
        self._ex = (
            None if self._use_ring
            else concurrent.futures.ThreadPoolExecutor(
                self._workers, thread_name_prefix="k3pread"
            )
        )
        self._free = []                       # idle _Slot objects
        self._gens = collections.deque()      # [[slot, ...]] youngest last
        self._pending = {}                    # layer -> {eid: (slot, future)}
        self._lock = threading.Lock()
        self._io_uring_pool = None

    def _fallback_executor(self):
        if self._ex is not None:
            return self._ex
        with self._lock:
            if self._ex is None:
                self._ex = concurrent.futures.ThreadPoolExecutor(
                    self._workers, thread_name_prefix="k3pread-fallback"
                )
            return self._ex

    # -- slot bookkeeping ---------------------------------------------------
    def _take(self, n):
        with self._lock:
            out = [self._free.pop() for _ in range(min(n, len(self._free)))]
        out += [_Slot() for _ in range(n - len(out))]
        return out

    def _give(self, slots):
        native_lanes = {
            slot._native_lane
            for slot in slots
            if isinstance(slot, _PersistentNativeSlot)
        }
        normal = [
            slot for slot in slots
            if not isinstance(slot, _PersistentNativeSlot)
        ]
        for lane in native_lanes:
            lane.release()
        if not normal:
            return
        with self._lock:
            self._free.extend(normal)
            drop = len(self._free) - PREAD_MAX_FREE
            extra = [self._free.pop() for _ in range(drop)] if drop > 0 else []
        del extra                             # unmaps the surplus prefill slots

    def _retire(self, slots):
        """Publish this call's slots; recycle the ones PREAD_DEPTH calls old."""
        old = []
        with self._lock:
            self._gens.append(slots)
            while len(self._gens) > max(1, PREAD_DEPTH):
                old.extend(self._gens.popleft())
        if old:
            self._give(old)

    # -- reads --------------------------------------------------------------
    def _job(self, slot, path):
        t0 = time.time()
        slot.read(path)
        _bump(pread_experts=1, pread_bytes=EXPERT_SPAN, pread_s=time.time() - t0)
        return slot

    def _submit(self, layer, eids, *, use_io_uring=False):
        if (PREAD_IO_URING and use_io_uring
                and len(eids) <= PREAD_IO_URING_MAX_JOBS):
            paths = [_cache_path_bin(layer, e) for e in eids]
            if PREAD_IO_URING_PERSISTENT:
                if self._io_uring_pool is None:
                    self._io_uring_pool = _PersistentNativePool()
                native = self._io_uring_pool.submit(
                    paths, PREAD_IO_URING_DIRECT
                )
                _bump(
                    pread_io_uring_batches=1,
                    pread_io_uring_jobs=len(eids),
                    pread_io_uring_direct_jobs=(
                        len(eids) if PREAD_IO_URING_DIRECT else 0
                    ),
                )
                return {
                    e: (slot, handle)
                    for e, slot, handle in zip(
                        eids, native.slots, native.handles()
                    )
                }
            slots = self._take(len(eids))
            try:
                native = _NativeIoUringBatch(slots, paths)
            except Exception:
                self._give(slots)
                raise
            handles = native.handles()
            return {
                e: (slot, handle)
                for e, slot, handle in zip(eids, slots, handles)
            }
        slots = self._take(len(eids))
        if self._ring is not None:
            handles = self._ring.submit(
                slots, [_cache_path_bin(layer, e) for e in eids]
            )
            return {
                e: (slot, handle)
                for e, slot, handle in zip(eids, slots, handles)
            }
        return {
            e: (
                slot,
                self._fallback_executor().submit(
                    self._job, slot, _cache_path_bin(layer, e)
                ),
            )
            for e, slot in zip(eids, slots)
        }

    def prefetch(self, layer, eids):
        """Speculatively start layer `layer`'s reads. At most one layer is kept
        outstanding; a superseded prefetch is drained and its slots recycled."""
        eids = [e for e in eids if _has_bin(layer, e)]
        if not eids:
            return
        with self._lock:
            busy = layer in self._pending or len(self._pending) >= 1
        if busy:
            return
        jobs = self._submit(layer, eids, use_io_uring=True)
        with self._lock:
            self._pending[layer] = jobs

    def _drain(self, jobs):
        """Wait out unwanted in-flight reads and hand their slots back."""
        spare = []
        # Cancel every queued loser *before* waiting for any running loser.
        # The old single loop waited on the first active future; while it was
        # blocked, workers pulled the still-queued speculative futures behind
        # it, often completing the entire wrong prefetch before demand could be
        # submitted.  Two phases bound waste to the jobs already inside pread().
        running = []
        for slot, fut in jobs.values():
            if not fut.cancel():
                running.append(fut)
            spare.append(slot)
        for fut in running:
            try:
                fut.result()
            except Exception:
                pass
        _bump(prefetch_wasted=len(spare))
        self._give(spare)

    def drop_prefetch(self):
        with self._lock:
            pend, self._pending = self._pending, {}
        for jobs in pend.values():
            self._drain(jobs)

    def read_layer(self, layer, eids):
        """{eid: {"w1": (packed, scale), ...}} for the whole selected set, plus
        the list of eids with nothing on disk (those go back to the HTTP path).

        .bin spans go through the pread pool; legacy .npz entries keep the old
        np.load path but are submitted to the same pool first, so they overlap
        with the raw reads instead of running serially after them."""
        started_ns = time.perf_counter_ns()
        want, other = [], []
        for e in eids:
            (want if _has_bin(layer, e) else other).append(e)
        npz = {
            e: self._fallback_executor().submit(_cache_load, layer, e)
            for e in other
        }
        missing = []
        with self._lock:
            pend = self._pending.pop(layer, None)
        jobs = {}
        if pend:
            hits = [e for e in want if e in pend]
            _bump(prefetch_hits=len(hits))
            for e in hits:
                jobs[e] = pend.pop(e)
            if pend:
                self._drain(pend)             # speculation misses -> free slots
            want = [e for e in want if e not in jobs]
        if want:
            jobs.update(self._submit(layer, want))
        raw, slots = {}, []
        local_failures = []
        for e, (slot, fut) in jobs.items():
            try:
                fut.result()
                raw[e] = slot.raw
            except NativeIoUringReadError:
                _bump(pread_local_failures=1)
                raise
            except Exception as first_error:
                path = _cache_path_bin(layer, e)
                if _raw_file_valid(layer, e):
                    # A transient local pread error must not masquerade as a
                    # network cache miss. Retry once outside the worker pool;
                    # a complete retry overwrites any partial first read.
                    started = time.time()
                    try:
                        slot.read(path)
                    except Exception as retry_error:
                        _bump(pread_local_failures=1)
                        local_failures.append(
                            (e, path, first_error, retry_error)
                        )
                    else:
                        _bump(
                            pread_experts=1,
                            pread_bytes=EXPERT_SPAN,
                            pread_s=time.time() - started,
                            pread_retries=1,
                        )
                        raw[e] = slot.raw
                else:
                    # The file genuinely disappeared or changed after startup;
                    # only this case is eligible for legacy/HTTP recovery.
                    _drop_bin(layer, e)
                    missing.append(e)
            slots.append(slot)
        self._retire(slots)
        _bump(expert_disk=len(raw))
        # A stale presence record degrades to the ordinary npz/HTTP path; the
        # miss list below owns recovery rather than taking down the run.
        for e, fut in npz.items():
            hit = fut.result()
            if hit is None:
                missing.append(e)
            else:
                raw[e] = hit
                _bump(npz_experts=1)
        if local_failures:
            e, path, first_error, retry_error = local_failures[0]
            raise LocalExpertReadError(
                f"local expert L{layer}-E{e} failed two reads even though "
                f"{path} remains a regular {EXPERT_SPAN}-byte file; refusing "
                "to disguise the local I/O failure as an HTTP cache miss "
                f"(first: {type(first_error).__name__}: {first_error}; "
                f"retry: {type(retry_error).__name__}: {retry_error})"
            ) from retry_error
        _record_layer_expert_io(
            layer,
            len(eids),
            len(raw),
            time.perf_counter_ns() - started_ns,
            time.perf_counter_ns() - started_ns,
            "pread_layer",
        )
        return raw, missing

    def read_layer_groups(self, layer, eids, group_size):
        """Yield ``(eids, raw)`` groups while later real experts stay in flight.

        ``begin_layer_groups`` proves every requested expert has a raw .bin
        before this generator is created.  All jobs are submitted up front in
        caller order, so a weight-priority caller gets its first useful group
        as soon as those futures land while the pool continues later reads.

        Slots are retired only after the generator finishes or is closed.  This
        keeps every yielded raw view valid through all Metal dispatches and
        makes exception/fallback cleanup capability-neutral.
        """
        started_ns = time.perf_counter_ns()
        eids = list(eids)
        if group_size <= 0 or len(set(eids)) != len(eids):
            raise ValueError("group_size must be positive and eids unique")
        with self._lock:
            pend = self._pending.pop(layer, None)
        jobs = {}
        if pend:
            hits = [e for e in eids if e in pend]
            _bump(prefetch_hits=len(hits))
            for e in hits:
                jobs[e] = pend.pop(e)
            if pend:
                self._drain(pend)
        want = [e for e in eids if e not in jobs]
        if want:
            jobs.update(self._submit(layer, want))

        slots = [jobs[e][0] for e in eids]
        settled = set()
        successful = set()
        _bump(grouped_calls=1)
        try:
            for start in range(0, len(eids), group_size):
                group_eids = eids[start:start + group_size]
                raw = {}
                for e in group_eids:
                    slot, fut = jobs[e]
                    try:
                        fut.result()
                    except NativeIoUringReadError:
                        settled.add(e)
                        _bump(pread_local_failures=1)
                        raise
                    except Exception as first_error:
                        path = _cache_path_bin(layer, e)
                        if _raw_file_valid(layer, e):
                            started = time.time()
                            try:
                                slot.read(path)
                            except Exception as retry_error:
                                settled.add(e)
                                _bump(pread_local_failures=1)
                                raise LocalExpertReadError(
                                    f"local expert L{layer}-E{e} failed two "
                                    f"grouped reads even though {path} remains "
                                    f"a regular {EXPERT_SPAN}-byte file; "
                                    "refusing HTTP fallback "
                                    f"(first: {type(first_error).__name__}: "
                                    f"{first_error}; retry: "
                                    f"{type(retry_error).__name__}: "
                                    f"{retry_error})"
                                ) from retry_error
                            _bump(
                                pread_experts=1,
                                pread_bytes=EXPERT_SPAN,
                                pread_s=time.time() - started,
                                pread_retries=1,
                            )
                        else:
                            _drop_bin(layer, e)
                            settled.add(e)
                            _bump(grouped_fallbacks=1)
                            raise GroupReadError(
                                f"grouped read failed for L{layer}-E{e}"
                            ) from first_error
                    settled.add(e)
                    successful.add(e)
                    raw[e] = slot.raw
                _bump(grouped_yields=1)
                yield group_eids, raw
        finally:
            # A Metal failure, explicit generator close, or later read failure
            # must not recycle a slot while pread is still writing into it.
            running = []
            for e in eids:
                if e in settled:
                    continue
                _slot, fut = jobs[e]
                if not fut.cancel():
                    running.append((e, fut))
                settled.add(e)
            # Cancel every queued group before blocking on running reads. This
            # is the same lifetime rule as _drain(): otherwise workers can turn
            # all later groups into I/O while cleanup waits on the first one.
            for e, fut in running:
                try:
                    fut.result()
                    successful.add(e)
                except Exception:
                    # Keep a still-valid local file eligible for a fresh local
                    # retry on the next request. Only a file that actually
                    # vanished or changed is allowed to become a cache miss.
                    if not _raw_file_valid(layer, e):
                        _drop_bin(layer, e)
            self._retire(slots)
            _bump(expert_disk=len(successful))
            _record_layer_expert_io(
                layer,
                len(eids),
                len(successful),
                time.perf_counter_ns() - started_ns,
                time.perf_counter_ns() - started_ns,
                "grouped_generator",
            )

    def shutdown(self):
        """Drain owned work and stop worker threads (primarily tests/tools)."""
        self.drop_prefetch()
        if self._ring is not None:
            self._ring.close(cancel_pending=True)
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=True)
        self._ring = None
        self._ex = None
        with self._lock:
            self._pending.clear()
            self._free.clear()
            self._gens.clear()
        if self._io_uring_pool is not None:
            self._io_uring_pool.shutdown()
            self._io_uring_pool = None


_reader = None
_reader_lock = threading.Lock()


def reader():
    global _reader
    if _reader is None:
        with _reader_lock:
            if _reader is None:
                _reader = _PreadReader()
    return _reader


def prefetch_layer(layer, eids):
    """Start a layer's expert reads early (K3_EXPERT_READ=pread only)."""
    if EXPERT_READ == "pread":
        reader().prefetch(layer, list(eids))


def drop_prefetch():
    if EXPERT_READ == "pread" and _reader is not None:
        _reader.drop_prefetch()


def begin_layer_groups(layer, eids, group_size):
    """Return a local grouped-read iterator, or ``None`` for safe fallback.

    Grouping is intentionally local-pread-only.  A legacy .npz, absent expert,
    HTTP fetch, non-positive group size, or duplicate ID takes the unchanged
    ``fetch_experts`` path before any grouped work is submitted.
    """
    eids = list(eids)
    if (EXPERT_READ != "pread" or group_size <= 0
            or len(set(eids)) != len(eids)
            or any(not _has_bin(layer, e) for e in eids)):
        return None
    return reader().read_layer_groups(layer, eids, group_size)


def begin_layer_groups_eager(layer, eids, group_size):
    """Start every local grouped read now, or return ``None`` before submission.

    Unlike :func:`begin_layer_groups`, the returned context-managed batch owns
    already-submitted I/O even when the caller has not begun iterating it.
    """
    eids = list(eids)
    if (EXPERT_READ != "pread" or group_size <= 0
            or len(set(eids)) != len(eids)
            or any(not _has_bin(layer, eid) for eid in eids)):
        return None
    return _start_eager_layer_groups(reader(), layer, eids, group_size)


def begin_layer_groups_windowed(
    layer, eids, group_size, window_groups=2, completion_order=False
):
    """Start bounded prefill read-ahead, or return ``None`` safely."""
    eids = list(eids)
    if (
        EXPERT_READ != "pread"
        or group_size <= 0
        or window_groups <= 0
        or len(set(eids)) != len(eids)
        or any(not _has_bin(layer, eid) for eid in eids)
    ):
        return None
    return _WindowedLayerGroupBatch(
        reader(), layer, eids, group_size, window_groups, completion_order
    )


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def _slice_expert(buf, base=0):
    """Slice one expert's 6 tensors out of a fetched buffer."""
    out = {}
    for name, off, nb, shape in LAYOUT:
        w, kind = name.split("_")
        a = np.frombuffer(buf, dtype=np.uint8, count=nb,
                          offset=base + off).reshape(shape)
        out.setdefault(w, {})[kind] = a
    return {w: (d["p"], d["s"]) for w, d in out.items()}


def _cache_path(layer, eid):
    return os.path.join(ECACHE, f"L{layer}-E{eid}.npz")


def _cache_path_bin(layer, eid):
    # raw format: the expert's 17,547,264-byte shard span verbatim (w1_p w1_s w2_p
    # w2_s w3_p w3_s) — zero-parse, mmap-able; npz kept as read fallback
    return os.path.join(ECACHE, f"L{layer}-E{eid}.bin")


def _has_bin(layer, eid):
    # Startup validated every entry's size. Individual set operations are
    # atomic under CPython; writes still use a lock so alternate runtimes have
    # an uncomplicated synchronization contract.
    return f"L{layer}-E{eid}.bin" in _raw_presence


def _raw_file_valid(layer, eid):
    """Revalidate a raw expert after a local read error without following links."""
    try:
        info = os.lstat(_cache_path_bin(layer, eid))
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == EXPERT_SPAN


def _drop_bin(layer, eid):
    """Forget a stale cache entry after an actual open/read failure."""
    with _raw_presence_lock:
        _raw_presence.discard(f"L{layer}-E{eid}.bin")


def _cache_store_raw(layer, eid, span):
    path = _cache_path_bin(layer, eid)
    if ASYNC_CACHE_WRITE:
        writer = _get_cache_writer()
        if writer.submit(
            path,
            span,
            on_published=_cache_write_published,
            on_error=_cache_write_error,
        ):
            _bump(cache_write_enqueued=1)
            return
        # A caller racing explicit shutdown still preserves the cache object.
        _bump(cache_write_sync_fallbacks=1)
    atomic_publish(path, span)
    _bump(cache_write_sync=1)
    _cache_write_published(path, len(span))


def _cache_load(layer, eid):
    path = _cache_path_bin(layer, eid)
    if os.path.exists(path) and os.path.getsize(path) == EXPERT_SPAN:
        buf = np.memmap(path, dtype=np.uint8, mode="r")
        _bump(expert_disk=1)
        return _slice_expert(buf)
    path = _cache_path(layer, eid)
    if not os.path.exists(path):
        return None
    z = np.load(path)
    _bump(expert_disk=1)
    return {w: (z[w + "_p"], z[w + "_s"]) for w in ("w1", "w2", "w3")}


def fetch_expert_raw(layer, eid):
    """Drop-in for k3loader.fetch_expert_raw: dict w -> (packed u8, scale u8).
    One coalesced Range request over a persistent connection on cache miss."""
    hit = _cache_load(layer, eid)
    if hit is not None:
        return hit
    shard, start, _ = expert_span(layer, eid)
    buf = _range_get(shard, start, EXPERT_SPAN)
    ws = _slice_expert(buf)
    _cache_store_raw(layer, eid, buf)
    _bump(expert_http=1)
    return ws


def _fetch_group(shard, group):
    """group: list of (layer, eid, start) sorted, file-contiguous. One request."""
    base = group[0][2]
    size = group[-1][2] + EXPERT_SPAN - base
    buf = _range_get(shard, base, size)
    if len(group) > 1:
        _bump(coalesced_spans=1)
    out = {}
    for layer, eid, start in group:
        ws = _slice_expert(buf, base=start - base)
        _cache_store_raw(layer, eid, buf[start - base:start - base + EXPERT_SPAN])
        _bump(expert_http=1)
        out[eid] = ws
    return out


def _finish(raw, dequant):
    if not dequant:
        return {e: {w: (np.ascontiguousarray(p), np.ascontiguousarray(s))
                    for w, (p, s) in ws.items()} for e, ws in raw.items()}
    import torch
    from mxfp4 import dequant_mxfp4
    return {e: {w: torch.from_numpy(dequant_mxfp4(p, s))
                for w, (p, s) in ws.items()} for e, ws in raw.items()}


def fetch_experts(layer, eids, workers=None, dequant=True, coalesce=True):
    """Parallel fetch of a routed set; signature-compatible with k3loader.
    Coalesces file-adjacent misses into single multi-expert Range requests.

    With K3_EXPERT_READ=pread the .bin-cached experts of the whole layer are
    read up front by the worker pool; the returned arrays are views into
    recycled buffers and stay valid for K3_PREAD_DEPTH (default 2) further
    fetch_experts() calls — long enough for the caller's MoE kernel to run."""
    workers = workers or MAX_CONNS
    raw, misses = {}, []
    if EXPERT_READ == "pread":
        raw, misses = reader().read_layer(layer, list(eids))
        if not misses:                       # the all-local steady state
            return _finish(raw, dequant)
    else:
        for e in eids:
            hit = _cache_load(layer, e)
            if hit is not None:
                raw[e] = hit
            else:
                misses.append(e)
    if misses:
        spans = sorted((expert_span(layer, e)[1], e) for e in misses)
        shard = expert_span(layer, misses[0])[0]
        groups, cur = [], [(layer, spans[0][1], spans[0][0])]
        for s, e in spans[1:]:
            if coalesce and s == cur[-1][2] + EXPERT_SPAN and len(cur) < MAX_COALESCE:
                cur.append((layer, e, s))
            else:
                groups.append(cur)
                cur = [(layer, e, s)]
        groups.append(cur)
        with concurrent.futures.ThreadPoolExecutor(min(workers, len(groups))) as ex:
            for fut in [ex.submit(_fetch_group, shard, g) for g in groups]:
                raw.update(fut.result())
    return _finish(raw, dequant)


def close():
    """Close pooled connections (safe to call between batches)."""
    global _httpx_client
    # Surface background persistence errors at an ordinary lifecycle boundary
    # without permanently disabling the writer; atexit performs final shutdown.
    flush_cache_writes(raise_errors=True)
    with _pool._lock:
        for _, c in _pool._idle:
            try:
                c.close()
            except Exception:
                pass
        _pool._idle.clear()
    if _httpx_client is not None:
        _httpx_client.close()
        _httpx_client = None
