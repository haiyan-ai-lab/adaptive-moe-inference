"""Multi-token speculative decode for lazy-K3.

WHY
---
The 53 GB int8 spine is re-read from disk once per FORWARD PASS, not once per
token: ~7.5 s of a ~15 s decode token.  A T=D+1 pass pays that read exactly
once.  So the whole game is "emit as many verified tokens as possible per
pass".  Today's shipped speculation drafts one token and verifies a T=2 batch;
this module generalises that to D drafts verified in one T=D+1 pass, accepting
the longest correct prefix (standard speculative decoding, greedy verifier =
lossless by construction).

THE CRUX: PARTIAL-ACCEPT ROLLBACK
---------------------------------
A pass consumes T=D+1 positions but on a partial accept only k+1 of them are
real.  The cache has to be left exactly as if only those k+1 had been fed.

  * MLA (full attention) is trivially truncatable: `KimiDynamicCache.update`
    cats along dim=2, and this checkpoint is NoPE (`mla_use_nope`, rotary_emb
    is None), so a key/value row depends only on its own hidden state.  Cutting
    to `pre_len + k + 1` is exact.

  * KDA (linear attention) is a fold.  `cache.recurrent_states[i]` after the
    pass is S_T; there is no S_{k+1} to truncate to, and the delta rule is not
    invertible in fp32.  Whole-tensor restore (what `restore_states` does) can
    only go back to S_0.

Three ways out; this file implements the first two.

  replay  (K3_SPEC_ROLLBACK=replay, explicit experimental mode)
      Capture the *inputs* to each KDA layer's recurrence during the pass --
      q,k,v,g,beta [B,T,H,*] plus the pre-pass `initial_state` reference and the
      three raw short-conv inputs.  That is ~340 KB x T per KDA layer (~120 MB
      at T=5 over 69 layers), versus 6.3 MB x 69 = 434 MB for one state clone.
      On a partial accept, re-run the SAME fla kernel on the first k+1 columns
      from the same initial_state.
        Why it is exact: `_kda_core` is a plain sequential loop over t whose
        step depends only on (S, position-t inputs); every per-position
        transform (l2norm, sigmoid, gate, scale) is elementwise in t.  So the
        first k+1 iterations of the T-column run and the k+1-column run are the
        same arithmetic in the same order on the same bits -> bit-identical
        S_{k+1}.  (Verified numerically in tools/test_spec_replay.py.)
      The conv state needs no replay at all: ShortConvolution's cache is
      literally "the last W raw inputs", so the state after position j is
      cat([pre_state, x])[:, :, j+1 : j+1+W] -- a pure window of tensors we
      already hold.  Same identity is used by both the conv1d and the mulsum
      branches of the shim, so this is path-independent.
      Cost: one recurrence (no projections, no spine, no experts) over <=D+1
      columns on the 69 KDA layers, only when 0 <= k < D.

  rerun   (K3_SPEC_ROLLBACK=rerun, default)
      Snapshot with the existing certified `snapshot_states`, and on a partial
      accept `restore_states` + one extra forward pass over the k+1 accepted
      tokens.  Uses no new machinery -- it is exactly today's "spec-miss" redo
      generalised -- so it is the reference the `replay` path is checked
      against.  Costs a second spine read whenever k < D.

  (not implemented) strict all-or-nothing: accept only k==D.  Acceptance decays
  geometrically in D, so it wastes the whole point of a deeper draft.

NUMERICS PARITY
---------------
`fla/ops/kda/__init__.py` picks the CPU recurrence path only when
`q.shape[1] <= 4 and K3_KDA_RECUR == "cpu"`. Under the shipped default
(K3_KDA_RECUR unset -> "device") every T stays on its selected device and there
is nothing to reconcile. But under K3_KDA_RECUR=cpu an MPS T=1 or
T=2 decode runs the recurrence on CPU while a T>=5 pass would silently switch
to MPS -- different fp32 reduction order, so a near-tie token could flip and the
"same tokens as K3_SPEC=0" guarantee would be lost.  K3_SPEC_RECUR_MATCH=1
(default) therefore moves the recurrence inputs to CPU itself whenever that
would have happened, reproducing the shim's CPU branch exactly (it also returns
the state CPU-resident, as that branch does).

The portable short-convolution path keeps cache state bit-identical and output
inside a strict few-ulp gate for one T-position call versus T repeated
one-position calls. It is automatic through T=9 on CPU and forceable elsewhere.
Dense projections around it can also select shape-dependent floating-point
reductions, so production gates compare emitted token IDs with fresh sequential
controls rather than claiming every batched hidden tensor is byte-identical.

FLAGS
-----
K3_SPEC_DEPTH       1 (default, = today's code path, untouched) .. 8
K3_SPEC_ADAPT       0 (default) | 1   shrink depth when drafts keep missing
K3_SPEC_ROLLBACK    rerun (default) | replay (explicit experimental mode)
K3_SPEC_MIN_N       2 (default) shortest n-gram suffix allowed as a draft source
K3_SPEC_MAX_N       6 (default) longest
K3_SPEC_RECUR_MATCH 1 (default) | 0   see NUMERICS PARITY
K3_SPEC_FUZZ        0 (default) | 1   correctness harness: poison drafts from a
                    rotating index so k cycles over 0..D-1 and every rollback
                    depth is exercised. Output MUST be unchanged; that is the
                    whole claim being tested.
"""
import math
import os

import torch

import row_exact_t

# Layer-0 operand trace.  Every projection, the depthwise convolutions and the
# KDA recurrence have each been shown token-shape exact in isolation, yet the
# rebuilt layer-0 state still differs from the T=1 state by about 1.5e-8.  This
# records a digest of each operand at token position 0 so the surviving
# operator can be named from evidence instead of inferred.
TRACE_LAYER = None
TRACE_TOKENS = 1
TRACE = []


def trace_enable(layer_index, tokens=1):
    global TRACE_LAYER, TRACE_TOKENS
    TRACE_LAYER = None if layer_index is None else int(layer_index)
    TRACE_TOKENS = max(1, int(tokens))
    TRACE.clear()


def _trace_digest(name, tensor):
    """One digest per token position, so a divergence past position 0 is visible.

    Hashing only ``[:, :1]`` proved layer 0's first position exact while the
    committed state stayed wrong -- the residual can only be at later positions,
    which that view cannot see.
    """
    if TRACE_LAYER is None or not torch.is_tensor(tensor):
        return
    TRACE.append((name, row_digests(tensor, TRACE_TOKENS)))


def row_digests(tensor, tokens):
    """Digest each token row, or the whole tensor when it has no token axis."""
    if tensor.ndim >= 3 and int(tensor.shape[1]) == tokens:
        return [
            _hash_tensor(tensor[:, t:t + 1].contiguous())
            for t in range(tokens)
        ]
    return [_hash_tensor(tensor.contiguous())]


def _hash_tensor(t):
    import hashlib
    return hashlib.sha256(
        t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
    ).hexdigest()[:16]


def trace_take():
    rows = list(TRACE)
    TRACE.clear()
    return rows

DEPTH = max(1, min(8, int(os.environ.get("K3_SPEC_DEPTH", "1"))))
ADAPT = os.environ.get("K3_SPEC_ADAPT", "0") == "1"
ROLLBACK = os.environ.get("K3_SPEC_ROLLBACK", "rerun").lower()
if ROLLBACK not in {"replay", "rerun"}:
    raise ValueError("K3_SPEC_ROLLBACK must be replay or rerun")
MIN_N = int(os.environ.get("K3_SPEC_MIN_N", "2"))
MAX_N = int(os.environ.get("K3_SPEC_MAX_N", "6"))
RECUR_MATCH = os.environ.get("K3_SPEC_RECUR_MATCH", "1") == "1"
FUZZ = os.environ.get("K3_SPEC_FUZZ", "0") == "1"   # correctness harness only

STATS = {"passes": 0, "drafted": 0, "accepted": 0, "emitted": 0,
         "full_accepts": 0, "replays": 0, "reruns": 0, "nodraft": 0}

_FORCE_CPU = False          # set by install(): mirror the shim's CPU branch
_CONV_W = 4                 # short_conv_kernel_size; refreshed by install()
_CAP = None                 # None = capture disarmed; else {layer_idx: _Rec}
_CAP_EXPECTED = None        # None = caller did not request strict layer audit
_layer_idx = lambda: -1     # noqa: E731  injected by install()


class CaptureAuditError(RuntimeError):
    """Speculative state cannot be proven safe to commit or replay."""

    def __init__(self, message, telemetry):
        super().__init__(message)
        self.telemetry = telemetry


def _normalize_expected_layers(expected_layers, phase):
    if expected_layers is None:
        return None
    normalized = tuple(int(layer) for layer in expected_layers)
    seen = set()
    duplicates = []
    for layer in normalized:
        if layer in seen and layer not in duplicates:
            duplicates.append(layer)
        seen.add(layer)
    if duplicates:
        telemetry = {
            "phase": str(phase),
            "armed": _CAP is not None,
            "complete": False,
            "expected_layers": sorted(normalized),
            "captured_layers": [],
            "missing_layers": [],
            "unexpected_layers": [],
            "duplicate_layers": sorted(duplicates),
        }
        duplicate = ", ".join(map(str, telemetry["duplicate_layers"]))
        raise CaptureAuditError(
            f"{phase}: expected KDA layer IDs contain duplicates: {duplicate}",
            telemetry,
        )
    return normalized


def _recurrence_shape_errors(rec):
    """Return JSON-friendly shape errors for one captured KDA call."""
    errors = {}
    kw = rec.kw or {}
    tensors = {}
    for name in ("q", "k", "v", "g", "beta", "initial_state"):
        value = kw.get(name)
        if not torch.is_tensor(value):
            errors[name] = "missing or not a tensor"
        else:
            tensors[name] = value
    q = tensors.get("q")
    if q is None or q.ndim != 4:
        if q is not None:
            errors["q"] = list(q.shape)
        return errors
    B, T, H, K = q.shape
    for name in ("k", "g"):
        value = tensors.get(name)
        if value is not None and (
            value.ndim != 4 or tuple(value.shape) != (B, T, H, K)
        ):
            errors[name] = list(value.shape)
    v = tensors.get("v")
    if v is not None and (
        v.ndim != 4 or tuple(v.shape[:3]) != (B, T, H)
    ):
        errors["v"] = list(v.shape)
    beta = tensors.get("beta")
    if beta is not None and (
        beta.ndim != 3 or tuple(beta.shape) != (B, T, H)
    ):
        errors["beta"] = list(beta.shape)
    initial_state = tensors.get("initial_state")
    expected_state = None if v is None or v.ndim != 4 else (B, H, K, v.shape[-1])
    if initial_state is not None and (
        initial_state.ndim != 4
        or expected_state is None
        or tuple(initial_state.shape) != expected_state
    ):
        errors["initial_state"] = list(initial_state.shape)
    return errors


def _conv_capture_errors(rec):
    errors = {}
    if len(rec.conv) != 3:
        errors.update(call_count=len(rec.conv), expected_call_count=3)
    kw = rec.kw or {}
    q = kw.get("q")
    if not torch.is_tensor(q) or q.ndim != 4:
        return errors
    B, T = q.shape[:2]
    expected_shapes = []
    for name in ("q", "k", "v"):
        value = kw.get(name)
        if not torch.is_tensor(value) or value.ndim != 4:
            expected_shapes.append(None)
        else:
            expected_shapes.append(
                (B, T, int(value.shape[2]) * int(value.shape[3]))
            )
    call_errors = []
    for index, (x, pre) in enumerate(rec.conv):
        issue = {"index": index}
        invalid = False
        expected_shape = (
            expected_shapes[index] if index < len(expected_shapes) else None
        )
        if not torch.is_tensor(x) or x.ndim != 3:
            issue["x_shape"] = None if not torch.is_tensor(x) else list(x.shape)
            invalid = True
        else:
            issue["x_shape"] = list(x.shape)
            if expected_shape is not None:
                issue["expected_shape"] = list(expected_shape)
            if (
                expected_shape is not None
                and tuple(x.shape) != expected_shape
            ):
                invalid = True
            expected_pre_shape = (
                B,
                expected_shape[-1] if expected_shape is not None
                else int(x.shape[-1]),
                _CONV_W,
            )
            if pre is not None and (
                not torch.is_tensor(pre)
                or pre.ndim != 3
                or tuple(pre.shape) != expected_pre_shape
            ):
                issue["pre_shape"] = (
                    None if not torch.is_tensor(pre) else list(pre.shape)
                )
                issue["expected_pre_shape"] = list(expected_pre_shape)
                invalid = True
        if invalid:
            call_errors.append(issue)
    if call_errors:
        errors["expected_batch_tokens"] = [B, T]
        errors["calls"] = call_errors
    return errors


def enabled():
    return DEPTH != 1


def describe():
    return (f"depth={DEPTH} adapt={int(ADAPT)} rollback={ROLLBACK} "
            f"ngram={MIN_N}..{MAX_N} recur_match={int(_FORCE_CPU)}"
            + (" FUZZ" if FUZZ else ""))


# --- capture ------------------------------------------------------------------
class _Rec:
    __slots__ = ("fn", "kw", "conv", "kernel_calls", "token_exact")

    def __init__(self):
        self.fn = None
        self.kw = None
        self.conv = []      # [(x, pre_cache)] in call order: q, k, v
        self.kernel_calls = 0
        # True when the pass ran the recurrence one token at a time; the replay
        # has to reproduce that or it rebuilds a state the pass never had.
        self.token_exact = False


def _freeze_capture(value):
    """Own replay operands at the transaction boundary.

    A shallow reference is not a replay record: the verifier may retain a view
    whose owner is reused or modified later in the layer.  Replay runs after
    the complete wide pass, so every tensor it depends on must be independent
    of subsequent computation.
    """
    if torch.is_tensor(value):
        return value.detach().clone()
    return value


def arm(expected_layers=None):
    """Start recording KDA recurrence inputs. Stays armed after the forward pass
    returns, because `rollback_replay` reads the records; the caller must
    `release()` in a finally.

    ``expected_layers`` is optional for compatibility. When supplied it becomes
    the default strict layer set used by :func:`audit_capture`.
    """
    global _CAP, _CAP_EXPECTED
    if _CAP is not None:
        raise RuntimeError("spec_decode capture is already armed")
    normalized = _normalize_expected_layers(expected_layers, "capture-arm")
    _CAP = {}
    _CAP_EXPECTED = normalized


def release():
    """Drop the captured tensors. They pin ~0.6 GB at T=5: the 69 pre-pass
    recurrent states (6.3 MB each) plus ~340 KB x T of per-layer inputs."""
    global _CAP, _CAP_EXPECTED
    _CAP = None
    _CAP_EXPECTED = None


def audit_capture(
    expected_layers=None,
    phase="capture",
    expected_token_count=None,
):
    """Return machine-readable telemetry for the currently armed capture.

    Passing ``expected_layers`` overrides the set supplied to :func:`arm`.
    Strict callers receive complete layer, call-count, token-count, shape, and
    short-convolution evidence or a :class:`CaptureAuditError` carrying it.
    """
    if _CAP is None:
        raise RuntimeError("spec_decode capture is not armed")
    expected = (_CAP_EXPECTED if expected_layers is None else
                _normalize_expected_layers(expected_layers, phase))
    expected_token_count = (
        None if expected_token_count is None else int(expected_token_count)
    )
    if expected_token_count is not None and expected_token_count <= 0:
        raise ValueError("expected capture token count must be positive")
    captured = sorted(_CAP)
    expected_set = set(expected) if expected is not None else set(captured)
    captured_set = set(captured)
    recurrence_calls_by_layer = {
        int(layer): int(rec.kernel_calls) for layer, rec in sorted(_CAP.items())
    }
    short_conv_calls_by_layer = {
        int(layer): len(rec.conv) for layer, rec in sorted(_CAP.items())
    }
    token_count_by_layer = {
        int(layer): int(rec.kw["q"].shape[1])
        for layer, rec in sorted(_CAP.items())
        if rec.kw is not None
        and torch.is_tensor(rec.kw.get("q"))
        and rec.kw["q"].ndim >= 2
    }
    token_counts = set(token_count_by_layer.values())
    shape_errors = {
        int(layer): errors
        for layer, rec in sorted(_CAP.items())
        if (errors := _recurrence_shape_errors(rec))
    }
    conv_errors = {
        int(layer): errors
        for layer, rec in sorted(_CAP.items())
        if (errors := _conv_capture_errors(rec))
    }
    telemetry = {
        "phase": str(phase),
        "armed": True,
        "expected_layers": (sorted(expected) if expected is not None else None),
        "captured_layers": captured,
        "missing_layers": sorted(expected_set - captured_set),
        "unexpected_layers": sorted(captured_set - expected_set),
        "missing_recurrence_layers": [
            layer for layer, calls in recurrence_calls_by_layer.items()
            if calls == 0
        ],
        "duplicate_layers": [
            layer for layer, calls in recurrence_calls_by_layer.items()
            if calls > 1
        ],
        "recurrence_calls_by_layer": recurrence_calls_by_layer,
        "shape_error_layers": sorted(shape_errors),
        "shape_errors": shape_errors,
        "conv_error_layers": sorted(conv_errors),
        "conv_errors": conv_errors,
        "short_conv_calls_by_layer": short_conv_calls_by_layer,
        "token_count_by_layer": token_count_by_layer,
        "expected_token_count": expected_token_count,
        "token_count": (next(iter(token_counts))
                        if len(token_counts) == 1 else None),
        "recurrence_calls": sum(recurrence_calls_by_layer.values()),
        "short_conv_calls": sum(len(rec.conv) for rec in _CAP.values()),
    }
    telemetry["complete"] = not (
        telemetry["missing_layers"]
        or telemetry["unexpected_layers"]
        or telemetry["missing_recurrence_layers"]
        or telemetry["duplicate_layers"]
        or telemetry["shape_error_layers"]
        or telemetry["conv_error_layers"]
        or len(token_counts) != 1
        or (
            expected_token_count is not None
            and telemetry["token_count"] != expected_token_count
        )
    )
    if telemetry["missing_layers"]:
        missing = ", ".join(map(str, telemetry["missing_layers"]))
        raise CaptureAuditError(
            f"{phase}: missing expected KDA layers: {missing}", telemetry)
    if telemetry["unexpected_layers"]:
        unexpected = ", ".join(map(str, telemetry["unexpected_layers"]))
        raise CaptureAuditError(
            f"{phase}: unexpected KDA layers: {unexpected}", telemetry)
    if telemetry["missing_recurrence_layers"]:
        missing = ", ".join(
            map(str, telemetry["missing_recurrence_layers"])
        )
        raise CaptureAuditError(
            f"{phase}: missing KDA recurrence capture: {missing}", telemetry)
    if telemetry["duplicate_layers"]:
        duplicate = ", ".join(map(str, telemetry["duplicate_layers"]))
        raise CaptureAuditError(
            f"{phase}: duplicate KDA layer capture: {duplicate}", telemetry)
    if telemetry["shape_error_layers"]:
        layers = ", ".join(map(str, telemetry["shape_error_layers"]))
        raise CaptureAuditError(
            f"{phase}: layer {layers} recurrence shapes disagree", telemetry)
    if telemetry["conv_error_layers"]:
        layers = ", ".join(map(str, telemetry["conv_error_layers"]))
        raise CaptureAuditError(
            f"{phase}: layer {layers} short-conv capture invalid", telemetry)
    if len(token_counts) != 1:
        raise CaptureAuditError(
            f"{phase}: captured token counts disagree", telemetry)
    if (
        expected_token_count is not None
        and telemetry["token_count"] != expected_token_count
    ):
        raise CaptureAuditError(
            f"{phase}: expected {expected_token_count} tokens, captured "
            f"{telemetry['token_count']}",
            telemetry,
        )
    return telemetry


def install(ml, layer_idx_fn, conv_kernel_size=4, compiled=False):
    """Wrap the three fla entry points KDA state flows through.

    Nothing here changes behaviour while capture is disarmed (`_CAP is None`),
    which is always the case at K3_SPEC_DEPTH=1 and during prefill.
    """
    global _FORCE_CPU, _CONV_W, _layer_idx, ROLLBACK
    _layer_idx = layer_idx_fn
    _CONV_W = conv_kernel_size

    try:
        import fla.ops.kda as _kda_ops
        _FORCE_CPU = RECUR_MATCH and getattr(_kda_ops, "RECUR", "mps") == "cpu"
    except Exception:
        _FORCE_CPU = False

    if compiled and ROLLBACK == "replay":
        # Under K3_COMPILE the KDA body is traced by dynamo; a Python-side
        # append of intermediate tensors would be baked into the graph or break
        # it. `rerun` needs no capture at all, so degrade to that.
        print("[spec] K3_COMPILE is on -> K3_SPEC_ROLLBACK=rerun "
              "(capture cannot be traced)", flush=True)
        ROLLBACK = "rerun"

    def _wrap_kernel(orig):
        def kernel(*a, **kw):
            if _CAP is None:               # capture disarmed
                # The trace has to survive a disarmed capture: the oracle's
                # T=1 control passes run with capture released.
                if TRACE_LAYER is not None and not a and _layer_idx() == TRACE_LAYER:
                    out = orig(*a, **kw)
                    for name in ("q", "k", "v", "g", "beta", "initial_state"):
                        _trace_digest("kda.in." + name, kw.get(name))
                    _trace_digest("kda.out.o", out[0])
                    _trace_digest("kda.out.state_final", out[1])
                    return out
                return orig(*a, **kw)      # -> byte-for-byte the shipped path
            if a:
                # A positional call would leave nothing to replay from and the
                # rollback would silently keep an over-advanced state. The
                # modeling code calls these keyword-only; fail loudly if not.
                raise RuntimeError("spec_decode: KDA kernel called positionally "
                                   "during a speculative pass; cannot capture")
            li = _layer_idx()
            rec = _CAP.setdefault(li, _Rec())
            rec.kernel_calls += 1
            rec.fn = orig
            rec.kw = {
                name: _freeze_capture(value) for name, value in kw.items()
            }
            split = (
                row_exact_t.shortconv_split_active()
                and torch.is_tensor(kw.get("q"))
                and int(kw["q"].shape[1]) > 1
            )
            rec.token_exact = split
            out = _kda_token_exact(orig, kw) if split else _run(orig, kw)
            if TRACE_LAYER is not None and li == TRACE_LAYER:
                for name in ("q", "k", "v", "g", "beta", "initial_state"):
                    _trace_digest("kda.in." + name, kw.get(name))
                _trace_digest("kda.out.o", out[0])
                # The recurrent state is what `cache.first_mismatch` compares,
                # and nothing traced it until now.
                _trace_digest("kda.out.state_final", out[1])
            return out
        return kernel

    ml.chunk_kda = _wrap_kernel(ml.chunk_kda)
    ml.fused_recurrent_kda = _wrap_kernel(ml.fused_recurrent_kda)

    _orig_sc = ml.ShortConvolution.forward

    def sc_forward(self, *a, **kw):
        x = kw.get("x", a[0] if a else None)
        pre = kw.get("cache", a[3] if len(a) > 3 else None)
        if _CAP is not None:
            rec = _CAP.setdefault(_layer_idx(), _Rec())
            rec.conv.append((_freeze_capture(x), _freeze_capture(pre)))
        li = _layer_idx()
        if row_exact_t.shortconv_split_active():
            split = _sc_forward_token_exact(_orig_sc, self, x, pre, a, kw)
            if split is not None:
                if TRACE_LAYER is not None and li == TRACE_LAYER:
                    _trace_digest("shortconv.in", x)
                    _trace_digest("shortconv.out", split[0])
                return split
        out = _orig_sc(self, *a, **kw)
        if TRACE_LAYER is not None and li == TRACE_LAYER:
            _trace_digest("shortconv.in", x)
            _trace_digest("shortconv.out", out[0])
        return out

    ml.ShortConvolution.forward = sc_forward


def _kda_token_exact(orig, kw):
    """Run the recurrence one token position at a time, chaining the state.

    `_kda_core` is a sequential loop, but the per-position transforms it applies
    first -- the q/k l2 normalisation above all -- reduce over tensors whose
    outer shape carries T.  Position 0's output already matched the T=1 control
    once the layer's own normalisations were split; the committed state also
    depends on positions 1..T-1, which is where this closes the remaining gap.

    Mathematically identical by construction: the same kernel, the same order,
    the same initial state, only the launch shape pinned to T=1.
    """
    tokens = int(kw["q"].shape[1])
    state = kw.get("initial_state")
    outputs = []
    for t in range(tokens):
        step = dict(kw)
        for name in ("q", "k", "v", "g", "beta"):
            value = kw.get(name)
            if torch.is_tensor(value):
                step[name] = value[:, t:t + 1].contiguous()
        step["initial_state"] = state
        step["output_final_state"] = True
        out, state = orig(**step)
        outputs.append(out)
    row_exact_t.note_kda_split(tokens)
    return torch.cat(outputs, dim=1), state


def _sc_forward_token_exact(orig, module, x, pre, a, kw):
    """Run one wide ShortConvolution call as T rolling one-token calls.

    ``(windows * weight).sum(-1)`` reduces an unfold view whose outer shape
    carries T, and a GB10 probe measured position 0 differing from the native
    T=1 call by up to 9.54e-7 at widths 2 and 3.  Feeding one token at a time
    reproduces the T=1 shape exactly, and it also lands on the ``mulsum``
    branch by construction, since that branch's own width gate is ``T <= 1``.

    The capture above already recorded this as a single convolution, so the
    ``len(rec.conv) == 3`` contract in ``audit_capture`` still holds.

    Returns ``None`` when the call does not match the decode-time contract, so
    the caller falls back to the original one-shot path rather than guessing.
    """
    if not torch.is_tensor(x) or not torch.is_tensor(pre) or x.ndim != 3:
        return None
    tokens = int(x.shape[1])
    if tokens <= 1:
        return None
    residual = kw.get("residual", a[1] if len(a) > 1 else None)
    mask = kw.get("mask", a[2] if len(a) > 2 else None)
    cu_seqlens = kw.get("cu_seqlens", a[5] if len(a) > 5 else None)
    if residual is not None or mask is not None or cu_seqlens is not None:
        return None
    want_final = bool(kw.get("output_final_state",
                            a[4] if len(a) > 4 else False))
    extra = {k: v for k, v in kw.items()
             if k not in ("x", "residual", "mask", "cache",
                          "output_final_state", "cu_seqlens")}
    state = pre
    outputs = []
    for t in range(tokens):
        y, state = orig(
            module,
            x=x[:, t:t + 1].contiguous(),
            residual=None,
            mask=None,
            cache=state,
            output_final_state=True,
            cu_seqlens=None,
            **extra,
        )
        outputs.append(y)
    row_exact_t.note_shortconv_split(tokens)
    return torch.cat(outputs, dim=1), (state if want_final else None)


def _run(fn, kw):
    """Call an fla KDA kernel, keeping the T<=4 CPU branch's arithmetic when the
    batch is too long to trigger it (see NUMERICS PARITY).

    Only ever reached with capture armed, i.e. inside a speculative verify pass
    or its replay -- prefill and K3_SPEC_DEPTH=1 decode never come through here.
    """
    q = kw.get("q")
    if not (_FORCE_CPU and torch.is_tensor(q) and q.device.type == "mps"):
        return fn(**kw)
    # Route to CPU for EVERY T, not just T>4: the verify pass and its replay
    # must land on one arithmetic path, and hard-coding the shim's own "<= 4"
    # threshold here would silently break if that threshold ever moved.
    dev, vdt = q.device, kw["v"].dtype
    ckw = {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in kw.items()}
    o, S = fn(**ckw)
    # the shim's own CPU branch returns o on the original device and leaves the
    # recurrent state CPU-resident; match both.
    return o.to(dev, vdt), S


# --- rollback -----------------------------------------------------------------
def snapshot_mla(cache, NL, expected_mla_layers=None, phase="snapshot"):
    """Snapshot MLA lengths, optionally requiring an exact MLA layer set."""
    if expected_mla_layers is None:
        return {i: cache.key_cache[i].shape[2] for i in range(NL)
                if cache.key_cache[i] is not None}
    expected = tuple(int(layer) for layer in expected_mla_layers)
    expected_set = set(expected)
    inventory_size = max(NL, len(cache.key_cache), len(cache.value_cache))
    present = {
        layer for layer in range(inventory_size)
        if (
            (layer < len(cache.key_cache) and cache.key_cache[layer] is not None)
            or (
                layer < len(cache.value_cache)
                and cache.value_cache[layer] is not None
            )
        )
    }
    unexpected = sorted(present - expected_set)
    if unexpected:
        telemetry = {
            "phase": str(phase),
            "complete": False,
            "expected_mla_layers": sorted(expected),
            "missing_mla_layers": [],
            "unexpected_mla_layers": unexpected,
        }
        layers = ", ".join(map(str, unexpected))
        raise CaptureAuditError(
            f"{phase}: unexpected MLA cache layers: {layers}", telemetry
        )
    missing = []
    for layer in sorted(expected_set):
        key = cache.key_cache[layer] if layer < len(cache.key_cache) else None
        value = (
            cache.value_cache[layer]
            if layer < len(cache.value_cache) else None
        )
        if key is None or value is None:
            missing.append(layer)
    if missing:
        telemetry = {
            "phase": str(phase),
            "complete": False,
            "expected_mla_layers": sorted(expected),
            "missing_mla_layers": missing,
        }
        layers = ", ".join(map(str, missing))
        raise CaptureAuditError(
            f"{phase}: missing MLA cache layers: {layers}", telemetry
        )
    shape_errors = {}
    for layer in sorted(expected_set):
        key = cache.key_cache[layer]
        value = cache.value_cache[layer]
        errors = {}
        if not torch.is_tensor(key) or key.ndim != 4:
            errors["key"] = (
                None if not torch.is_tensor(key) else list(key.shape)
            )
        if not torch.is_tensor(value) or value.ndim != 4:
            errors["value"] = (
                None if not torch.is_tensor(value) else list(value.shape)
            )
        if (
            not errors
            and tuple(key.shape[:3]) != tuple(value.shape[:3])
        ):
            errors["key"] = list(key.shape)
            errors["value"] = list(value.shape)
        if errors:
            shape_errors[layer] = errors
    if shape_errors:
        bad_layers = sorted(shape_errors)
        telemetry = {
            "phase": str(phase),
            "complete": False,
            "expected_mla_layers": sorted(expected),
            "missing_mla_layers": [],
            "unexpected_mla_layers": [],
            "mla_shape_error_layers": bad_layers,
            "mla_shape_errors": shape_errors,
        }
        layers = ", ".join(map(str, bad_layers))
        raise CaptureAuditError(
            f"{phase}: MLA cache shape mismatch at layers: {layers}",
            telemetry,
        )
    return {
        layer: int(cache.key_cache[layer].shape[2])
        for layer in sorted(expected_set)
    }


def audit_cache(
    cache,
    mla_len,
    keep,
    expected_mla_layers=None,
    expected_kda_layers=None,
    phase="cache",
    *,
    expected_layers=None,
):
    """Audit speculative cache structure at ``base MLA length + keep``.

    This standalone API covers verify, replay, and rerun boundaries. Supplying
    Separate MLA and KDA expected sets prevent a missing MLA layer from
    disappearing from the length snapshot. ``expected_layers`` remains a
    compatibility alias for the old KDA-only keyword.
    """
    if expected_layers is not None:
        if expected_kda_layers is not None:
            raise TypeError(
                "pass expected_kda_layers, not both expected_layers and "
                "expected_kda_layers"
            )
        expected_kda_layers = expected_layers
    expected_kda = _normalize_expected_layers(expected_kda_layers, phase)
    expected_mla = (
        None if expected_mla_layers is None
        else tuple(int(layer) for layer in expected_mla_layers)
    )
    keep = int(keep)
    if keep < 0:
        raise ValueError("spec_decode cache audit keep must be non-negative")
    mla_lengths = {}
    key_cache = getattr(cache, "key_cache", ()) or ()
    value_cache = getattr(cache, "value_cache", ()) or ()

    def cache_slot(items, layer):
        try:
            return items[layer]
        except (IndexError, KeyError, TypeError):
            return None

    present_key_layers = {
        layer for layer in range(len(key_cache))
        if cache_slot(key_cache, layer) is not None
    }
    present_value_layers = {
        layer for layer in range(len(value_cache))
        if cache_slot(value_cache, layer) is not None
    }
    mla_len = dict(mla_len)
    expected_mla_set = (
        set(expected_mla)
        if expected_mla is not None else set(mla_len)
    )
    missing_mla_snapshot_layers = sorted(expected_mla_set - set(mla_len))
    unexpected_mla_snapshot_layers = sorted(set(mla_len) - expected_mla_set)
    missing_mla_layers = sorted(
        expected_mla_set - (present_key_layers & present_value_layers)
    )
    unexpected_mla_layers = sorted(
        (present_key_layers | present_value_layers) - expected_mla_set
    ) if expected_mla is not None else []
    length_error_layers = []
    mla_shape_errors = {}
    for layer, base in sorted(mla_len.items()):
        try:
            key = key_cache[layer]
        except (AttributeError, IndexError, KeyError, TypeError):
            key = None
        try:
            value = value_cache[layer]
        except (AttributeError, IndexError, KeyError, TypeError):
            value = None
        shape_errors = {}
        key_valid = torch.is_tensor(key) and key.ndim == 4
        value_valid = torch.is_tensor(value) and value.ndim == 4
        if not key_valid:
            shape_errors["key"] = (
                None if not torch.is_tensor(key) else list(key.shape)
            )
        if not value_valid:
            shape_errors["value"] = (
                None if not torch.is_tensor(value) else list(value.shape)
            )
        if (
            key_valid
            and value_valid
            and tuple(key.shape[:2]) != tuple(value.shape[:2])
        ):
            shape_errors["value"] = list(value.shape)
            shape_errors["expected_batch_heads"] = list(key.shape[:2])
        if shape_errors:
            mla_shape_errors[int(layer)] = shape_errors
        key_length = (
            int(key.shape[2]) if key_valid else None
        )
        value_length = (
            int(value.shape[2]) if value_valid else None
        )
        expected_length = int(base) + keep
        mla_lengths[int(layer)] = {
            "base": int(base),
            "expected": expected_length,
            "key": key_length,
            "value": value_length,
        }
        if (
            not shape_errors
            and (
                key_length != expected_length
                or value_length != expected_length
            )
        ):
            length_error_layers.append(int(layer))

    recurrent_states = getattr(cache, "recurrent_states", ()) or ()
    conv_states = getattr(cache, "conv_states", ()) or ()
    kda_state_layers = [
        index for index, state in enumerate(recurrent_states)
        if state is not None
    ]
    kda_conv_layers = [
        index for index, state in enumerate(conv_states)
        if state is not None
    ]
    expected_set = (
        set(expected_kda)
        if expected_kda is not None else set(kda_state_layers)
    )
    state_set, conv_set = set(kda_state_layers), set(kda_conv_layers)
    missing_state_layers = sorted(expected_set - state_set)
    missing_conv_layers = sorted(expected_set - conv_set)
    unexpected_state_layers = sorted(state_set - expected_set)
    unexpected_conv_layers = sorted(conv_set - expected_set)
    missing_layers = sorted(set(missing_state_layers) | set(missing_conv_layers))
    unexpected_layers = sorted(
        set(unexpected_state_layers) | set(unexpected_conv_layers)
    )
    cache_shape_errors = {}
    for layer in sorted(expected_set & state_set & conv_set):
        errors = {}
        recurrent = recurrent_states[layer]
        expected_conv_shapes = None
        if not torch.is_tensor(recurrent) or recurrent.ndim != 4:
            errors["recurrent"] = (
                None if not torch.is_tensor(recurrent)
                else list(recurrent.shape)
            )
        else:
            batch, heads, key_dim, value_dim = map(int, recurrent.shape)
            expected_conv_shapes = (
                (batch, heads * key_dim, _CONV_W),
                (batch, heads * key_dim, _CONV_W),
                (batch, heads * value_dim, _CONV_W),
            )
        conv = conv_states[layer]
        bad_conv = []
        bad_conv_indices = []
        if not isinstance(conv, (tuple, list)) or len(conv) != 3:
            errors["conv_count"] = (
                None if not isinstance(conv, (tuple, list)) else len(conv)
            )
        else:
            for index, state in enumerate(conv):
                expected_shape = (
                    expected_conv_shapes[index]
                    if expected_conv_shapes is not None else None
                )
                if (
                    not torch.is_tensor(state)
                    or state.ndim != 3
                    or (
                        expected_shape is not None
                        and tuple(state.shape) != expected_shape
                    )
                    or (
                        expected_shape is None
                        and state.shape[-1] != _CONV_W
                    )
                ):
                    bad_conv_indices.append(index)
                    bad_conv.append(
                        None if not torch.is_tensor(state) else list(state.shape)
                    )
            if bad_conv:
                errors["conv"] = bad_conv
                errors["conv_indices"] = bad_conv_indices
                if expected_conv_shapes is not None:
                    errors["expected_conv"] = [
                        list(shape) for shape in expected_conv_shapes
                    ]
        if errors:
            cache_shape_errors[int(layer)] = errors
    shape_error_layers = sorted(cache_shape_errors)
    complete = not (
        mla_shape_errors
        or length_error_layers
        or missing_mla_layers
        or unexpected_mla_layers
        or missing_mla_snapshot_layers
        or unexpected_mla_snapshot_layers
        or missing_layers
        or unexpected_layers
        or shape_error_layers
    )
    telemetry = {
        "phase": str(phase),
        "complete": complete,
        "expected_keep": keep,
        "expected_mla_layers": (
            sorted(expected_mla) if expected_mla is not None else None
        ),
        "missing_mla_layers": missing_mla_layers,
        "unexpected_mla_layers": unexpected_mla_layers,
        "missing_mla_snapshot_layers": missing_mla_snapshot_layers,
        "unexpected_mla_snapshot_layers": unexpected_mla_snapshot_layers,
        "expected_kda_layers": (
            sorted(expected_kda) if expected_kda is not None else None
        ),
        "expected_layers": (
            sorted(expected_kda) if expected_kda is not None else None
        ),
        "missing_layers": missing_layers,
        "unexpected_layers": unexpected_layers,
        "missing_state_layers": missing_state_layers,
        "missing_conv_layers": missing_conv_layers,
        "unexpected_state_layers": unexpected_state_layers,
        "unexpected_conv_layers": unexpected_conv_layers,
        "mla_shape_error_layers": sorted(mla_shape_errors),
        "mla_shape_errors": mla_shape_errors,
        "length_error_layers": length_error_layers,
        "shape_error_layers": shape_error_layers,
        "cache_shape_errors": cache_shape_errors,
        "mla_lengths": mla_lengths,
        "kda_state_layers": kda_state_layers,
        "kda_conv_layers": kda_conv_layers,
    }
    if missing_mla_layers:
        layers = ", ".join(map(str, missing_mla_layers))
        raise CaptureAuditError(
            f"{phase}: missing MLA cache layers: {layers}", telemetry
        )
    if unexpected_mla_layers:
        layers = ", ".join(map(str, unexpected_mla_layers))
        raise CaptureAuditError(
            f"{phase}: unexpected MLA cache layers: {layers}", telemetry
        )
    if missing_mla_snapshot_layers:
        layers = ", ".join(map(str, missing_mla_snapshot_layers))
        raise CaptureAuditError(
            f"{phase}: missing MLA snapshot lengths: {layers}", telemetry
        )
    if unexpected_mla_snapshot_layers:
        layers = ", ".join(map(str, unexpected_mla_snapshot_layers))
        raise CaptureAuditError(
            f"{phase}: unexpected MLA snapshot lengths: {layers}", telemetry
        )
    if telemetry["mla_shape_error_layers"]:
        layers = ", ".join(map(str, telemetry["mla_shape_error_layers"]))
        raise CaptureAuditError(
            f"{phase}: MLA cache shape mismatch at layers: {layers}",
            telemetry,
        )
    if length_error_layers:
        layers = ", ".join(map(str, length_error_layers))
        raise CaptureAuditError(
            f"{phase}: MLA cache length mismatch at layers: {layers}",
            telemetry,
        )
    if missing_layers:
        layers = ", ".join(map(str, missing_layers))
        raise CaptureAuditError(
            f"{phase}: missing KDA cache layers: {layers}", telemetry)
    if unexpected_layers:
        layers = ", ".join(map(str, unexpected_layers))
        raise CaptureAuditError(
            f"{phase}: unexpected KDA cache layers: {layers}", telemetry)
    if shape_error_layers:
        layers = ", ".join(map(str, shape_error_layers))
        raise CaptureAuditError(
            f"{phase}: KDA cache shape mismatch at layers: {layers}",
            telemetry,
        )
    return telemetry


def truncate_mla(cache, mla_len, keep):
    for i, L in mla_len.items():
        if hasattr(cache, "truncate_mla"):
            cache.truncate_mla(i, L + keep)
        else:
            cache.key_cache[i] = cache.key_cache[i][
                :, :, :L + keep].contiguous()
            cache.value_cache[i] = cache.value_cache[i][
                :, :, :L + keep].contiguous()


def _replay_layer(rec, keep):
    """State after `keep` positions of the captured pass. Returns (S, convs)."""
    kw = dict(rec.kw)
    for name in ("q", "k", "v", "g", "beta"):
        t = kw.get(name)
        if torch.is_tensor(t):
            kw[name] = t[:, :keep]
    kw["output_final_state"] = True
    if rec.token_exact and keep > 1:
        _, S = _kda_token_exact(rec.fn, kw)
    else:
        _, S = _run(rec.fn, kw)
    convs = []
    for x, pre in rec.conv:
        B, T, D = x.shape
        xt = x.transpose(1, 2).to(torch.float32)                 # [B, D, T]
        W = pre.shape[-1] if torch.is_tensor(pre) else _CONV_W
        base = pre.to(torch.float32) if torch.is_tensor(pre) \
            else xt.new_zeros(B, D, W)
        full = torch.cat([base, xt], dim=-1)                     # [B, D, W+T]
        convs.append(full[:, :, keep:keep + W].contiguous())
    return S, tuple(convs)


def rollback_replay(
    cache,
    keep,
    mla_len,
    expected_mla_layers=None,
    expected_kda_layers=None,
    *,
    expected_layers=None,
):
    """Leave `cache` exactly as if only the first `keep` positions of the
    captured pass had been fed.

    Supplying exact MLA/KDA sets enables fail-closed capture and cache audits
    before and after mutation. ``expected_layers`` is the legacy KDA alias.
    """
    if expected_layers is not None:
        if expected_kda_layers is not None:
            raise TypeError(
                "pass expected_kda_layers, not both expected_layers and "
                "expected_kda_layers"
            )
        expected_kda_layers = expected_layers
    strict_kda = (
        _CAP_EXPECTED if expected_kda_layers is None
        else _normalize_expected_layers(expected_kda_layers, "replay")
    )
    capture_telemetry = None
    before_telemetry = None
    keep = int(keep)
    if strict_kda is not None:
        capture_telemetry = audit_capture(
            expected_layers=strict_kda,
            phase="replay-capture",
        )
        captured_tokens = capture_telemetry["token_count"]
        if keep < 0 or keep > captured_tokens:
            telemetry = {
                "phase": "rollback-replay",
                "complete": False,
                "expected_layers": capture_telemetry["expected_layers"],
                "keep": keep,
                "captured_tokens": captured_tokens,
                "capture": capture_telemetry,
                "before": None,
                "after": None,
            }
            raise CaptureAuditError(
                "rollback-replay: keep must be between 0 and captured token "
                f"count {captured_tokens}, got {keep}",
                telemetry,
            )
        before_telemetry = audit_cache(
            cache,
            mla_len,
            captured_tokens,
            expected_mla_layers=expected_mla_layers,
            expected_kda_layers=strict_kda,
            phase="replay-before",
        )

    truncate_mla(cache, mla_len, keep)
    for li, rec in _CAP.items():
        if rec.fn is None:
            # Convs ran but the recurrence was not captured -> the state moved
            # and we cannot rebuild it. Never skip silently.
            assert not rec.conv, f"layer {li}: short-conv captured, recurrence not"
            continue
        assert len(rec.conv) == 3, (
            f"layer {li}: captured {len(rec.conv)} short-conv calls, expected "
            f"q/k/v — refusing to roll back a state I cannot rebuild")
        S, convs = _replay_layer(rec, keep)
        if TRACE_LAYER is not None and li == TRACE_LAYER:
            # Does the rebuilt state equal the one the pass itself computed?
            _trace_digest("replay.state_final", S)
        cache.recurrent_states[li] = S
        cache.conv_states[li] = convs
    STATS["replays"] += 1
    if strict_kda is None:
        return None
    after_telemetry = audit_cache(
        cache,
        mla_len,
        keep,
        expected_mla_layers=expected_mla_layers,
        expected_kda_layers=strict_kda,
        phase="replay-after",
    )
    return {
        "phase": "rollback-replay",
        "complete": True,
        "expected_layers": capture_telemetry["expected_layers"],
        "keep": keep,
        "captured_tokens": capture_telemetry["token_count"],
        "capture": capture_telemetry,
        "before": before_telemetry,
        "after": after_telemetry,
    }


# --- drafting -----------------------------------------------------------------
_fuzz_n = 0
_FUZZ_TOK = 96562          # arbitrary in-vocab id, only used by K3_SPEC_FUZZ


def draft(ctx, depth, lookup):
    """D speculative tokens; each extends the context the next lookup sees."""
    out = []
    cur = list(ctx)
    for _ in range(depth):
        t = lookup(cur, MAX_N, MIN_N)
        if t is None:
            break
        out.append(t)
        cur.append(t)
    if FUZZ and out:
        # Correctness harness: poison the draft from a rotating position so that
        # k cycles over 0..D-1 across passes and every partial-accept rollback
        # depth is exercised. A rejected draft may cost time but must NEVER
        # change a token, so a fuzzed run has to emit the reference sequence.
        global _fuzz_n
        j = _fuzz_n % len(out)
        _fuzz_n += 1
        out = out[:j] + [_FUZZ_TOK + i for i in range(len(out) - j)]
    return out


# --- adaptive depth -----------------------------------------------------------
_ema = None


def next_depth():
    """Effective draft length for the coming pass.

    A rejected draft position costs only compute (the spine read is already
    paid), so aim one position past what recent history justifies; a run of
    total misses drives this to 1 and it climbs back as soon as drafts land.
    """
    if not ADAPT or _ema is None:
        return DEPTH
    return max(1, min(DEPTH, int(math.ceil(_ema)) + 1))


def record(accepted, drafted, emitted):
    global _ema
    STATS["passes"] += 1
    STATS["drafted"] += drafted
    STATS["accepted"] += accepted
    STATS["emitted"] += emitted
    if drafted and accepted == drafted:
        STATS["full_accepts"] += 1
    if not drafted:
        STATS["nodraft"] += 1
    _ema = float(accepted) if _ema is None else 0.5 * _ema + 0.5 * accepted


def report():
    s = STATS
    if not s["passes"]:
        return ""
    rate = (s["accepted"] / s["drafted"]) if s["drafted"] else 0.0
    return (f"[spec] {describe()} | passes {s['passes']} "
            f"tokens {s['emitted']} ({s['emitted']/s['passes']:.2f}/pass) | "
            f"drafts {s['accepted']}/{s['drafted']} accepted ({rate*100:.0f}%) "
            f"| full {s['full_accepts']} nodraft {s['nodraft']} "
            f"replays {s['replays']} reruns {s['reruns']}")
