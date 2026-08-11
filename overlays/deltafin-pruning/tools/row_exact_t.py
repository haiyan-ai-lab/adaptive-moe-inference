"""Restore the T=1 reduction shape for dense projections inside one wide pass.

A speculative verification pass evaluates ``[pending, *drafts]`` in a single
forward with ``hidden`` shaped ``[1, T, H]``.  The mature decode path emits one
token at a time with ``[1, 1, H]``.  PyTorch selects a different CUDA GEMM
reduction plan for the two shapes, so the wide pass is not numerically equal to
T consecutive one-token passes even though it is mathematically the same
computation.

The frozen operator KAT on this GPU measured which operators are shape
sensitive: ``torch.nn.functional.linear`` projections and the MLA score/value
contraction differ, while RMSNorm, AttnRes, KDA recurrence and the MoE route
combine are bit exact.  The value audit then localised the first divergence of
an actual verifier transaction to physical layer 0, element ``[0, 0, 0]``, with
``max_abs`` about ``2.98e-8`` and ``kda.0.recurrent`` as the first divergent
cache tensor.  Layer 0 is a KDA layer whose recurrence is bit exact under
batching, so the recurrence is propagating already-divergent projection
outputs.  Later cache evidence moved the first mismatch to the KDA layer after
the first MLA block, so this module also restores MLA's sequential query/KV
reduction shape.

The split re-runs the op once per token position and concatenates, so each call
sees exactly the shape the T=1 path produces.  One model pass, one spine
materialization and one routed-expert union are preserved: only the reduction
shape changes, never the amount of weight traffic.
"""

from __future__ import annotations

import contextlib

_STATS = {
    "passes": 0,
    "tokens": 0,
    "linear_calls": 0,
    "linear_split_calls": 0,
    "linear_row_calls": 0,
    "linear_routed_expert_calls": 0,
    "linear_unmatched_calls": 0,
    "linear_unmatched_shapes": {},
    "kda_recurrent_calls": 0,
    "shortconv_split_calls": 0,
    "shortconv_row_calls": 0,
    "linear_split_shapes": {},
    "norm_split_calls": 0,
    "norm_row_calls": 0,
    "norm_unmatched_calls": 0,
    "norm_unmatched_shapes": {},
    "kda_split_calls": 0,
    "kda_row_calls": 0,
    "attn_res_split_calls": 0,
    "attn_res_row_calls": 0,
    "attn_res_unmatched_calls": 0,
    "attn_res_unmatched_shapes": {},
    "mla_attention_split_calls": 0,
    "mla_attention_row_calls": 0,
    "mla_attention_unmatched_calls": 0,
    "mla_attention_unmatched_shapes": {},
}


_ROUTED_DEPTH = 0
_SPLIT_ACTIVE = False
_TRACE_LIMIT = 0
_TRACE_TOKENS = 1
_TRACE_BOUNDARIES = False
_LINEAR_TRACED = 0
_LINEAR_TRACE = []


def trace_linear(limit, tokens=1):
    """Record operand digests for the first `limit` projections of a pass.

    Layer 0 is bitwise exact from the second decode step onward, so the first
    step is injecting the error somewhere upstream of the first convolution.
    This names whether the projection's input or its weight is what differs.
    """
    global _TRACE_LIMIT, _LINEAR_TRACED, _TRACE_TOKENS
    _TRACE_LIMIT = int(limit)
    _TRACE_TOKENS = max(1, int(tokens))
    _LINEAR_TRACED = 0
    _LINEAR_TRACE.clear()


def note_digest(name, tensor):
    """Record one digest per token position, for non-linear operands."""
    if _TRACE_LIMIT or _TRACE_BOUNDARIES:
        _LINEAR_TRACE.append((name, _row_digests(tensor)))


def _row_digests(tensor):
    if tensor.ndim >= 3 and int(tensor.shape[1]) == _TRACE_TOKENS:
        return [
            _digest(tensor[:, t:t + 1].contiguous())
            for t in range(_TRACE_TOKENS)
        ]
    if tensor.ndim >= 2 and int(tensor.shape[0]) == _TRACE_TOKENS:
        # Flattened [B*T, ...], the layout most intermediates carry.  Digesting
        # it whole would compare all T positions against a control's one and
        # report a divergence that is only a shape mismatch.
        return [
            _digest(tensor[t:t + 1].contiguous())
            for t in range(_TRACE_TOKENS)
        ]
    return [_digest(tensor.contiguous())]


@contextlib.contextmanager
def boundary_trace_scope(layer_module, enabled):
    """Digest the input and output of every submodule of one decoder layer.

    A module hook fires once per logical call whether or not the operand
    splits are active, so the wide pass and the T=1 controls record the same
    names in the same order -- which is what lets the comparator pair them.
    The `trace_linear` quota it replaces was always spent on layer 0's first
    three projections, leaving the whole tail of the layer uncompared.
    """
    global _TRACE_BOUNDARIES
    if not enabled or layer_module is None:
        yield
        return
    handles = []

    def hook_for(name):
        def hook(_module, inputs, output):
            if inputs:
                _note_operand(f"{name}.in", inputs[0])
            _note_operand(f"{name}.out", output)
        return hook

    for name, module in layer_module.named_modules():
        if not name:
            continue
        handles.append(module.register_forward_hook(hook_for(name)))
    previous = _TRACE_BOUNDARIES
    _TRACE_BOUNDARIES = True
    try:
        yield
    finally:
        _TRACE_BOUNDARIES = previous
        for handle in handles:
            handle.remove()


def _note_operand(name, value):
    """Digest whatever a module handed us, skipping non-tensors."""
    if hasattr(value, "ndim") and hasattr(value, "detach"):
        note_digest(name, value)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _note_operand(f"{name}[{index}]", item)


def linear_trace_take():
    global _LINEAR_TRACED
    rows = list(_LINEAR_TRACE)
    _LINEAR_TRACE.clear()
    _LINEAR_TRACED = 0
    return rows


@contextlib.contextmanager
def norm_exact_scope(torch_module, modeling_module, tokens, enabled):
    """Run KimiRMSNorm one token position at a time for one wide pass.

    The layer-0 operand trace caught it directly: with the same input tensor and
    the same weight, `norm.out` differed between a T=3 wide pass and the T=1
    control, while a T=4 pass matched -- the same "differs at 2 and 3, exact at
    4 and 8" signature the ShortConvolution reduction showed.  The reduction is
    per row, so splitting cannot change the mathematics; it only pins the launch
    shape to the one the mature decode path produces.

    A standalone probe of this module reported EXACT at every width, which is a
    false negative: it called one warm module repeatedly instead of reproducing
    a pass's first call at that shape.  Trust the in-run trace.
    """
    tokens = int(tokens)
    if not enabled or tokens <= 1:
        yield
        return
    original = modeling_module.KimiRMSNorm.forward

    def row_forward(self, hidden_states):
        # Two layouts reach a normalisation, exactly as they do F.linear: the
        # [1, T, H] the decoder layer holds, and the [B*T, ...] the block
        # residual path flattens to before the MoE block.
        if hidden_states.ndim == 3 and int(hidden_states.shape[1]) == tokens:
            axis = 1
            parts = [
                hidden_states[:, t:t + 1].contiguous() for t in range(tokens)
            ]
        elif hidden_states.ndim >= 2 and int(hidden_states.shape[0]) == tokens:
            axis = 0
            parts = [
                hidden_states[t:t + 1].contiguous() for t in range(tokens)
            ]
        else:
            _STATS["norm_unmatched_calls"] += 1
            key = "%s" % (tuple(int(d) for d in hidden_states.shape),)
            histogram = _STATS["norm_unmatched_shapes"]
            histogram[key] = histogram.get(key, 0) + 1
            return original(self, hidden_states)
        _STATS["norm_split_calls"] += 1
        _STATS["norm_row_calls"] += tokens
        return torch_module.cat(
            [original(self, part) for part in parts], dim=axis
        )

    gated = modeling_module.FusedRMSNormGated
    original_gated = gated.forward

    def row_gated_forward(self, x, g):
        # The KDA output norm is a different class from KimiRMSNorm and was the
        # one normalisation the first split missed: layer 0's own operands all
        # matched while its output hidden still differed.
        if x.ndim >= 3 and int(x.shape[1]) == tokens:
            _STATS["norm_split_calls"] += 1
            _STATS["norm_row_calls"] += tokens
            return torch_module.cat(
                [
                    original_gated(
                        self,
                        x[:, t:t + 1].contiguous(),
                        g[:, t:t + 1].contiguous(),
                    )
                    for t in range(tokens)
                ],
                dim=1,
            )
        _STATS["norm_unmatched_calls"] += 1
        key = "gated%s" % (tuple(int(d) for d in x.shape),)
        histogram = _STATS["norm_unmatched_shapes"]
        histogram[key] = histogram.get(key, 0) + 1
        return original_gated(self, x, g)

    modeling_module.KimiRMSNorm.forward = row_forward
    gated.forward = row_gated_forward
    try:
        yield
    finally:
        modeling_module.KimiRMSNorm.forward = original
        gated.forward = original_gated


@contextlib.contextmanager
def norm_trace_scope(modeling_module, enabled, limit=1):
    """Record the output of the first `limit` KimiRMSNorm calls of a pass.

    Layer 0's ``input_layernorm`` is the first normalisation a pass runs, so
    limit=1 captures exactly the tensor that sits between the embedding and the
    first projection -- the one interval the operand trace had not covered.
    """
    if not enabled:
        yield
        return
    original = modeling_module.KimiRMSNorm.forward
    seen = [0]

    def traced_forward(self, hidden_states):
        out = original(self, hidden_states)
        if seen[0] < limit:
            seen[0] += 1
            note_digest("norm.in", hidden_states)
            note_digest("norm.out", out)
        return out

    modeling_module.KimiRMSNorm.forward = traced_forward
    try:
        yield
    finally:
        modeling_module.KimiRMSNorm.forward = original


def _digest(tensor):
    import hashlib
    return hashlib.sha256(
        tensor.detach().to("cpu").float().contiguous().numpy().tobytes()
    ).hexdigest()[:16]


def shortconv_split_active():
    """True while a token-exact wide pass is running.

    ShortConvolution reduces ``(windows * weight).sum(-1)`` over an unfold view
    whose outer shape carries T, and a GB10 probe measured that reduction
    differing from the T=1 call by up to 9.54e-7 at widths 2 and 3.  The split
    itself lives in ``spec_decode.sc_forward`` so the capture still records one
    call per convolution; this flag is what scopes it to the verification pass.
    """
    return _SPLIT_ACTIVE


def note_kda_split(rows):
    _STATS["kda_split_calls"] += 1
    _STATS["kda_row_calls"] += int(rows)


def note_shortconv_split(rows):
    _STATS["shortconv_split_calls"] += 1
    _STATS["shortconv_row_calls"] += int(rows)


@contextlib.contextmanager
def kda_recurrent_scope(modeling_module, enabled):
    """Run the wide pass on the same KDA kernel the mature T=1 path uses.

    ``modeling_kimi_linear`` picks the kernel by width::

        mode = 'fused_recurrent' if use_cache and q_len == 1 else self.mode

    with ``self.mode == "chunk"``.  A T>1 verification pass therefore runs
    ``chunk_kda`` -- the chunkwise-parallel algorithm -- while every committed
    T=1 decode step runs ``fused_recurrent_kda`` -- the sequential scan.  Those
    are two different algorithms, not two reduction orders of one algorithm, so
    the wide pass cannot reproduce the recurrent state it is meant to certify.

    Prefill is deliberately left on ``chunk_kda``: both arms prefill the same
    prompt the same way, and their shared starting state must stay identical.
    """
    if not enabled:
        yield
        return
    original = modeling_module.chunk_kda

    def _recurrent_instead_of_chunk(*args, **kwargs):
        if args:
            raise RuntimeError(
                "chunk_kda called positionally; the recurrent shim only "
                "supports the keyword call the modeling code uses"
            )
        # fused_recurrent_kda applies gate_lower_bound unconditionally and
        # takes no safe_gate flag, exactly as the T=1 call site invokes it.
        kwargs.pop("safe_gate", None)
        _STATS["kda_recurrent_calls"] += 1
        return modeling_module.fused_recurrent_kda(**kwargs)

    modeling_module.chunk_kda = _recurrent_instead_of_chunk
    try:
        yield
    finally:
        modeling_module.chunk_kda = original


@contextlib.contextmanager
def attn_res_exact_scope(torch_module, modeling_module, tokens, enabled):
    """Run K3 AttnRes aggregation one token row at a time.

    `_apply_attn_res` performs mean/sum/softmax/matmul reductions directly and
    therefore bypasses the linear and normalisation module scopes.  A trusted
    in-run trace showed `self_attn.out` matching while the immediately
    following `post_attention_layernorm.in` differed, isolating this function
    as the intervening boundary.
    """
    tokens = int(tokens)
    if not enabled or tokens <= 1:
        yield
        return
    original = modeling_module._apply_attn_res

    def row_apply(prefix_sum, block_residual, proj, norm):
        if (
            prefix_sum.ndim == 2
            and block_residual.ndim == 3
            and int(prefix_sum.shape[0]) == tokens
            and int(block_residual.shape[0]) == tokens
        ):
            outputs = [
                original(
                    prefix_sum[t:t + 1].contiguous(),
                    block_residual[t:t + 1].contiguous(),
                    proj,
                    norm,
                )
                for t in range(tokens)
            ]
            _STATS["attn_res_split_calls"] += 1
            _STATS["attn_res_row_calls"] += tokens
            return torch_module.cat(outputs, dim=0)
        _STATS["attn_res_unmatched_calls"] += 1
        key = "%s@%s" % (
            tuple(int(s) for s in prefix_sum.shape),
            tuple(int(s) for s in block_residual.shape),
        )
        histogram = _STATS["attn_res_unmatched_shapes"]
        histogram[key] = histogram.get(key, 0) + 1
        return original(prefix_sum, block_residual, proj, norm)

    modeling_module._apply_attn_res = row_apply
    try:
        yield
    finally:
        modeling_module._apply_attn_res = original


@contextlib.contextmanager
def mla_attention_exact_scope(torch_module, modeling_module, tokens, enabled):
    """Run each MLA query with the same KV extent as sequential T=1 decode.

    The wide verifier appends all T keys and values before attention, then
    masks future positions.  Sequential decode contracts query row ``t``
    against only ``past + t + 1`` keys and uses no causal mask for its
    one-token pass.  Restoring those shapes pins MLA to the mature path's
    actual reduction order while preserving one model pass.
    """
    tokens = int(tokens)
    if not enabled or tokens <= 1:
        yield
        return
    original = modeling_module.eager_attention_forward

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
        matched = (
            query.ndim == 4
            and key.ndim == 4
            and value.ndim == 4
            and int(query.shape[-2]) == tokens
            and int(key.shape[-2]) == int(value.shape[-2])
            and int(key.shape[-2]) >= tokens
            and attention_mask is not None
            and attention_mask.ndim == 4
            and int(attention_mask.shape[-2]) == tokens
            and int(attention_mask.shape[-1]) >= int(key.shape[-2])
        )
        if not matched:
            _STATS["mla_attention_unmatched_calls"] += 1
            query_shape = tuple(int(s) for s in getattr(query, "shape", ()))
            key_shape = tuple(int(s) for s in getattr(key, "shape", ()))
            mask_shape = (
                None if attention_mask is None
                else tuple(int(s) for s in attention_mask.shape)
            )
            label = "%s@%s@%s" % (query_shape, key_shape, mask_shape)
            histogram = _STATS["mla_attention_unmatched_shapes"]
            histogram[label] = histogram.get(label, 0) + 1
            return original(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling=scaling,
                dropout=dropout,
                **kwargs,
            )

        past = int(key.shape[-2]) - tokens
        outputs = []
        for token in range(tokens):
            stop = past + token + 1
            output, _ = original(
                module,
                query[:, :, token:token + 1, :].contiguous(),
                key[:, :, :stop, :].contiguous(),
                value[:, :, :stop, :].contiguous(),
                None,
                scaling=scaling,
                dropout=dropout,
                **kwargs,
            )
            outputs.append(output)
        _STATS["mla_attention_split_calls"] += 1
        _STATS["mla_attention_row_calls"] += tokens
        return torch_module.cat(outputs, dim=1), None

    modeling_module.eager_attention_forward = row_attention
    try:
        yield
    finally:
        modeling_module.eager_attention_forward = original


def status():
    """Return a copy of the counters, including the unmatched-shape histogram."""
    snapshot = dict(_STATS)
    for key, value in _STATS.items():
        if isinstance(value, dict):
            snapshot[key] = dict(value)
    return snapshot


def reset():
    for key, value in list(_STATS.items()):
        _STATS[key] = {} if isinstance(value, dict) else 0


@contextlib.contextmanager
def routed_expert_scope():
    """Suppress the split for routed-expert work.

    Gathered expert inputs are ``[n_e, H]`` with ``n_e`` up to T, so a shape
    test cannot separate them from a flattened ``[T, H]`` activation.  The
    routed path is excluded by scope instead: its CUDA kernel reduces each
    output element in a fixed order regardless of how many rows are launched,
    so it is already T-invariant, and splitting it would multiply kernel
    launches for no exactness gain.
    """
    global _ROUTED_DEPTH
    _ROUTED_DEPTH += 1
    try:
        yield
    finally:
        _ROUTED_DEPTH -= 1


def _record_unmatched(value, weight):
    _STATS["linear_unmatched_calls"] += 1
    key = "%s@%s" % (
        tuple(int(s) for s in value.shape),
        tuple(int(s) for s in weight.shape),
    )
    histogram = _STATS["linear_unmatched_shapes"]
    histogram[key] = histogram.get(key, 0) + 1


@contextlib.contextmanager
def token_exact_ops(torch_module, batch, tokens, enabled):
    """Patch ``F.linear`` to use the T=1 reduction shape for one wide pass.

    ``batch`` must be 1: this targets speculative verification of one request,
    where the leading dimension carries token positions rather than requests.
    """
    batch = int(batch)
    tokens = int(tokens)
    split = bool(enabled) and tokens > 1
    if not split and not _TRACE_LIMIT:
        yield
        return
    if split and batch != 1:
        raise ValueError(
            f"row-exact-T requires batch 1, got {batch}"
        )

    functional = torch_module.nn.functional
    original_linear = functional.linear

    def row_linear(value, weight, bias=None):
        _STATS["linear_calls"] += 1
        nonlocal_traced = _TRACE_LIMIT and _LINEAR_TRACED < _TRACE_LIMIT
        traced = bool(nonlocal_traced)
        if traced:
            globals()["_LINEAR_TRACED"] = _LINEAR_TRACED + 1
            _LINEAR_TRACE.append(("linear.in", _row_digests(value)))
            _LINEAR_TRACE.append(("linear.weight", [_digest(weight)]))
        if not split:
            result = original_linear(value, weight, bias)
            if traced:
                _LINEAR_TRACE.append(("linear.out", _row_digests(result)))
            return result
        if _ROUTED_DEPTH:
            _STATS["linear_routed_expert_calls"] += 1
            return original_linear(value, weight, bias)
        if (
            value.ndim == 3
            and int(value.shape[0]) == batch
            and int(value.shape[1]) == tokens
        ):
            # [1, T, K]: the projections as the decoder layer sees them.
            outputs = [
                original_linear(
                    value[:, t:t + 1, :].contiguous(), weight, bias
                )
                for t in range(tokens)
            ]
            result = torch_module.cat(outputs, dim=1)
        elif value.ndim >= 2 and int(value.shape[0]) == batch * tokens:
            # [T, ...]: the flattened layout used inside the block.
            outputs = [
                original_linear(value[t:t + 1].contiguous(), weight, bias)
                for t in range(tokens)
            ]
            result = torch_module.cat(outputs, dim=0)
        else:
            _record_unmatched(value, weight)
            return original_linear(value, weight, bias)
        if traced:
            _LINEAR_TRACE.append(("linear.out", _row_digests(result)))
        _STATS["linear_split_calls"] += 1
        _STATS["linear_row_calls"] += tokens
        # Coverage is only believable if the histogram names the projections
        # the layer actually runs, so record which ones the split reached.
        key = "%dx%d" % (int(weight.shape[-1]), int(weight.shape[0]))
        shapes = _STATS["linear_split_shapes"]
        shapes[key] = shapes.get(key, 0) + 1
        return result

    global _SPLIT_ACTIVE
    functional.linear = row_linear
    _SPLIT_ACTIVE = split
    if split:
        _STATS["passes"] += 1
        _STATS["tokens"] += tokens
    try:
        yield
    finally:
        _SPLIT_ACTIVE = False
        functional.linear = original_linear


def assert_pass_invariants(tokens):
    """Fail closed when the split did not cover every projection.

    ``linear_unmatched_calls`` is the coverage claim: a non-zero count means a
    projection ran at a shape the split did not recognise, and the histogram
    names it.  The row/split ratio is a construction check on the split itself.
    """
    tokens = int(tokens)
    unmatched = _STATS["linear_unmatched_calls"]
    if unmatched:
        raise RuntimeError(
            "row-exact-T left %d linear calls unsplit: %s"
            % (unmatched, _STATS["linear_unmatched_shapes"])
        )
    expected_rows = tokens * _STATS["linear_split_calls"]
    if _STATS["linear_row_calls"] != expected_rows:
        raise RuntimeError(
            "row-exact-T row accounting is inconsistent: %d row calls for "
            "%d split calls at T=%d"
            % (_STATS["linear_row_calls"], _STATS["linear_split_calls"], tokens)
        )
    if tokens > 1 and not _STATS["shortconv_split_calls"]:
        raise RuntimeError(
            "row-exact-T ran with no ShortConvolution split; the wide pass "
            "kept a T-shaped depthwise reduction and cannot be committed"
        )
    if tokens > 1 and not _STATS["norm_split_calls"]:
        raise RuntimeError(
            "row-exact-T ran with no KimiRMSNorm split; the wide pass kept a "
            "T-shaped normalisation reduction and cannot be committed"
        )
    if _STATS["norm_unmatched_calls"]:
        raise RuntimeError(
            "row-exact-T left %d normalisations unsplit: %s"
            % (
                _STATS["norm_unmatched_calls"],
                _STATS["norm_unmatched_shapes"],
            )
        )
    if (_STATS["shortconv_row_calls"]
            != _STATS["shortconv_split_calls"] * tokens):
        raise RuntimeError(
            "row-exact-T ShortConv accounting is inconsistent: %d row calls "
            "for %d split calls at T=%d"
            % (_STATS["shortconv_row_calls"],
               _STATS["shortconv_split_calls"], tokens)
        )
    if tokens > 1 and not _STATS["attn_res_split_calls"]:
        raise RuntimeError(
            "row-exact-T ran with no AttnRes split; direct attention "
            "residual reductions were not pinned to the T=1 shape"
        )
    if _STATS["attn_res_unmatched_calls"]:
        raise RuntimeError(
            "row-exact-T left %d AttnRes calls unsplit: %s"
            % (
                _STATS["attn_res_unmatched_calls"],
                _STATS["attn_res_unmatched_shapes"],
            )
        )
    if (_STATS["attn_res_row_calls"]
            != _STATS["attn_res_split_calls"] * tokens):
        raise RuntimeError(
            "row-exact-T AttnRes accounting is inconsistent: %d row calls "
            "for %d split calls at T=%d"
            % (
                _STATS["attn_res_row_calls"],
                _STATS["attn_res_split_calls"],
                tokens,
            )
        )
    if tokens > 1 and not _STATS["mla_attention_split_calls"]:
        raise RuntimeError(
            "row-exact-T ran with no MLA attention split; query rows kept "
            "the wide pass's full KV reduction shape"
        )
    if _STATS["mla_attention_unmatched_calls"]:
        raise RuntimeError(
            "row-exact-T left %d MLA attention calls unsplit: %s"
            % (
                _STATS["mla_attention_unmatched_calls"],
                _STATS["mla_attention_unmatched_shapes"],
            )
        )
    if (_STATS["mla_attention_row_calls"]
            != _STATS["mla_attention_split_calls"] * tokens):
        raise RuntimeError(
            "row-exact-T MLA attention accounting is inconsistent: %d row "
            "calls for %d split calls at T=%d"
            % (
                _STATS["mla_attention_row_calls"],
                _STATS["mla_attention_split_calls"],
                tokens,
            )
        )
