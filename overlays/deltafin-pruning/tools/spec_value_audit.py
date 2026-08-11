"""Opt-in value diagnostics for speculative target transactions."""
from __future__ import annotations

import hashlib
import os

import torch


_TRUE = {"1", "true", "on", "yes", "enabled"}
_FALSE = {"0", "false", "off", "no", "disabled", ""}


def enabled():
    raw = os.environ.get("K3_DSPARK_VALUE_AUDIT", "0").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(
        "K3_DSPARK_VALUE_AUDIT must be one of "
        "1/true/on/yes/enabled or 0/false/off/no/disabled"
    )


def tensor_digest(tensor):
    if not torch.is_tensor(tensor):
        raise TypeError("value audit requires a tensor")
    value = tensor.detach().contiguous()
    raw = value.view(torch.uint8).cpu().numpy().tobytes()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
    }


class LayerValueCapture:
    def __init__(self, rows, active_layers):
        self.rows = int(rows)
        self.layer_ids = tuple(int(layer) for layer in active_layers)
        if self.rows < 1:
            raise ValueError("value-audit row count must be positive")
        if not self.layer_ids:
            raise ValueError("value-audit active layer set cannot be empty")
        self._values = {}

    def capture(self, layer, hidden):
        layer = int(layer)
        if layer not in self.layer_ids:
            raise RuntimeError(f"value audit captured inactive layer {layer}")
        if layer in self._values:
            raise RuntimeError(f"value audit captured layer {layer} twice")
        if not torch.is_tensor(hidden) or hidden.ndim != 3:
            raise RuntimeError("value audit requires rank-3 hidden states")
        if int(hidden.shape[1]) != self.rows:
            raise RuntimeError(
                f"value audit expected {self.rows} rows at layer {layer}, "
                f"got {int(hidden.shape[1])}"
            )
        self._values[layer] = hidden.detach().to("cpu").contiguous().clone()

    def finalize(self):
        missing = [layer for layer in self.layer_ids if layer not in self._values]
        if missing:
            raise RuntimeError(
                "value audit missed active layers: "
                + ",".join(map(str, missing))
            )
        return self

    def value(self, layer):
        return self._values[int(layer)]


def combine_layer_captures(captures):
    captures = tuple(capture.finalize() for capture in captures)
    if not captures:
        raise ValueError("value audit cannot combine an empty capture list")
    layer_ids = captures[0].layer_ids
    if any(capture.layer_ids != layer_ids for capture in captures[1:]):
        raise RuntimeError("value-audit layer sets differ")
    result = LayerValueCapture(
        sum(capture.rows for capture in captures), layer_ids
    )
    for layer in layer_ids:
        result._values[layer] = torch.cat(
            [capture.value(layer) for capture in captures], dim=1
        ).contiguous()
    return result.finalize()


def _tensor_difference(left, right):
    left_digest = tensor_digest(left)
    right_digest = tensor_digest(right)
    exact = left_digest == right_digest
    result = {
        "exact": exact,
        "left": left_digest,
        "right": right_digest,
    }
    if exact:
        return result
    if tuple(left.shape) != tuple(right.shape) or left.dtype != right.dtype:
        return result
    unequal = left != right
    coordinates = torch.nonzero(unequal, as_tuple=False)
    if coordinates.numel():
        first = coordinates[0].tolist()
        result["first_index"] = [int(index) for index in first]
        if left.ndim >= 2:
            result["first_row"] = int(first[1])
    difference = (left.to(torch.float32) - right.to(torch.float32)).abs()
    result["max_abs"] = float(difference.max().item())
    result["mean_abs"] = float(difference.mean().item())
    return result


def compare_layer_captures(wide, sequential):
    wide = wide.finalize()
    sequential = sequential.finalize()
    if wide.layer_ids != sequential.layer_ids:
        raise RuntimeError("wide and sequential value-audit layers differ")
    mismatches = []
    for layer in wide.layer_ids:
        difference = _tensor_difference(
            wide.value(layer), sequential.value(layer)
        )
        if not difference["exact"]:
            mismatches.append({"physical_layer": layer, **difference})
    return {
        "exact": not mismatches,
        "compared_layers": len(wide.layer_ids),
        "mismatch_layers": [row["physical_layer"] for row in mismatches],
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatches": mismatches,
    }


def compare_logits(wide, sequential):
    return _tensor_difference(
        wide.detach().to("cpu").contiguous(),
        sequential.detach().to("cpu").contiguous(),
    )


def cache_digests(cache, kda_layers, mla_layers):
    result = {}
    for layer in tuple(int(value) for value in kda_layers):
        result[f"kda.{layer}.recurrent"] = tensor_digest(
            cache.recurrent_states[layer]
        )
        conv = cache.conv_states[layer]
        if not isinstance(conv, (tuple, list)) or len(conv) != 3:
            raise RuntimeError(
                f"value audit expected three ShortConv states at layer {layer}"
            )
        for index, value in enumerate(conv):
            result[f"kda.{layer}.shortconv.{index}"] = tensor_digest(value)
    for layer in tuple(int(value) for value in mla_layers):
        result[f"mla.{layer}.key"] = tensor_digest(cache.key_cache[layer])
        result[f"mla.{layer}.value"] = tensor_digest(cache.value_cache[layer])
    return result


def compare_cache_digests(replay, sequential):
    replay_keys = set(replay)
    sequential_keys = set(sequential)
    shared = [key for key in replay if key in sequential_keys]
    mismatches = [key for key in shared if replay[key] != sequential[key]]
    return {
        "exact": (
            not mismatches and replay_keys == sequential_keys
        ),
        "compared_tensors": len(shared),
        "missing_from_replay": sorted(sequential_keys - replay_keys),
        "missing_from_sequential": sorted(replay_keys - sequential_keys),
        "mismatches": mismatches,
        "first_mismatch": mismatches[0] if mismatches else None,
        "mismatch_digests": {
            key: {
                "replay": replay[key],
                "sequential": sequential[key],
            }
            for key in mismatches
        },
    }
