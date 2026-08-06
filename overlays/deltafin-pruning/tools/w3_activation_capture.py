"""Bounded, opt-in real MoE activation capture for W3 quality research."""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import threading

import numpy as np


def _layers(raw):
    if not raw.strip():
        return frozenset()
    return frozenset(int(item) for item in raw.split(",") if item.strip())


class ActivationCapture:
    def __init__(self, path=None, layers=(), max_per_layer=2):
        self.path = Path(path).resolve() if path else None
        self.layers = frozenset(int(layer) for layer in layers)
        self.max_per_layer = int(max_per_layer)
        self.enabled = bool(self.path and self.layers and self.max_per_layer > 0)
        self._lock = threading.Lock()
        self._records = []
        self._counts = {}
        self._flushed = False
        if self.enabled:
            atexit.register(self.flush)

    @classmethod
    def from_environment(cls):
        return cls(
            os.environ.get("K3_W3_CAPTURE_PATH", ""),
            _layers(os.environ.get("K3_W3_CAPTURE_LAYERS", "1,23,48")),
            int(os.environ.get("K3_W3_CAPTURE_MAX_PER_LAYER", "2")),
        )

    def record(self, *, step, layer, activation, routing_record):
        if not self.enabled or int(layer) not in self.layers:
            return False
        with self._lock:
            count = self._counts.get(int(layer), 0)
            if count >= self.max_per_layer:
                return False
            self._counts[int(layer)] = count + 1
        x = activation.detach().to(device="cpu", dtype=None).float().numpy().copy()
        ids = np.asarray(routing_record["ids"], dtype=np.int16)
        weights = np.asarray(routing_record["weights"], dtype=np.float32)
        if x.ndim != 2 or ids.shape != weights.shape or ids.shape[0] != x.shape[0]:
            raise ValueError("W3 activation capture shape mismatch")
        with self._lock:
            self._records.append({
                "step": int(step),
                "layer": int(layer),
                "activation": x,
                "ids": ids,
                "weights": weights,
            })
        return True

    def status(self):
        with self._lock:
            return {
                "enabled": self.enabled,
                "path": str(self.path) if self.path else None,
                "layers": sorted(self.layers),
                "records": len(self._records),
                "counts": dict(self._counts),
                "flushed": self._flushed,
            }

    def flush(self):
        if not self.enabled:
            return None
        with self._lock:
            if self._flushed:
                return self.path
            records = list(self._records)
            self._flushed = True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        payload = {
            "schema": np.asarray(["deltafin.w3-activation-capture.v1"]),
            "record_count": np.asarray([len(records)], dtype=np.int32),
        }
        for index, record in enumerate(records):
            prefix = f"r{index}_"
            payload[prefix + "step"] = np.asarray([record["step"]], dtype=np.int64)
            payload[prefix + "layer"] = np.asarray([record["layer"]], dtype=np.int32)
            payload[prefix + "activation"] = record["activation"]
            payload[prefix + "ids"] = record["ids"]
            payload[prefix + "weights"] = record["weights"]
        with temporary.open("wb") as handle:
            np.savez(handle, **payload)
        temporary.replace(self.path)
        return self.path


CAPTURE = ActivationCapture.from_environment()
