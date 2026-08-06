#!/usr/bin/env python3
"""Low-rate NVIDIA GPU duty sampling for long Deltafin service runs."""

from __future__ import annotations

import math
import statistics
import subprocess
import threading
import time


QUERY_FIELDS = (
    "index",
    "utilization.gpu",
    "power.draw",
    "temperature.gpu",
    "clocks.sm",
)


class GpuDutyError(RuntimeError):
    pass


def _number(value, label):
    text = value.strip()
    if text in {"", "N/A", "[N/A]"}:
        raise GpuDutyError(f"nvidia-smi returned unavailable {label}")
    try:
        return float(text)
    except ValueError as exc:
        raise GpuDutyError(f"invalid nvidia-smi {label}: {text!r}") from exc


def parse_nvidia_smi_csv(line):
    fields = [item.strip() for item in line.strip().split(",")]
    if len(fields) != len(QUERY_FIELDS):
        raise GpuDutyError(
            f"expected {len(QUERY_FIELDS)} nvidia-smi fields, got {len(fields)}"
        )
    return {
        "gpu_index": int(_number(fields[0], "index")),
        "sm_percent": _number(fields[1], "utilization.gpu"),
        "power_watts": _number(fields[2], "power.draw"),
        "temperature_c": _number(fields[3], "temperature.gpu"),
        "sm_clock_mhz": _number(fields[4], "clocks.sm"),
    }


def query_nvidia_smi():
    command = [
        "nvidia-smi",
        "--query-gpu=" + ",".join(QUERY_FIELDS),
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuDutyError(f"nvidia-smi query failed: {exc}") from exc
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise GpuDutyError(f"expected exactly one GPU, got {len(lines)}")
    return parse_nvidia_smi_csv(lines[0])


def _percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize_samples(samples):
    samples = list(samples)
    if not samples:
        return {
            "sample_count": 0,
            "sm_avg_percent": None,
            "sm_p50_percent": None,
            "sm_p95_percent": None,
            "sm_min_percent": None,
            "sm_max_percent": None,
            "sm_below_25_count": 0,
            "sm_below_25_fraction": None,
            "sm_at_least_80_count": 0,
            "sm_at_least_80_fraction": None,
            "power_avg_watts": None,
            "temperature_max_c": None,
            "sm_clock_avg_mhz": None,
        }
    sm = [float(sample["sm_percent"]) for sample in samples]
    power = [float(sample["power_watts"]) for sample in samples]
    temperature = [float(sample["temperature_c"]) for sample in samples]
    clocks = [float(sample["sm_clock_mhz"]) for sample in samples]
    below = sum(value < 25 for value in sm)
    high = sum(value >= 80 for value in sm)
    return {
        "sample_count": len(samples),
        "sm_avg_percent": statistics.fmean(sm),
        "sm_p50_percent": _percentile(sm, 0.50),
        "sm_p95_percent": _percentile(sm, 0.95),
        "sm_min_percent": min(sm),
        "sm_max_percent": max(sm),
        "sm_below_25_count": below,
        "sm_below_25_fraction": below / len(sm),
        "sm_at_least_80_count": high,
        "sm_at_least_80_fraction": high / len(sm),
        "power_avg_watts": statistics.fmean(power),
        "temperature_max_c": max(temperature),
        "sm_clock_avg_mhz": statistics.fmean(clocks),
    }


class DutySampler:
    def __init__(self, recorder, *, interval_seconds=1.0, required=False, query=None):
        self.recorder = recorder
        self.interval_seconds = float(interval_seconds)
        self.required = bool(required)
        self.query = query or query_nvidia_smi
        self._stop = threading.Event()
        self._thread = None
        self._sample_count = 0
        self._error = None

    def _capture(self):
        started = time.perf_counter_ns()
        sample = self.query()
        sample["query_elapsed_seconds"] = (time.perf_counter_ns() - started) / 1e9
        self.recorder.emit("gpu_duty_sample", gpu=sample)
        self._sample_count += 1

    def start(self):
        self._capture()
        self.recorder.emit(
            "gpu_duty_sampler_start",
            interval_seconds=self.interval_seconds,
            required=self.required,
        )
        self._thread = threading.Thread(
            target=self._run, name="deltafin-gpu-duty", daemon=True
        )
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval_seconds):
            try:
                self._capture()
            except Exception as exc:  # evidence must preserve sampler failures
                self._error = f"{type(exc).__name__}: {exc}"
                self.recorder.emit("gpu_duty_sampler_error", error=self._error)
                return

    def stop(self, *, suppress_error=False):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(10.0, self.interval_seconds * 3))
            if self._thread.is_alive():
                self._error = self._error or "sampler thread did not stop"
        self.recorder.emit(
            "gpu_duty_sampler_end",
            sample_count=self._sample_count,
            error=self._error,
        )
        if self.required and self._error and not suppress_error:
            raise GpuDutyError(self._error)


__all__ = [
    "DutySampler",
    "GpuDutyError",
    "parse_nvidia_smi_csv",
    "query_nvidia_smi",
    "summarize_samples",
]
