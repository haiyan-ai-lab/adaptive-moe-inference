#!/usr/bin/env python3
"""Small exact CUDA scheduling KAT for shared-expert side-stream overlap."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn


sys.path.insert(0, str(Path(__file__).parent))
import spine_fast  # noqa: E402


class Shared(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, width, bias=False)

    def forward(self, hidden):
        return self.down_proj(
            torch.tanh(self.gate_proj(hidden)) * self.up_proj(hidden)
        )


class Gate(nn.Module):
    def forward(self, hidden):
        rows = hidden.numel() // hidden.shape[-1]
        ids = torch.zeros((rows, 1), dtype=torch.long, device=hidden.device)
        weights = torch.ones((rows, 1), dtype=torch.float32, device=hidden.device)
        return ids, weights


class Moe(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.shared_experts = Shared(width, intermediate)
        self.gate = Gate()
        self.use_latent_moe = False
        self.latent_moe_use_norm = False

    def moe_infer(self, hidden, _topk_idx, _topk_weight):
        return hidden * 0.125 + 0.25

    def forward(self, hidden_states):
        identity = hidden_states
        original_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        routed = self.moe_infer(
            hidden_states.view(-1, hidden_states.shape[-1]),
            topk_idx,
            topk_weight,
        ).view(*original_shape)
        return routed + self.shared_experts(identity)


class Layer(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.block_sparse_moe = Moe(width, intermediate)


class Backend:
    max_tokens = 64

    @staticmethod
    def supports_tokens(tokens):
        return 1 <= int(tokens) <= 64

    @staticmethod
    def matmul(hidden, qweight, scale):
        flat = hidden.reshape(-1, hidden.shape[-1])
        output = flat @ (qweight.float() * scale[:, None]).T
        return output.view(*hidden.shape[:-1], qweight.shape[0])

    @staticmethod
    def status():
        return {"name": "cuda_reference_kat"}


def source(index, rows, cols):
    qweight = (
        torch.arange(rows * cols, dtype=torch.int32)
        .reshape(rows, cols)
        .remainder(19)
        .sub(9)
        .add(index)
        .to(torch.int8)
    )
    scale = torch.linspace(
        0.03125 * index,
        0.0625 * index,
        rows,
        dtype=torch.float16,
    )
    return qweight, scale


def make_pack(shared, sources):
    qbuf = bytearray()
    scbuf = bytearray()
    items = []
    for role in ("gate", "up", "down"):
        qweight, scale = sources[role]
        qoff = len(qbuf)
        scoff = len(scbuf) // 2
        qbuf.extend(qweight.contiguous().reshape(-1).view(torch.uint8).tolist())
        scbuf.extend(scale.contiguous().view(torch.uint8).tolist())
        name = f"block_sparse_moe.shared_experts.{role}_proj.weight"
        items.append((
            name,
            "layer." + name,
            tuple(qweight.shape),
            qoff,
            qweight.numel(),
            scoff,
            qweight.shape[0],
        ))
    return {
        "lay": {
            "items": items,
            "qtotal": len(qbuf),
            "sctotal": len(scbuf) // 2,
            "oplan": [],
            "ototal": 0,
            "other": [],
        },
        "q": qbuf,
        "sc": scbuf,
        "other": bytearray(),
    }


def bind_and_run(layer, controller, hidden, sources):
    pack = make_pack(layer.block_sparse_moe.shared_experts, sources)
    spine_fast.apply_pack(
        layer,
        "layer.",
        pack,
        hidden.device,
        torch.float32,
        {},
        {},
        lambda *_args: (_ for _ in ()).throw(
            RuntimeError("unexpected dense fallback")
        ),
        lambda *_args: (_ for _ in ()).throw(
            RuntimeError("unexpected resident fallback")
        ),
    )
    output = layer.block_sparse_moe(hidden)
    torch.cuda.synchronize(hidden.device)
    if not controller.enabled:
        raise RuntimeError(controller.state.reason or "controller disabled")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda")
    width, intermediate = 128, 192
    with torch.device("meta"):
        sequential = Layer(width, intermediate).eval()
        overlapped = Layer(width, intermediate).eval()
    sequential_state = spine_fast.DynamicQ8State()
    overlap_state = spine_fast.DynamicQ8State()
    sequential_controller = spine_fast.install_dynamic_q8_shared(
        sequential, device, sequential_state, Backend(), overlap=False
    )
    overlap_controller = spine_fast.install_dynamic_q8_shared(
        overlapped, device, overlap_state, Backend(), overlap=True
    )
    shared = sequential.block_sparse_moe.shared_experts
    sources = {
        role: source(index, *getattr(shared, f"{role}_proj").weight.shape)
        for index, role in enumerate(("gate", "up", "down"), start=1)
    }
    torch.manual_seed(20260805)
    hidden = torch.randn(1, 4, width, dtype=torch.float32, device=device)
    rows = []
    for repetition in range(args.repetitions):
        baseline = bind_and_run(
            sequential, sequential_controller, hidden, sources
        )
        candidate = bind_and_run(
            overlapped, overlap_controller, hidden, sources
        )
        baseline_cpu = baseline.cpu().contiguous()
        candidate_cpu = candidate.cpu().contiguous()
        exact = torch.equal(baseline_cpu, candidate_cpu)
        rows.append({
            "repetition": repetition,
            "bitwise_exact": exact,
            "max_abs": float((baseline_cpu - candidate_cpu).abs().max()),
            "baseline_sha256": hashlib.sha256(
                baseline_cpu.numpy().tobytes()
            ).hexdigest(),
            "candidate_sha256": hashlib.sha256(
                candidate_cpu.numpy().tobytes()
            ).hexdigest(),
        })
        if not exact:
            break
    report = {
        "schema": "deltafin.cuda_shared_overlap_kat.v1",
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "passed": len(rows) == args.repetitions and all(
            row["bitwise_exact"] for row in rows
        ),
        "rows": rows,
        "sequential": sequential_controller.status(),
        "overlap": overlap_controller.status(),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
