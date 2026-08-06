#!/usr/bin/env python3
"""Real-matrix GB10 W3 GEMV microbenchmark against native MXFP4."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch

import int3_expert_poc as w3


def _ptr(tensor):
    return ctypes.c_void_p(tensor.data_ptr())


def _stream_ptr():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _load_w3(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    lib.k3_cuda_w3_last_error.restype = ctypes.c_char_p
    lib.k3_cuda_w3_gemv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.k3_cuda_w3_gemv.restype = ctypes.c_int
    lib.k3_cuda_w3_expert.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.k3_cuda_w3_expert.restype = ctypes.c_int
    return lib


def _load_mxfp4(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    lib.k3_cuda_last_error.restype = ctypes.c_char_p
    lib.k3_cuda_mxfp4_gemv.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.k3_cuda_mxfp4_gemv.restype = ctypes.c_int
    lib.k3_cuda_moe_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.k3_cuda_moe_launch.restype = ctypes.c_int
    return lib


def _raw_mxfp4(path, name):
    packed_offset, scale_offset, packed_shape, scale_shape = w3.LAYOUT[name]
    packed = np.array(np.memmap(
        path, mode="r", dtype=np.uint8,
        offset=packed_offset, shape=packed_shape,
    ))
    scales = np.array(np.memmap(
        path, mode="r", dtype=np.uint8,
        offset=scale_offset, shape=scale_shape,
    ))
    return packed, scales


def _elapsed_us(call, rounds, warmup):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(rounds):
        call()
    end.record()
    end.synchronize()
    return float(begin.elapsed_time(end) * 1000.0 / rounds)


def benchmark(expert, name, group, w3_library, mxfp4_library, rounds, warmup, seed):
    reference = w3.read_mxfp4_matrix(expert, name)
    packed_w3, scales_w3 = w3.quantize_symmetric_w3(
        reference, group, method="mse"
    )
    candidate = w3.dequantize_symmetric_w3(
        packed_w3, scales_w3, reference.shape, group
    )
    packed_mx, scales_mx = _raw_mxfp4(expert, name)
    rows, columns = reference.shape
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal(columns, dtype=np.float32)

    device = torch.device("cuda:0")
    x = torch.from_numpy(x_np).to(device)
    out_w3 = torch.empty(rows, dtype=torch.float32, device=device)
    out_mx = torch.empty((1, rows), dtype=torch.float32, device=device)
    p_w3 = torch.from_numpy(packed_w3).to(device)
    s_w3 = torch.from_numpy(scales_w3).to(device)
    p_mx = torch.from_numpy(packed_mx).to(device)
    s_mx = torch.from_numpy(scales_mx).to(device)

    def call_w3():
        status = w3_library.k3_cuda_w3_gemv(
            _ptr(p_w3), _ptr(s_w3), _ptr(x), _ptr(out_w3),
            rows, columns, group, _stream_ptr(),
        )
        if status:
            raise RuntimeError(w3_library.k3_cuda_w3_last_error().decode())

    def call_mx():
        status = mxfp4_library.k3_cuda_mxfp4_gemv(
            _ptr(p_mx), _ptr(s_mx), _ptr(x), _ptr(out_mx),
            rows, columns, 1, _stream_ptr(),
        )
        if status:
            raise RuntimeError(mxfp4_library.k3_cuda_last_error().decode())

    call_w3()
    call_mx()
    torch.cuda.synchronize()
    expected_w3 = candidate @ x_np
    expected_mx = reference @ x_np
    got_w3 = out_w3.cpu().numpy()
    got_mx = out_mx[0].cpu().numpy()
    w3_nrmse = float(np.linalg.norm(got_w3 - expected_w3) / np.linalg.norm(expected_w3))
    mx_nrmse = float(np.linalg.norm(got_mx - expected_mx) / np.linalg.norm(expected_mx))
    if w3_nrmse > 2e-5 or mx_nrmse > 2e-5:
        raise RuntimeError(
            f"native KAT failed: W3 nrmse={w3_nrmse}, MXFP4 nrmse={mx_nrmse}"
        )
    w3_us = _elapsed_us(call_w3, rounds, warmup)
    mx_us = _elapsed_us(call_mx, rounds, warmup)
    return {
        "matrix": name,
        "shape": [rows, columns],
        "group_size": group,
        "w3_bytes": int(packed_w3.nbytes + scales_w3.nbytes),
        "mxfp4_bytes": int(packed_mx.nbytes + scales_mx.nbytes),
        "disk_reduction_pct": 100.0 * (
            1.0 - (packed_w3.nbytes + scales_w3.nbytes) /
            (packed_mx.nbytes + scales_mx.nbytes)
        ),
        "w3_native_nrmse": w3_nrmse,
        "mxfp4_native_nrmse": mx_nrmse,
        "w3_us": w3_us,
        "mxfp4_us": mx_us,
        "w3_over_mxfp4_time": w3_us / mx_us,
    }


def benchmark_expert(
    expert, group, w3_library, mxfp4_library, rounds, warmup, seed
):
    matrices = {
        name: w3.read_mxfp4_matrix(expert, name)
        for name in ("w1", "w2", "w3")
    }
    quantized = {
        name: w3.quantize_symmetric_w3(matrix, group, method="mse")
        for name, matrix in matrices.items()
    }
    dequantized = {
        name: w3.dequantize_symmetric_w3(
            quantized[name][0], quantized[name][1], matrix.shape, group
        )
        for name, matrix in matrices.items()
    }
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal(3584, dtype=np.float32)
    gate = dequantized["w1"] @ x_np
    up = dequantized["w3"] @ x_np
    expected = dequantized["w2"] @ (gate / (1.0 + np.exp(-gate)) * up)

    device = torch.device("cuda:0")
    x = torch.from_numpy(x_np).to(device)
    tensors = {
        name: (
            torch.from_numpy(parts[0]).to(device),
            torch.from_numpy(parts[1]).to(device),
        )
        for name, parts in quantized.items()
    }
    scratch = torch.empty(3072, dtype=torch.float32, device=device)
    output = torch.empty(3584, dtype=torch.float32, device=device)

    expert_np = np.array(np.memmap(
        expert, mode="r", dtype=np.uint8, shape=(w3.EXPERT_BYTES,)
    ))
    expert_mx = torch.from_numpy(expert_np).to(device)
    gate_mx = torch.empty((1, 3072), dtype=torch.float32, device=device)
    up_mx = torch.empty_like(gate_mx)
    output_mx = torch.empty((1, 3584), dtype=torch.float32, device=device)

    def call_w3():
        status = w3_library.k3_cuda_w3_expert(
            _ptr(tensors["w1"][0]), _ptr(tensors["w1"][1]),
            _ptr(tensors["w2"][0]), _ptr(tensors["w2"][1]),
            _ptr(tensors["w3"][0]), _ptr(tensors["w3"][1]),
            _ptr(x), _ptr(scratch), _ptr(output), group, _stream_ptr(),
        )
        if status:
            raise RuntimeError(w3_library.k3_cuda_w3_last_error().decode())

    def call_mx():
        status = mxfp4_library.k3_cuda_moe_launch(
            _ptr(expert_mx), _ptr(x), 1,
            _ptr(gate_mx), _ptr(up_mx), _ptr(output_mx), _stream_ptr(),
        )
        if status:
            raise RuntimeError(mxfp4_library.k3_cuda_last_error().decode())

    call_w3()
    call_mx()
    torch.cuda.synchronize()
    got = output.cpu().numpy()
    native_nrmse = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
    if native_nrmse > 3e-5:
        raise RuntimeError(f"native W3 expert KAT failed: nrmse={native_nrmse}")
    w3_us = _elapsed_us(call_w3, rounds, warmup)
    mx_us = _elapsed_us(call_mx, rounds, warmup)
    w3_bytes = sum(p.nbytes + s.nbytes for p, s in quantized.values())
    return {
        "group_size": group,
        "w3_bytes": int(w3_bytes),
        "mxfp4_bytes": int(w3.EXPERT_BYTES),
        "disk_reduction_pct": 100.0 * (1.0 - w3_bytes / w3.EXPERT_BYTES),
        "w3_native_nrmse": native_nrmse,
        "w3_us": w3_us,
        "mxfp4_us": mx_us,
        "speedup": mx_us / w3_us,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", required=True)
    parser.add_argument("--w3-library", default="tools/libk3w3poc.so")
    parser.add_argument("--mxfp4-library", default="tools/libcudamoe.so")
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    w3_library = _load_w3(args.w3_library)
    mxfp4_library = _load_mxfp4(args.mxfp4_library)
    cases = [
        benchmark(
            args.expert, name, args.group, w3_library, mxfp4_library,
            args.rounds, args.warmup, args.seed + index,
        )
        for index, name in enumerate(("w1", "w2", "w3"))
    ]
    expert_case = benchmark_expert(
        args.expert, args.group, w3_library, mxfp4_library,
        args.rounds, args.warmup, args.seed + 100,
    )
    result = {
        "schema": "deltafin.cuda-w3-gemv-poc.v1",
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "expert": str(Path(args.expert).resolve()),
        "classification": "approximate_opt_in",
        "cases": cases,
        "expert_case": expert_case,
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(rendered)
        temporary.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
