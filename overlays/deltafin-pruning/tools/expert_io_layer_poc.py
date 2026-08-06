#!/usr/bin/env python3
"""Build and benchmark one fixed-span packed expert layer.

PoC only: no runtime integration. Source expert files remain untouched.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import mmap
import os
from pathlib import Path
import statistics
import time


def _proc_io():
    values = {}
    for line in Path("/proc/self/io").read_text().splitlines():
        key, raw = line.split(":", 1)
        values[key] = int(raw.strip())
    return values


def _expert_path(root, layer, eid):
    return root / f"L{int(layer)}-E{int(eid)}.bin"


def inventory(root, layer, count):
    paths = [_expert_path(root, layer, eid) for eid in range(count)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing expert files: {missing[:4]}")
    sizes = {path.stat().st_size for path in paths}
    if len(sizes) != 1:
        raise ValueError(f"expert files have mixed sizes: {sorted(sizes)}")
    return paths, sizes.pop()


def build_pack(root, layer, count, output, manifest):
    paths, span = inventory(root, layer, count)
    output = output.resolve()
    partial = output.with_name(output.name + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size == count * span:
        complete = True
    else:
        complete = False
        fd_out = os.open(partial, os.O_CREAT | os.O_RDWR, 0o664)
        try:
            size = os.fstat(fd_out).st_size
            completed = min(count, size // span)
            aligned = completed * span
            if size != aligned:
                os.ftruncate(fd_out, aligned)
            os.lseek(fd_out, aligned, os.SEEK_SET)
            for eid in range(completed, count):
                fd_in = os.open(paths[eid], os.O_RDONLY)
                try:
                    copied = 0
                    while copied < span:
                        amount = os.copy_file_range(
                            fd_in, fd_out, span - copied
                        )
                        if amount <= 0:
                            raise IOError(
                                f"short copy for layer {layer} expert {eid}"
                            )
                        copied += amount
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(
                            fd_in, 0, span, os.POSIX_FADV_DONTNEED
                        )
                finally:
                    os.close(fd_in)
                if eid % 32 == 31:
                    os.fsync(fd_out)
                    print(
                        json.dumps({
                            "event": "pack_progress",
                            "layer": layer,
                            "completed": eid + 1,
                            "count": count,
                            "bytes": (eid + 1) * span,
                        }),
                        flush=True,
                    )
            os.fsync(fd_out)
        finally:
            os.close(fd_out)
        if partial.stat().st_size != count * span:
            raise IOError("packed file size mismatch after build")
        os.replace(partial, output)
        complete = True
    evidence = {
        "schema": "deltafin.expert-layer-pack.v1",
        "layer": int(layer),
        "expert_count": int(count),
        "expert_span": int(span),
        "packed_bytes": int(count * span),
        "packed_path": str(output),
        "offset_rule": "offset=eid*expert_span",
        "source_template": str(root / f"L{layer}-E{{eid}}.bin"),
        "complete": complete,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_name(manifest.name + ".tmp")
    temporary.write_text(json.dumps(evidence, indent=2) + "\n")
    os.replace(temporary, manifest)
    return evidence


def _drop(fd, offset, length):
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)


def _read_into(fd, offset, view, span):
    read = 0
    while read < span:
        amount = os.preadv(fd, [view[read:]], offset + read)
        if amount <= 0:
            raise IOError(f"short preadv at {offset + read}")
        read += amount
    return read


def _one_mode(mode, root, packed, layer, eids, span, workers, cold, direct):
    owners = [mmap.mmap(-1, span) for _ in eids]
    views = [memoryview(owner) for owner in owners]
    persistent = {}
    packed_fd = None
    open_flags = os.O_RDONLY | (getattr(os, "O_DIRECT", 0) if direct else 0)
    if mode == "persistent-fd":
        persistent = {
            eid: os.open(_expert_path(root, layer, eid), open_flags)
            for eid in eids
        }
    elif mode == "packed-fd":
        packed_fd = os.open(packed, open_flags)
    elif mode != "open-close":
        raise ValueError(f"unsupported mode {mode}")
    try:
        if cold:
            if packed_fd is not None:
                for eid in eids:
                    _drop(packed_fd, eid * span, span)
            elif persistent:
                for fd in persistent.values():
                    _drop(fd, 0, span)
            else:
                for eid in eids:
                    fd = os.open(_expert_path(root, layer, eid), open_flags)
                    try:
                        _drop(fd, 0, span)
                    finally:
                        os.close(fd)

        io_before = _proc_io()
        started = time.perf_counter_ns()
        completions = []

        def read_one(index, eid):
            fd = None
            close = False
            if mode == "open-close":
                fd = os.open(_expert_path(root, layer, eid), open_flags)
                close = True
                offset = 0
            elif mode == "persistent-fd":
                fd = persistent[eid]
                offset = 0
            else:
                fd = packed_fd
                offset = eid * span
            try:
                return _read_into(fd, offset, views[index], span)
            finally:
                if close:
                    os.close(fd)

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            future_map = {
                pool.submit(read_one, index, eid): eid
                for index, eid in enumerate(eids)
            }
            for future in concurrent.futures.as_completed(future_map):
                future.result()
                completions.append(time.perf_counter_ns() - started)
        finished = time.perf_counter_ns()
        io_after = _proc_io()
        digest = hashlib.sha256()
        for view in views:
            digest.update(view)
        return {
            "mode": mode,
            "direct": bool(direct),
            "wall_ns": finished - started,
            "first_ready_ns": min(completions),
            "all_ready_ns": max(completions),
            "physical_read_bytes_approx": (
                io_after.get("read_bytes", 0) - io_before.get("read_bytes", 0)
            ),
            "logical_rchar": io_after.get("rchar", 0) - io_before.get("rchar", 0),
            "syscr": io_after.get("syscr", 0) - io_before.get("syscr", 0),
            "sha256": digest.hexdigest(),
        }
    finally:
        for view in views:
            view.release()
        for owner in owners:
            owner.close()
        for fd in persistent.values():
            os.close(fd)
        if packed_fd is not None:
            os.close(packed_fd)


def bench(args):
    eids = [int(value) for value in args.eids.split(",")]
    if not eids or len(set(eids)) != len(eids):
        raise ValueError("eids must be a non-empty unique CSV")
    paths, span = inventory(args.expert_dir, args.layer, args.expert_count)
    del paths
    if args.packed.stat().st_size != args.expert_count * span:
        raise ValueError("packed file size does not match layer inventory")
    records = []
    for rep in range(args.reps):
        order = args.modes if rep % 2 == 0 else list(reversed(args.modes))
        rep_records = []
        for mode in order:
            record = _one_mode(
                mode, args.expert_dir, args.packed, args.layer, eids,
                span, args.workers, args.cold, args.direct,
            )
            record["rep"] = rep + 1
            rep_records.append(record)
            print(json.dumps(record), flush=True)
        if len({record["sha256"] for record in rep_records}) != 1:
            raise RuntimeError(f"data mismatch in repetition {rep + 1}")
        records.extend(rep_records)
    summary = {
        "schema": "deltafin.expert-io-layer-poc.v1",
        "layer": args.layer,
        "eids": eids,
        "expert_span": span,
        "workers": args.workers,
        "cold": args.cold,
        "direct": args.direct,
        "records": records,
        "modes": {},
    }
    for mode in args.modes:
        selected = [record for record in records if record["mode"] == mode]
        summary["modes"][mode] = {
            "wall_ns_median": int(statistics.median(r["wall_ns"] for r in selected)),
            "first_ready_ns_median": int(statistics.median(r["first_ready_ns"] for r in selected)),
            "physical_read_bytes_median": int(statistics.median(
                r["physical_read_bytes_approx"] for r in selected
            )),
            "syscr_median": int(statistics.median(r["syscr"] for r in selected)),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, args.output)
    return summary


def parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--expert-dir", type=Path, required=True)
    build.add_argument("--layer", type=int, required=True)
    build.add_argument("--expert-count", type=int, default=896)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--manifest", type=Path, required=True)
    run = sub.add_parser("bench")
    run.add_argument("--expert-dir", type=Path, required=True)
    run.add_argument("--packed", type=Path, required=True)
    run.add_argument("--layer", type=int, required=True)
    run.add_argument("--expert-count", type=int, default=896)
    run.add_argument("--eids", required=True)
    run.add_argument("--modes", nargs="+", default=[
        "open-close", "persistent-fd", "packed-fd"
    ])
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--reps", type=int, default=3)
    run.add_argument("--cold", action="store_true")
    run.add_argument("--direct", action="store_true")
    run.add_argument("--output", type=Path, required=True)
    return ap


def main():
    args = parser().parse_args()
    if args.command == "build":
        result = build_pack(
            args.expert_dir, args.layer, args.expert_count,
            args.output, args.manifest,
        )
    else:
        result = bench(args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
