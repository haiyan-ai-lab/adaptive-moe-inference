#!/usr/bin/env python3
"""Offline verification for the published DGX Spark environment lock."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from typing import Any


sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = ROOT / "environment-lock.json"
SENSITIVE_KEY = re.compile(
    r"(?:^|[_-])(?:password|passwd|secret|token|credential|access[_-]?key|"
    r"private[_-]?key|hostname|user(?:name)?|ip[_-]?address)(?:$|[_-])",
    re.IGNORECASE,
)
PRIVATE_VALUE = re.compile(
    r"(?:file://|/(?:home|Users)/|https?://[^/\s:@]+:[^/\s@]+@)",
    re.IGNORECASE,
)
STRING_MAP = object()
LOCK_SHAPE: dict[str, Any] = {
    "schema_version": int,
    "lock_kind": str,
    "captured_at": str,
    "profiles": [str],
    "source": {
        "model": {
            "repository": str,
            "revision": str,
            "safetensors_shards": int,
        },
        "deltafin_base_commit": str,
        "overlays_manifest_sha256": str,
        "reconstructed_target_tree_sha256": STRING_MAP,
    },
    "environment": {
        "platform": {
            "os_id": str,
            "os_version_id": str,
            "os_pretty_name": str,
            "kernel_release": str,
            "architecture": str,
            "memory_total_kib": int,
            "cgroup_version": int,
        },
        "gpu": {
            "count": int,
            "name": str,
            "compute_capability": str,
            "driver_version": str,
        },
        "cuda": {
            "driver_api_max": str,
            "nvcc_release": str,
            "nvcc_version": str,
            "torch_compiled_version": str,
            "cudart_api_version": str,
        },
        "python": {
            "implementation": str,
            "version": str,
            "soabi": str,
            "pip_version": str,
        },
        "pytorch": {
            "runtime_version": str,
            "distribution_version": str,
            "git_version": str,
            "cuda_available": bool,
            "cudnn_version": str,
            "cxx11_abi": bool,
        },
        "toolchain": {
            "gcc_version": str,
            "gxx_version": str,
            "glibc_version": str,
        },
        "system_packages": STRING_MAP,
        "python_packages": STRING_MAP,
    },
}


class LockError(ValueError):
    """The checked-in lock is malformed or contains private material."""


def command_output(command: list[str]) -> str | None:
    """Run a short read-only probe and return stripped stdout."""
    try:
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def read_os_release(path: Path = Path("/etc/os-release")) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        key, separator, value = line.partition("=")
        if separator:
            values[key] = value.strip().strip('"')
    return values


def read_memory_total_kib(path: Path = Path("/proc/meminfo")) -> int | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"^MemTotal:\s+(\d+)\s+kB$", text, re.MULTILINE)
    return int(match.group(1)) if match else None


def parse_nvidia_smi_csv(text: str | None) -> dict[str, Any]:
    rows: list[tuple[str, str, str]] = []
    for line in (text or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and all(parts):
            rows.append((parts[0], parts[1], parts[2]))
    if not rows:
        return {
            "count": 0,
            "name": None,
            "compute_capability": None,
            "driver_version": None,
        }
    names = sorted({row[0] for row in rows})
    drivers = sorted({row[1] for row in rows})
    capabilities = sorted({row[2] for row in rows})
    return {
        "count": len(rows),
        "name": names[0] if len(names) == 1 else names,
        "compute_capability": (
            capabilities[0] if len(capabilities) == 1 else capabilities
        ),
        "driver_version": drivers[0] if len(drivers) == 1 else drivers,
    }


def parse_nvcc_version(text: str | None) -> tuple[str | None, str | None]:
    match = re.search(
        r"release\s+([0-9]+\.[0-9]+),\s+V([0-9]+\.[0-9]+\.[0-9]+)",
        text or "",
    )
    return match.groups() if match else (None, None)


def numeric_cuda_version(value: Any) -> str | None:
    if not isinstance(value, int) or value <= 0:
        return None
    return f"{value // 1000}.{(value % 1000) // 10}"


def numeric_cudnn_version(value: Any) -> str | None:
    if not isinstance(value, int) or value <= 0:
        return None
    return f"{value // 10000}.{(value % 10000) // 100}.{value % 100}"


def probe_cudart_api_version() -> str | None:
    candidates: list[str] = ["libcudart.so.13", "libcudart.so"]
    try:
        distribution = metadata.distribution("nvidia-cuda-runtime")
        for entry in distribution.files or ():
            if entry.name.startswith("libcudart.so"):
                candidates.append(str(distribution.locate_file(entry)))
    except metadata.PackageNotFoundError:
        pass
    for candidate in candidates:
        try:
            library = ctypes.CDLL(candidate)
            function = library.cudaRuntimeGetVersion
            function.argtypes = [ctypes.POINTER(ctypes.c_int)]
            function.restype = ctypes.c_int
            raw = ctypes.c_int()
            if function(ctypes.byref(raw)) == 0:
                return numeric_cuda_version(raw.value)
        except (AttributeError, OSError):
            continue
    return None


def find_nvcc() -> str | None:
    candidates = [
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def distribution_versions(names: list[str]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def system_package_versions(names: list[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        versions[name] = command_output(
            ["dpkg-query", "-W", "-f=${Version}", name]
        )
    return versions


def probe_pytorch() -> tuple[dict[str, Any], str | None, str | None]:
    try:
        import torch
    except (ImportError, OSError, RuntimeError):
        return (
            {
                "runtime_version": None,
                "distribution_version": None,
                "git_version": None,
                "cuda_available": False,
                "cudnn_version": None,
                "cxx11_abi": None,
            },
            None,
            None,
        )

    try:
        cudnn_raw = torch.backends.cudnn.version()
    except (AttributeError, RuntimeError):
        cudnn_raw = None
    abi_probe = getattr(torch, "compiled_with_cxx11_abi", None)
    cxx11_abi = (
        bool(abi_probe())
        if callable(abi_probe)
        else bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", False))
    )
    try:
        dist_version = metadata.version("torch")
    except metadata.PackageNotFoundError:
        dist_version = None
    return (
        {
            "runtime_version": str(torch.__version__),
            "distribution_version": dist_version,
            "git_version": getattr(torch.version, "git_version", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "cudnn_version": numeric_cudnn_version(cudnn_raw),
            "cxx11_abi": cxx11_abi,
        },
        getattr(torch.version, "cuda", None),
        probe_cudart_api_version(),
    )


def probe_environment(lock: dict[str, Any]) -> dict[str, Any]:
    expected = lock["environment"]
    os_release = read_os_release()
    gpu = parse_nvidia_smi_csv(
        command_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    smi_text = command_output(["nvidia-smi"])
    driver_api_match = re.search(
        r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi_text or ""
    )
    nvcc = find_nvcc()
    nvcc_release, nvcc_version = parse_nvcc_version(
        command_output([nvcc, "--version"]) if nvcc else None
    )
    pytorch, torch_cuda, cudart_api = probe_pytorch()
    gcc = command_output(["gcc", "-dumpfullversion"])
    gxx = command_output(["g++", "-dumpfullversion"])
    glibc = command_output(["getconf", "GNU_LIBC_VERSION"])
    if glibc and glibc.startswith("glibc "):
        glibc = glibc.removeprefix("glibc ")

    return {
        "platform": {
            "os_id": os_release.get("ID"),
            "os_version_id": os_release.get("VERSION_ID"),
            "os_pretty_name": os_release.get("PRETTY_NAME"),
            "kernel_release": platform.release(),
            "architecture": platform.machine(),
            "memory_total_kib": read_memory_total_kib(),
            "cgroup_version": (
                2 if Path("/sys/fs/cgroup/cgroup.controllers").is_file() else 1
            ),
        },
        "gpu": gpu,
        "cuda": {
            "driver_api_max": (
                driver_api_match.group(1) if driver_api_match else None
            ),
            "nvcc_release": nvcc_release,
            "nvcc_version": nvcc_version,
            "torch_compiled_version": torch_cuda,
            "cudart_api_version": cudart_api,
        },
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "soabi": sysconfig.get_config_var("SOABI"),
            "pip_version": distribution_versions(["pip"])["pip"],
        },
        "pytorch": pytorch,
        "toolchain": {
            "gcc_version": gcc,
            "gxx_version": gxx,
            "glibc_version": glibc,
        },
        "system_packages": system_package_versions(
            list(expected["system_packages"])
        ),
        "python_packages": distribution_versions(
            list(expected["python_packages"])
        ),
    }


def scan_public_values(value: Any, path: str = "lock") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if SENSITIVE_KEY.search(str(key)):
                raise LockError(f"private field is not allowed: {path}.{key}")
            scan_public_values(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            scan_public_values(child, f"{path}[{index}]")
    elif isinstance(value, str) and PRIVATE_VALUE.search(value):
        raise LockError(f"private value is not allowed at {path}")


def validate_shape(value: Any, shape: Any, path: str = "lock") -> None:
    if shape is STRING_MAP:
        if not isinstance(value, dict) or not value:
            raise LockError(f"{path} must be a non-empty object")
        for key, child in value.items():
            if not isinstance(key, str) or not key or not isinstance(child, str):
                raise LockError(f"{path} must map non-empty names to strings")
        return
    if isinstance(shape, dict):
        if not isinstance(value, dict):
            raise LockError(f"{path} must be an object")
        if set(value) != set(shape):
            missing = sorted(set(shape) - set(value))
            unknown = sorted(set(value) - set(shape))
            raise LockError(
                f"{path} fields differ; missing={missing}, unknown={unknown}"
            )
        for key, child_shape in shape.items():
            validate_shape(value[key], child_shape, f"{path}.{key}")
        return
    if isinstance(shape, list):
        if not isinstance(value, list) or not value:
            raise LockError(f"{path} must be a non-empty list")
        for index, child in enumerate(value):
            validate_shape(child, shape[0], f"{path}[{index}]")
        return
    if type(value) is not shape:
        raise LockError(f"{path} must be {shape.__name__}")


def validate_lock(lock: dict[str, Any]) -> None:
    scan_public_values(lock)
    validate_shape(lock, LOCK_SHAPE)
    if lock["schema_version"] != 1:
        raise LockError("schema_version must be 1")
    if lock["lock_kind"] != "measured-reference":
        raise LockError("lock_kind must be measured-reference")
    if len(set(lock["profiles"])) != len(lock["profiles"]):
        raise LockError("profiles must be unique")
    source = lock["source"]
    if not re.fullmatch(r"[0-9a-f]{40}", source["model"]["revision"]):
        raise LockError("source.model.revision must be a lowercase Git SHA")
    if not re.fullmatch(r"[0-9a-f]{40}", source["deltafin_base_commit"]):
        raise LockError("source.deltafin_base_commit must be a lowercase Git SHA")
    manifest_sha = source["overlays_manifest_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", manifest_sha):
        raise LockError("source.overlays_manifest_sha256 must be lowercase SHA-256")
    expected_overlays = {"deltafin-exact", "deltafin-pruning"}
    trees = source["reconstructed_target_tree_sha256"]
    if set(trees) != expected_overlays:
        raise LockError("source reconstructed targets must name both public overlays")
    if any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in trees.values()):
        raise LockError("source reconstructed target hashes must be lowercase SHA-256")


def load_lock(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LockError(f"could not read environment lock: {error}") from error
    if not isinstance(value, dict):
        raise LockError("environment lock must be a JSON object")
    validate_lock(value)
    return value


def compare_nested(expected: Any, actual: Any, path: str = "environment") -> list[str]:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path}: expected object, observed {actual!r}"]
        errors: list[str] = []
        for key, value in expected.items():
            errors.extend(compare_nested(value, actual.get(key), f"{path}.{key}"))
        return errors
    if expected != actual:
        return [f"{path}: expected {expected!r}, observed {actual!r}"]
    return []


def source_identity_errors(lock: dict[str, Any], root: Path = ROOT) -> list[str]:
    path = root / "overlays" / "manifest.json"
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        return [f"source manifest unavailable: {error}"]
    source = lock["source"]
    errors: list[str] = []
    actual_manifest_sha = hashlib.sha256(raw).hexdigest()
    if actual_manifest_sha != source["overlays_manifest_sha256"]:
        errors.append(
            "overlays/manifest.json SHA-256 mismatch: "
            f"expected {source['overlays_manifest_sha256']}, "
            f"observed {actual_manifest_sha}"
        )
    for name, expected_tree in source["reconstructed_target_tree_sha256"].items():
        record = manifest.get("overlays", {}).get(name, {})
        if record.get("base_commit") != source["deltafin_base_commit"]:
            errors.append(f"{name} base commit mismatch")
        if record.get("sanitized_target_tree_sha256") != expected_tree:
            errors.append(f"{name} reconstructed target tree mismatch")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify this host against the DGX Spark environment lock."
    )
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    try:
        lock = load_lock(args.lock)
    except LockError as error:
        print(f"environment lock error: {error}", file=sys.stderr)
        return 2

    actual = probe_environment(lock)
    source_errors = source_identity_errors(lock)
    environment_errors = compare_nested(lock["environment"], actual)
    result = {
        "source_identity_match": not source_errors,
        "environment_match": not environment_errors,
        "model_checkpoint": (
            f"{lock['source']['model']['repository']}@"
            f"{lock['source']['model']['revision']}"
        ),
        "model_files_checked": False,
        "mismatches": [*source_errors, *environment_errors],
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            "source identity: "
            + ("PASS" if result["source_identity_match"] else "FAIL")
        )
        print(
            "DGX Spark environment: "
            + ("PASS" if result["environment_match"] else "FAIL")
        )
        print(f"model checkpoint: {result['model_checkpoint']}")
        print("model files: NOT CHECKED (checkpoint identity only)")
        for mismatch in result["mismatches"]:
            print(f"- {mismatch}")
    return 0 if result["source_identity_match"] and result["environment_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
