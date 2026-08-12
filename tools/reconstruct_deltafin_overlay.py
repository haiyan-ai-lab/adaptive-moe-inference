#!/usr/bin/env python3
"""Reconstruct and verify one published Deltafin handoff overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "overlays" / "manifest.json"


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def safe_relative_path(value: str) -> Path:
    path = Path(value)
    if not value or path == Path(".") or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe manifest path: {value}")
    return path


def regular_files(root: Path) -> list[Path]:
    paths = sorted(path for path in root.rglob("*") if ".git" not in path.parts)
    symlinks = [path for path in paths if path.is_symlink()]
    if symlinks:
        relative = symlinks[0].relative_to(root)
        raise ValueError(f"symlink is not allowed in a published tree: {relative}")
    return [path for path in paths if path.is_file()]


def tree_sha256(root: Path) -> str:
    """Hash sorted path, normalized executable mode and file SHA-256 tuples."""
    digest = hashlib.sha256()
    for path in regular_files(root):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        mode = b"755" if path.stat().st_mode & 0o111 else b"644"
        file_digest = hashlib.sha256(path.read_bytes()).digest()
        digest.update(relative)
        digest.update(b"\0")
        digest.update(mode)
        digest.update(b"\0")
        digest.update(file_digest)
    return digest.hexdigest()


def verify_overlay(source: Path, record: dict[str, Any]) -> None:
    files = regular_files(source)
    actual_files = len(files)
    actual_bytes = sum(path.stat().st_size for path in files)
    actual_hash = tree_sha256(source)
    expected_files = record["overlay_files"]
    expected_bytes = record["overlay_bytes"]
    expected_hash = record["sanitized_overlay_tree_sha256"]
    if actual_files != expected_files:
        raise RuntimeError(
            f"overlay file-count mismatch: expected {expected_files}, got {actual_files}"
        )
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"overlay byte-count mismatch: expected {expected_bytes}, got {actual_bytes}"
        )
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"overlay tree hash mismatch: expected {expected_hash}, got {actual_hash}"
        )


def copy_overlay(source: Path, destination: Path) -> None:
    regular_files(source)
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def reconstruct(name: str, destination: Path, manifest: dict[str, Any]) -> str:
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")

    upstream = manifest["upstream"]["url"]
    record = manifest["overlays"][name]
    base = record["base_commit"]
    overlay = ROOT / "overlays" / name
    verify_overlay(overlay, record)

    run(["git", "clone", "--no-checkout", upstream, str(destination)])
    run(["git", "-C", str(destination), "fetch", "origin", base])
    run(["git", "-C", str(destination), "checkout", "--detach", base])
    copy_overlay(overlay, destination)

    for value in record.get("deleted_paths", []):
        target = destination / safe_relative_path(value)
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()

    actual = tree_sha256(destination)
    expected = record["sanitized_target_tree_sha256"]
    if actual != expected:
        raise RuntimeError(
            f"tree hash mismatch for {name}: expected {expected}, got {actual}"
        )
    return actual


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser()
    parser.add_argument("overlay", choices=tuple(sorted(manifest["overlays"])))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    actual = reconstruct(args.overlay, args.destination, manifest)
    print(
        json.dumps(
            {
                "overlay": args.overlay,
                "destination": str(args.destination),
                "tree_sha256": actual,
                "verified": True,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, KeyError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
