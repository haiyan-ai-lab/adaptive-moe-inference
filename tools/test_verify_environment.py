#!/usr/bin/env python3
"""GPU-free tests for the public DGX Spark environment verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import verify_environment as verifier


REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_TEMPLATE = json.loads(
    (REPO_ROOT / "environment-lock.json").read_text(encoding="utf-8")
)
BASE = LOCK_TEMPLATE["source"]["deltafin_base_commit"]
TREES = {
    "deltafin-exact": "a" * 64,
    "deltafin-pruning": "b" * 64,
}


def make_lock(manifest_sha: str = "c" * 64) -> dict:
    lock = json.loads(json.dumps(LOCK_TEMPLATE))
    lock["source"]["overlays_manifest_sha256"] = manifest_sha
    lock["source"]["reconstructed_target_tree_sha256"] = dict(TREES)
    return lock


class ParserTests(unittest.TestCase):
    def test_parse_nvidia_smi_csv(self) -> None:
        parsed = verifier.parse_nvidia_smi_csv(
            "NVIDIA GB10, 580.173.02, 12.1\n"
        )
        self.assertEqual(parsed["count"], 1)
        self.assertEqual(parsed["name"], "NVIDIA GB10")
        self.assertEqual(parsed["compute_capability"], "12.1")

    def test_parse_nvcc_version(self) -> None:
        text = "Cuda compilation tools, release 13.0, V13.0.88"
        self.assertEqual(
            verifier.parse_nvcc_version(text),
            ("13.0", "13.0.88"),
        )

    def test_numeric_versions(self) -> None:
        self.assertEqual(verifier.numeric_cuda_version(13000), "13.0")
        self.assertEqual(verifier.numeric_cudnn_version(91900), "9.19.0")


class LockTests(unittest.TestCase):
    def test_rejects_private_key_name(self) -> None:
        lock = make_lock()
        lock["environment"]["api_password"] = "not-a-real-secret"
        with self.assertRaisesRegex(verifier.LockError, "private field"):
            verifier.validate_lock(lock)

    def test_rejects_token_key_without_rejecting_tokenizers(self) -> None:
        lock = make_lock()
        lock["environment"]["python_packages"] = {"tokenizers": "0.22.2"}
        verifier.validate_lock(lock)
        lock["environment"]["api_token"] = "not-a-real-token"
        with self.assertRaisesRegex(verifier.LockError, "private field"):
            verifier.validate_lock(lock)

    def test_rejects_private_path_value(self) -> None:
        lock = make_lock()
        lock["environment"]["venv"] = "/home/example/venv"
        with self.assertRaisesRegex(verifier.LockError, "private value"):
            verifier.validate_lock(lock)

    def test_rejects_missing_nested_field_without_key_error(self) -> None:
        lock = make_lock()
        del lock["environment"]["python"]["version"]
        with self.assertRaisesRegex(verifier.LockError, "missing"):
            verifier.validate_lock(lock)

    def test_reports_nested_mismatch(self) -> None:
        errors = verifier.compare_nested(
            {"python": {"version": "3.12.3"}},
            {"python": {"version": "3.12.4"}},
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("environment.python.version", errors[0])

    def test_source_identity_matches_manifest(self) -> None:
        manifest = {
            "overlays": {
                name: {
                    "base_commit": BASE,
                    "sanitized_target_tree_sha256": tree,
                }
                for name, tree in TREES.items()
            }
        }
        raw = json.dumps(manifest).encode("utf-8")
        lock = make_lock(hashlib.sha256(raw).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "overlays").mkdir()
            (root / "overlays" / "manifest.json").write_bytes(raw)
            self.assertEqual(verifier.source_identity_errors(lock, root), [])

    def test_source_identity_rejects_tamper(self) -> None:
        lock = make_lock()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "overlays").mkdir()
            (root / "overlays" / "manifest.json").write_text(
                "{}", encoding="utf-8"
            )
            errors = verifier.source_identity_errors(lock, root)
            self.assertTrue(any("SHA-256 mismatch" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
