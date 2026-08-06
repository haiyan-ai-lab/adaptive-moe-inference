#!/usr/bin/env python3
"""CPU-only behavior tests for exact speculative oracle manifests."""
import copy
import hashlib
import json
import pathlib
import sys
import tempfile
import unittest


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import spec_exact_oracle as oracle  # noqa: E402


class SpecExactOracleTests(unittest.TestCase):
    @staticmethod
    def exact_observations(manifest):
        return [
            {
                "case_id": case["case_id"],
                "verify_tokens": case["verify_tokens"],
                "requested_d": case["draft_count"],
                "actual_d": case["draft_count"],
                "actual_verify_t": case["verify_tokens"],
                "pending_token_id": case["pending_token_id"],
                "draft_token_ids": case["draft_token_ids"],
                "draft_sha256": "sha256:" + hashlib.sha256(
                    json.dumps(
                        case["draft_token_ids"], separators=(",", ":")
                    ).encode("ascii")
                ).hexdigest(),
                "accepted_drafts": case["expected_accepted_drafts"],
                "keep": len(case["expected_emitted_token_ids"]),
                "emitted_token_ids": case["expected_emitted_token_ids"],
                "rollback_mode": "replay",
                "rollback_executed": (
                    "none" if case["mismatch_index"] is None else "replay"
                ),
                "capture_required": True,
                "capture_complete": True,
                "cache_complete": True,
                "case_used_count": 1,
                "tail_token_id": case["tail_assertion"]["token_id"],
                "tail_token_ids": case["expected_tail_token_ids"],
                "completion_token_ids": manifest["reference"]["token_ids"],
                "completion_text": manifest["reference"]["text"],
            }
            for case in manifest["cases"]
        ]

    def test_manifest_covers_every_verify_width_and_outcome(self):
        manifest = oracle.build_manifest(
            {"token_ids": list(range(10, 30)), "text": "reference text"}
        )

        self.assertEqual(
            [
                (case["verify_tokens"], case["draft_count"], case["outcome"])
                for case in manifest["cases"]
            ],
            [
                (verify_tokens, verify_tokens - 1, outcome)
                for verify_tokens in (2, 4, 8)
                for outcome in ("full", "miss0", "mid", "last")
            ],
        )

    def test_cases_encode_longest_prefix_plus_target_tail(self):
        manifest = oracle.build_manifest(
            {"token_ids": list(range(10, 30)), "text": "reference text"}
        )
        cases = {case["case_id"]: case for case in manifest["cases"]}

        expected = {
            "t4-full": (None, 3, [11, 12, 13], [11, 12, 13, 14], 14, "bonus"),
            "t4-miss0": (0, 0, None, [11], 11, "mismatch"),
            "t4-mid": (1, 1, None, [11, 12], 12, "mismatch"),
            "t4-last": (2, 2, None, [11, 12, 13], 13, "mismatch"),
        }
        for case_id, (
            mismatch_index,
            accepted,
            exact_drafts,
            emitted,
            tail,
            tail_kind,
        ) in expected.items():
            case = cases[case_id]
            self.assertEqual(case["pending_token_id"], 10)
            self.assertEqual(case["target_token_ids"], [11, 12, 13, 14])
            self.assertEqual(case["mismatch_index"], mismatch_index)
            self.assertEqual(case["expected_accepted_drafts"], accepted)
            self.assertEqual(case["expected_emitted_token_ids"], emitted)
            self.assertEqual(case["tail_assertion"]["token_id"], tail)
            self.assertEqual(case["tail_assertion"]["kind"], tail_kind)
            if exact_drafts is not None:
                self.assertEqual(case["draft_token_ids"], exact_drafts)
            else:
                self.assertEqual(
                    case["draft_token_ids"][:accepted],
                    case["target_token_ids"][:accepted],
                )
                self.assertNotEqual(
                    case["draft_token_ids"][accepted],
                    case["target_token_ids"][accepted],
                )

    def test_manifest_validation_rejects_a_changed_tail(self):
        reference = {"token_ids": list(range(10, 30)), "text": "reference text"}
        manifest = oracle.build_manifest(reference)

        self.assertEqual(manifest["schema"], oracle.MANIFEST_SCHEMA)
        self.assertEqual(
            manifest["manifest_id"],
            oracle.build_manifest(reference)["manifest_id"],
        )
        self.assertEqual(oracle.validate_manifest(manifest), manifest)

        changed = copy.deepcopy(manifest)
        changed["cases"][0]["tail_assertion"]["token_id"] += 1
        with self.assertRaisesRegex(
            oracle.ManifestError,
            r"cases\.t2-full\.tail_assertion\.token_id",
        ):
            oracle.validate_manifest(changed)

    def test_exact_case_results_pass_comparison(self):
        manifest = oracle.build_manifest(
            {"token_ids": list(range(10, 30)), "text": "reference text"}
        )
        observations = self.exact_observations(manifest)

        results = oracle.build_results(manifest, observations)
        report = oracle.compare_results(manifest, results)

        self.assertEqual(results["schema"], oracle.RESULTS_SCHEMA)
        self.assertEqual(results["manifest_id"], manifest["manifest_id"])
        self.assertEqual(
            report,
            {
                "schema": oracle.COMPARISON_SCHEMA,
                "manifest_id": manifest["manifest_id"],
                "ok": True,
                "checked_cases": 12,
                "mismatches": [],
            },
        )

    def test_manifest_reserves_eight_reference_tokens_after_each_case(self):
        manifest = oracle.build_manifest(
            {"token_ids": list(range(10, 27)), "text": "reference text"}
        )
        cases = {case["case_id"]: case for case in manifest["cases"]}

        self.assertEqual(
            cases["t8-full"]["expected_tail_token_ids"],
            list(range(19, 27)),
        )
        self.assertEqual(
            cases["t8-miss0"]["expected_tail_token_ids"],
            list(range(12, 20)),
        )
        with self.assertRaisesRegex(
            oracle.ManifestError, "at least 17 ordered tokens"
        ):
            oracle.build_manifest(
                {"token_ids": list(range(10, 26)), "text": "too short"}
            )

    def test_runtime_case_supplies_exactly_one_manifest_draft(self):
        manifest = oracle.build_manifest(
            {"token_ids": list(range(10, 30)), "text": "reference text"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            runtime = oracle.load_case(
                path,
                "t4-mid",
                rollback="replay",
                vocab_size=oracle.DEFAULT_VOCAB_SIZE,
            )

        expected_draft = next(
            case["draft_token_ids"]
            for case in manifest["cases"]
            if case["case_id"] == "t4-mid"
        )
        self.assertEqual(runtime.draft([10], 3), expected_draft)
        self.assertEqual(runtime.draft([10], 3), [])
        self.assertEqual(
            runtime.status(),
            {
                "manifest_id": manifest["manifest_id"],
                "case_id": "t4-mid",
                "rollback": "replay",
                "verify_t": 4,
                "requested_d": 3,
                "expected_accepted_drafts": 1,
                "expected_emitted_token_ids": [11, 12],
                "expected_tail_token_ids": list(range(13, 21)),
                "expected_completion_token_ids": list(range(10, 30)),
                "expected_completion_text": "reference text",
                "input_sha256": None,
                "exactness_config_sha256": None,
                "used": True,
            },
        )

    def test_runtime_request_is_bound_before_target_forward(self):
        exactness = {
            "dtype": "torch.float32",
            "top_k": 16,
            "rollback": "replay",
        }
        reference = {
            "token_ids": list(range(10, 30)),
            "text": "reference text",
            "input_token_ids": [101, 102],
            "chat": True,
            "exactness_config": exactness,
        }
        manifest = oracle.build_manifest(reference)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            runtime = oracle.load_case(
                path, "t4-mid", "replay", oracle.DEFAULT_VOCAB_SIZE
            )

        runtime.validate_request(
            [101, 102], chat=True, max_new=20, exactness_config=exactness
        )
        expected_draft = next(
            case["draft_token_ids"] for case in manifest["cases"]
            if case["case_id"] == "t4-mid"
        )
        self.assertEqual(runtime.draft([101, 102, 10], 3), expected_draft)
        status = runtime.status()
        self.assertTrue(status["input_sha256"].startswith("sha256:"))
        self.assertTrue(
            status["exactness_config_sha256"].startswith("sha256:")
        )

        for kwargs, error in (
            ({"input_token_ids": [101], "chat": True, "max_new": 20,
              "exactness_config": exactness}, "input token exact mismatch"),
            ({"input_token_ids": [101, 102], "chat": False, "max_new": 20,
              "exactness_config": exactness}, "chat mode exact mismatch"),
            ({"input_token_ids": [101, 102], "chat": True, "max_new": 19,
              "exactness_config": exactness}, "max_new exact mismatch"),
            ({"input_token_ids": [101, 102], "chat": True, "max_new": 20,
              "exactness_config": {"top_k": 8}}, "exactness config mismatch"),
        ):
            fresh = oracle.RuntimeCase(
                manifest,
                next(case for case in manifest["cases"]
                     if case["case_id"] == "t4-mid"),
                "replay",
            )
            with self.assertRaisesRegex(oracle.RuntimeCaseError, error):
                fresh.validate_request(**kwargs)

    def test_runtime_case_rejects_different_runtime_contracts_before_use(self):
        manifest = oracle.build_manifest(
            {"token_ids": list(range(10, 30)), "text": "reference text"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(
                oracle.RuntimeCaseError, "rollback must be replay or rerun"
            ):
                oracle.load_case(path, "t4-mid", "copy", oracle.DEFAULT_VOCAB_SIZE)
            with self.assertRaisesRegex(
                oracle.RuntimeCaseError, "vocab_size exact mismatch"
            ):
                oracle.load_case(path, "t4-mid", "replay", 100)
            with self.assertRaisesRegex(
                oracle.RuntimeCaseError, "unknown exact-spec case_id"
            ):
                oracle.load_case(
                    path, "t4-unknown", "replay", oracle.DEFAULT_VOCAB_SIZE
                )

            wrong_depth = oracle.load_case(
                path, "t4-mid", "rerun", oracle.DEFAULT_VOCAB_SIZE
            )
            with self.assertRaisesRegex(
                oracle.RuntimeCaseError, "requested depth exact mismatch"
            ):
                wrong_depth.draft([10], 2)
            self.assertFalse(wrong_depth.status()["used"])
            self.assertEqual(len(wrong_depth.draft([10], 3)), 3)

            wrong_pending = oracle.load_case(
                path, "t4-mid", "rerun", oracle.DEFAULT_VOCAB_SIZE
            )
            with self.assertRaisesRegex(
                oracle.RuntimeCaseError, "pending token exact mismatch"
            ):
                wrong_pending.draft([9], 3)
            self.assertFalse(wrong_pending.status()["used"])

    def test_reference_json_accepts_canonical_and_completion_field_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            canonical_path = pathlib.Path(tmp) / "canonical.json"
            completion_path = pathlib.Path(tmp) / "completion.json"
            canonical_path.write_text(
                json.dumps({"token_ids": list(range(20)), "text": "canonical"}),
                encoding="utf-8",
            )
            completion_path.write_text(
                json.dumps(
                    {
                        "completion_token_ids": list(range(20)),
                        "completion_text": "bench output",
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                oracle.load_reference(canonical_path),
                {"token_ids": list(range(20)), "text": "canonical"},
            )
            self.assertEqual(
                oracle.load_reference(completion_path),
                {"token_ids": list(range(20)), "text": "bench output"},
            )

    def test_cli_writes_manifest_and_exact_comparison_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            reference_path = root / "reference.json"
            manifest_path = root / "manifest.json"
            results_path = root / "results.json"
            report_path = root / "report.json"
            reference_path.write_text(
                json.dumps(
                    {
                        "completion_token_ids": list(range(10, 30)),
                        "completion_text": "reference text",
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                oracle.main(
                    [
                        "manifest",
                        "--reference",
                        str(reference_path),
                        "--output",
                        str(manifest_path),
                        "--vocab-size",
                        "100",
                    ]
                ),
                0,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(oracle.validate_manifest(manifest), manifest)

            results = oracle.build_results(
                manifest, self.exact_observations(manifest)
            )
            results_path.write_text(json.dumps(results), encoding="utf-8")
            self.assertEqual(
                oracle.main(
                    [
                        "compare",
                        "--manifest",
                        str(manifest_path),
                        "--results",
                        str(results_path),
                        "--output",
                        str(report_path),
                    ]
                ),
                0,
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])

            results["cases"][0]["tail_token_ids"][0] += 1
            results_path.write_text(json.dumps(results), encoding="utf-8")
            self.assertEqual(
                oracle.main(
                    [
                        "compare",
                        "--manifest",
                        str(manifest_path),
                        "--results",
                        str(results_path),
                        "--output",
                        str(report_path),
                    ]
                ),
                1,
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                report["mismatches"][0]["path"],
                "cases.t2-full.tail_token_ids",
            )

    def test_comparison_reports_exact_token_paths(self):
        manifest = oracle.build_manifest(
            {"token_ids": list(range(10, 30)), "text": "reference text"}
        )
        observations = self.exact_observations(manifest)
        observations[-1]["completion_token_ids"] = list(
            observations[-1]["completion_token_ids"]
        )
        observations[-1]["completion_token_ids"][5] = 999
        observations[-1]["tail_token_ids"] = list(
            observations[-1]["tail_token_ids"]
        )
        observations[-1]["tail_token_ids"][0] = 998

        report = oracle.compare_results(
            manifest, oracle.build_results(manifest, observations)
        )

        self.assertFalse(report["ok"])
        self.assertEqual(
            [mismatch["path"] for mismatch in report["mismatches"]],
            [
                "cases.t8-last.tail_token_ids",
                "cases.t8-last.completion_token_ids",
            ],
        )
        self.assertTrue(
            all(
                "exact mismatch" in mismatch["message"]
                for mismatch in report["mismatches"]
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
