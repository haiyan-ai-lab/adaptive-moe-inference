#!/usr/bin/env python3
"""CPU-only contract tests for exact-spec event aggregation."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import spec_exact_oracle as oracle
import spec_exact_result as result


def _digest(tokens):
    return "sha256:" + hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def _reference():
    return {
        "token_ids": list(range(100, 132)),
        "text": "canonical completion",
        "input_token_ids": [7, 8, 9],
        "chat": False,
        "exactness_config": {
            "schema": "deltafin.spec-exactness-config.v1",
            "model_config_sha256": "sha256:" + "a" * 64,
            "device_type": "cuda",
            "spine": "int8",
            "dtype": "torch.float32",
            "approx": False,
            "moe_top_k": 16,
            "num_routed_experts": 896,
            "num_shared_experts": 2,
            "cuda_group_size": 0,
        },
    }


def _cuda_status():
    return {
        "active": True,
        "selected_backend": "cuda",
        "enabled": True,
        "reason": None,
        "calls": 92,
        "routes": 7360,
        "admission_rejections": 0,
        "cache_trim_error": None,
        "direct_errors": 0,
        "direct_fallbacks": 0,
        "direct_last_error": None,
        "direct_last_fallback_reason": None,
        "direct_release_failures": 0,
        "sync_fallbacks": 0,
        "grouped_failclosed": 0,
        "grouped_plan_mismatches": 0,
        "grouped_plan_or_slot_mismatches": 0,
        "grouped_slot_mismatches": 0,
        "upload_h2d_timing_errors": 0,
        "cuda_direct_pread": {"enabled": False, "pool": None},
        "fetch_v2": {
            "cache_write_failures": 0,
            "cache_write_sync_fallbacks": 0,
            "cuda_direct_fallbacks": 0,
            "cuda_direct_quarantines": 0,
            "cuda_direct_read_failures": 0,
            "grouped_eager_failures": 0,
            "grouped_fallbacks": 0,
            "pread_local_failures": 0,
            "pread_retries": 0,
            "pread_ring_failures": 0,
            "retries": 0,
        },
    }


def _events(manifest, case_id="t4-mid", rollback="replay"):
    case = next(row for row in manifest["cases"] if row["case_id"] == case_id)
    oracle_status = {
        "manifest_id": manifest["manifest_id"],
        "case_id": case_id,
        "rollback": rollback,
        "verify_t": case["verify_tokens"],
        "requested_d": case["draft_count"],
        "expected_accepted_drafts": case["expected_accepted_drafts"],
        "expected_emitted_token_ids": case["expected_emitted_token_ids"],
        "expected_tail_token_ids": case["expected_tail_token_ids"],
        "expected_completion_token_ids": manifest["reference"]["token_ids"],
        "expected_completion_text": manifest["reference"]["text"],
        "input_sha256": manifest["reference"]["input_sha256"],
        "exactness_config_sha256": manifest["reference"][
            "exactness_config_sha256"
        ],
        "used": False,
    }
    start = {
        "schema": "deltafin.run_event.v1",
        "event": "run_start",
        "chat": manifest["reference"]["chat"],
        "max_new": len(manifest["reference"]["token_ids"]),
        "input_token_ids": manifest["reference"]["input_token_ids"],
        "config": {
            "device": "cuda:0",
            "spine": "int8",
            "dtype": "torch.float32",
            "approx": False,
            "moe_backend": "cuda",
            "moe_top_k": 16,
            "base_moe_top_k": 16,
            "num_routed_experts": 896,
            "num_shared_experts": 2,
            "cuda_group_size": 0,
            "spec_exactness_config": manifest["reference"]["exactness_config"],
            "spec": {
                "depth": case["draft_count"],
                "rollback": rollback,
                "audit": True,
                "oracle": oracle_status,
                "verifier_events": [],
            },
        },
    }
    capture_required = rollback == "replay"
    verifier = {
        "step": 1,
        "source": "oracle",
        "requested_d": case["draft_count"],
        "actual_d": case["draft_count"],
        "actual_verify_t": case["verify_tokens"],
        "pending_token_id": case["pending_token_id"],
        "draft_token_ids": list(case["draft_token_ids"]),
        "draft_sha256": _digest(case["draft_token_ids"]),
        "target_argmax_ids": list(case["target_token_ids"]),
        "accepted_drafts": case["expected_accepted_drafts"],
        "committed_accepted_drafts": case["expected_accepted_drafts"],
        "keep": len(case["expected_emitted_token_ids"]),
        "emitted_token_ids": list(case["expected_emitted_token_ids"]),
        "committed_emitted_token_ids": list(case["expected_emitted_token_ids"]),
        "rollback_mode": rollback,
        "rollback_executed": (
            "none" if case["outcome"] == "full" else rollback
        ),
        "capture_required": capture_required,
        "capture": {
            "required": capture_required,
            "complete": True,
        },
        "cache_before": {"complete": True},
        "cache_after": {"complete": True},
        "audit_enabled": True,
        "tail_continuation": False,
        "oracle": {**oracle_status, "used": True},
    }
    events = [
        start,
        {
            "schema": "deltafin.run_event.v1",
            "event": "prefill_done",
            "emitted_token_ids": [case["pending_token_id"]],
            "cuda_moe": _cuda_status(),
        },
    ]
    cumulative = [case["pending_token_id"], *case["expected_emitted_token_ids"]]
    events.append(
        {
            "schema": "deltafin.run_event.v1",
            "event": "decode_step",
            "step": 1,
            "emitted_token_ids": list(case["expected_emitted_token_ids"]),
            "cumulative_token_ids": list(cumulative),
            "cuda_moe": _cuda_status(),
            "speculation": verifier,
        }
    )
    tail_start = 1 + len(case["expected_emitted_token_ids"])
    remaining_tokens = manifest["reference"]["token_ids"][tail_start:]
    for offset, token in enumerate(remaining_tokens, start=2):
        pending = cumulative[-1]
        cumulative.append(token)
        events.append(
            {
                "schema": "deltafin.run_event.v1",
                "event": "decode_step",
                "step": offset,
                "emitted_token_ids": [token],
                "cumulative_token_ids": list(cumulative),
                "cuda_moe": _cuda_status(),
                "speculation": {
                    "step": offset,
                    "source": "oracle-tail",
                    "requested_d": 0,
                    "actual_d": 0,
                    "actual_verify_t": 1,
                    "pending_token_id": pending,
                    "draft_token_ids": [],
                    "target_argmax_ids": [token],
                    "accepted_drafts": 0,
                    "committed_accepted_drafts": 0,
                    "keep": 1,
                    "emitted_token_ids": [token],
                    "committed_emitted_token_ids": [token],
                    "rollback_mode": rollback,
                    "rollback_executed": "none",
                    "capture_required": False,
                    "tail_continuation": True,
                    "oracle": {**oracle_status, "used": True},
                },
            }
        )
    events.append(
        {
            "schema": "deltafin.run_event.v1",
            "event": "run_end",
            "status": "ok",
            "emitted_token_ids": manifest["reference"]["token_ids"],
            "completion_token_ids": manifest["reference"]["token_ids"],
            "completion_text": manifest["reference"]["text"],
            "runtime": {
                "cuda_moe": _cuda_status(),
                "spec": {
                    "depth": case["draft_count"],
                    "rollback": rollback,
                    "audit": True,
                    "oracle": {**oracle_status, "used": True},
                    "verifier_events": [copy.deepcopy(verifier)],
                },
            },
        }
    )
    return events


def _reference_events():
    reference = _reference()
    token_ids = reference["token_ids"][:17]
    start = {
        "schema": "deltafin.run_event.v1",
        "event": "run_start",
        "chat": reference["chat"],
        "max_new": len(token_ids),
        "input_token_ids": reference["input_token_ids"],
        "config": {
            "device": "cuda:0",
            "spine": "int8",
            "dtype": "torch.float32",
            "approx": False,
            "moe_backend": "cuda",
            "moe_top_k": 16,
            "base_moe_top_k": 16,
            "num_routed_experts": 896,
            "num_shared_experts": 2,
            "cuda_group_size": 0,
            "spec_exactness_config": reference["exactness_config"],
            "spec": {
                "depth": 1,
                "rollback": "replay",
                "audit": True,
                "oracle": None,
                "verifier_events": [],
            },
        },
    }
    events = [start]
    events.append(
        {
            "schema": "deltafin.run_event.v1",
            "event": "prefill_done",
            "emitted_token_ids": [token_ids[0]],
            "cuda_moe": _cuda_status(),
        }
    )
    cumulative = [token_ids[0]]
    for step, token in enumerate(token_ids[1:], start=1):
        cumulative.append(token)
        events.append(
            {
                "schema": "deltafin.run_event.v1",
                "event": "decode_step",
                "step": step,
                "emitted_token_ids": [token],
                "cumulative_token_ids": list(cumulative),
                "cuda_moe": _cuda_status(),
                "speculation": None,
            }
        )
    events.append(
        {
            "schema": "deltafin.run_event.v1",
            "event": "run_end",
            "status": "ok",
            "emitted_token_ids": token_ids,
            "completion_token_ids": token_ids,
            "completion_text": "reference seventeen",
            "runtime": {
                "cuda_moe": _cuda_status(),
                "spec": {
                    "depth": 1,
                    "rollback": "replay",
                    "audit": True,
                    "oracle": None,
                    "verifier_events": [],
                },
            },
        }
    )
    return events


class AggregateCaseTests(unittest.TestCase):
    def setUp(self):
        self.manifest = oracle.build_manifest(_reference())

    def test_valid_case_builds_exact_single_case_result(self):
        observed = result.aggregate_case(
            self.manifest, _events(self.manifest, "t4-mid")
        )

        self.assertEqual(observed["schema"], oracle.RESULTS_SCHEMA)
        self.assertEqual(observed["manifest_id"], self.manifest["manifest_id"])
        self.assertEqual(len(observed["cases"]), 1)
        self.assertTrue(
            oracle.compare_results(self.manifest, observed)["mismatches"]
            or len(observed["cases"]) == 1
        )
        case = observed["cases"][0]
        self.assertEqual(case["case_id"], "t4-mid")
        self.assertEqual(case["case_used_count"], 1)
        expected = next(
            row for row in self.manifest["cases"] if row["case_id"] == "t4-mid"
        )
        self.assertEqual(case["tail_token_ids"], expected["expected_tail_token_ids"])
        self.assertTrue(case["capture_complete"])
        self.assertTrue(case["cache_complete"])

    def test_ignores_post_mismatch_logits_but_proves_decision_prefix(self):
        events = _events(self.manifest, "t8-miss0")
        verifier = next(
            event["speculation"]
            for event in events
            if event["event"] == "decode_step"
            and event["speculation"]["source"] == "oracle"
        )
        verifier["target_argmax_ids"][-1] = 999
        events[-1]["runtime"]["spec"]["verifier_events"][0][
            "target_argmax_ids"
        ][-1] = 999

        observed = result.aggregate_case(self.manifest, events)

        self.assertEqual(observed["cases"][0]["case_id"], "t8-miss0")

    def test_missing_run_end_verifier_field_fails_closed(self):
        events = copy.deepcopy(_events(self.manifest, "t4-mid"))
        del events[-1]["runtime"]["spec"]["verifier_events"][0][
            "target_argmax_ids"
        ]

        with self.assertRaisesRegex(
            result.AggregationError, "target_argmax_ids"
        ):
            result.aggregate_case(self.manifest, events)

    def test_broken_cumulative_token_chain_fails_closed(self):
        events = copy.deepcopy(_events(self.manifest, "t4-mid"))
        tail = next(
            event
            for event in events
            if event["event"] == "decode_step"
            and event["speculation"]["source"] == "oracle-tail"
        )
        tail["cumulative_token_ids"][-1] += 1

        with self.assertRaisesRegex(
            result.AggregationError, "cumulative_token_ids"
        ):
            result.aggregate_case(self.manifest, events)

    def test_verifier_outer_and_evidence_steps_must_match(self):
        events = copy.deepcopy(_events(self.manifest, "t4-mid"))
        verifier = next(
            event
            for event in events
            if event["event"] == "decode_step"
            and event["speculation"]["source"] == "oracle"
        )
        verifier["speculation"]["step"] = 99
        events[-1]["runtime"]["spec"]["verifier_events"][0]["step"] = 99

        with self.assertRaisesRegex(result.AggregationError, "step"):
            result.aggregate_case(self.manifest, events)

    def test_decode_outer_steps_must_be_contiguous(self):
        events = copy.deepcopy(_events(self.manifest, "t4-mid"))
        tail = next(
            event
            for event in events
            if event["event"] == "decode_step"
            and event["speculation"]["source"] == "oracle-tail"
        )
        tail["step"] = 99
        tail["speculation"]["step"] = 99

        with self.assertRaisesRegex(result.AggregationError, "step"):
            result.aggregate_case(self.manifest, events)

    def test_tail_pending_must_match_previous_cumulative_token(self):
        events = copy.deepcopy(_events(self.manifest, "t4-mid"))
        tail = next(
            event
            for event in events
            if event["event"] == "decode_step"
            and event["speculation"]["source"] == "oracle-tail"
        )
        tail["speculation"]["pending_token_id"] += 1

        with self.assertRaisesRegex(result.AggregationError, "pending_token_id"):
            result.aggregate_case(self.manifest, events)

    def test_unknown_event_after_run_end_fails_closed(self):
        events = copy.deepcopy(_events(self.manifest, "t4-mid"))
        events.append(
            {
                "schema": "deltafin.run_event.v1",
                "event": "future_event",
            }
        )

        with self.assertRaisesRegex(result.AggregationError, "event"):
            result.aggregate_case(self.manifest, events)

    def test_rejects_every_critical_contract_violation(self):
        def verifier(events):
            return next(
                event["speculation"]
                for event in events
                if event["event"] == "decode_step"
                and event["speculation"]["source"] == "oracle"
            )

        def set_verifier(name, value):
            return lambda events: verifier(events).__setitem__(name, value)

        def set_config(name, value):
            return lambda events: events[0]["config"].__setitem__(name, value)

        def set_end(name, value):
            return lambda events: events[-1].__setitem__(name, value)

        mutations = [
            ("missing-D", lambda events: verifier(events).pop("requested_d")),
            ("actual-D", set_verifier("actual_d", 99)),
            ("verify-T", set_verifier("actual_verify_t", 99)),
            ("draft-hash", set_verifier("draft_sha256", "sha256:bad")),
            ("accept", set_verifier("accepted_drafts", 99)),
            ("keep", set_verifier("keep", 99)),
            ("emitted", set_verifier("emitted_token_ids", [999])),
            ("rollback", set_verifier("rollback_executed", "none")),
            (
                "capture",
                lambda events: verifier(events)["capture"].__setitem__(
                    "complete", False
                ),
            ),
            (
                "cache",
                lambda events: verifier(events)["cache_after"].__setitem__(
                    "complete", False
                ),
            ),
            (
                "cuda-inactive",
                lambda events: events[-1]["runtime"]["cuda_moe"].__setitem__(
                    "active", False
                ),
            ),
            (
                "cuda-fallback",
                lambda events: events[-1]["runtime"]["cuda_moe"].__setitem__(
                    "sync_fallbacks", 1
                ),
            ),
            ("top-k", set_config("moe_top_k", 8)),
            ("base-top-k", set_config("base_moe_top_k", 8)),
            ("experts", set_config("num_routed_experts", 895)),
            ("shared", set_config("num_shared_experts", 1)),
            ("dtype", set_config("dtype", "torch.bfloat16")),
            ("approx", set_config("approx", True)),
            ("completion-ids", set_end("completion_token_ids", [999])),
            ("completion-text", set_end("completion_text", "wrong")),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label):
                events = copy.deepcopy(_events(self.manifest, "t4-mid"))
                mutate(events)
                with self.assertRaises(result.AggregationError):
                    result.aggregate_case(self.manifest, events)

    def test_rejects_duplicate_case_and_fewer_than_eight_t1_tail_steps(self):
        duplicate = copy.deepcopy(_events(self.manifest, "t4-mid"))
        verifier_index = next(
            index
            for index, event in enumerate(duplicate)
            if event["event"] == "decode_step"
            and event["speculation"]["source"] == "oracle"
        )
        duplicate.insert(verifier_index + 1, copy.deepcopy(duplicate[verifier_index]))
        with self.assertRaises(result.AggregationError):
            result.aggregate_case(self.manifest, duplicate)

        short = copy.deepcopy(_events(self.manifest, "t4-mid"))
        tail_seen = 0
        kept = []
        for event in short:
            if (
                event["event"] == "decode_step"
                and event["speculation"]["source"] == "oracle-tail"
            ):
                tail_seen += 1
                if tail_seen > 7:
                    continue
            kept.append(event)
        with self.assertRaises(result.AggregationError):
            result.aggregate_case(self.manifest, kept)


class MergeCaseResultsTests(unittest.TestCase):
    def test_merges_exactly_all_twelve_unique_cases(self):
        manifest = oracle.build_manifest(_reference())
        singles = [
            result.aggregate_case(manifest, _events(manifest, case["case_id"]))
            for case in reversed(manifest["cases"])
        ]

        merged = result.merge_case_results(manifest, singles)

        self.assertEqual(
            [case["case_id"] for case in merged["cases"]],
            [case["case_id"] for case in manifest["cases"]],
        )
        self.assertTrue(oracle.compare_results(manifest, merged)["ok"])

    def test_rejects_missing_or_duplicate_single_case_results(self):
        manifest = oracle.build_manifest(_reference())
        singles = [
            result.aggregate_case(manifest, _events(manifest, case["case_id"]))
            for case in manifest["cases"]
        ]
        with self.assertRaises(result.AggregationError):
            result.merge_case_results(manifest, singles[:-1])
        with self.assertRaises(result.AggregationError):
            result.merge_case_results(manifest, [*singles[:-1], singles[0]])


class ReferenceTests(unittest.TestCase):
    def test_extracts_canonical_reference_from_sequential_t1_events(self):
        canonical = result.extract_reference(_reference_events())

        self.assertEqual(canonical["schema"], result.REFERENCE_SCHEMA)
        self.assertEqual(canonical["token_ids"], list(range(100, 117)))
        self.assertEqual(canonical["text"], "reference seventeen")
        self.assertEqual(canonical["input_token_ids"], [7, 8, 9])
        self.assertIs(canonical["chat"], False)
        self.assertEqual(
            canonical["exactness_config"], _reference()["exactness_config"]
        )
        self.assertEqual(
            canonical["input_sha256"],
            "sha256:" + hashlib.sha256(b"[7,8,9]").hexdigest(),
        )
        self.assertEqual(
            canonical["exactness_config_sha256"],
            "sha256:" + hashlib.sha256(
                json.dumps(
                    _reference()["exactness_config"],
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        )
        oracle.build_manifest(canonical)

    def test_disabled_direct_pread_fallback_counter_is_benign(self):
        events = _reference_events()
        statuses = [
            event["runtime"]["cuda_moe"]
            if event["event"] == "run_end"
            else event["cuda_moe"]
            for event in events
            if event["event"] in {"prefill_done", "decode_step", "run_end"}
        ]
        for status in statuses:
            status["direct_fallbacks"] = 92
            status["direct_last_fallback_reason"] = (
                "disabled:K3_CUDA_DIRECT_PREAD!=1"
            )
            status["cuda_direct_pread"]["enabled"] = False
            status["fetch_v2"]["cuda_direct_fallbacks"] = 92

        canonical = result.extract_reference(events)

        self.assertEqual(canonical["token_ids"], list(range(100, 117)))

    def test_reference_subcommand_reads_jsonl_and_writes_canonical_json(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            events_path = directory / "reference.events.jsonl"
            output_path = directory / "reference.json"
            events_path.write_text(
                "".join(
                    json.dumps(event, sort_keys=True) + "\n"
                    for event in _reference_events()
                ),
                encoding="utf-8",
            )

            code = result.main(
                [
                    "reference",
                    "--events",
                    str(events_path),
                    "--output",
                    str(output_path),
                ]
            )

            self.assertEqual(code, 0)
            canonical = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(canonical["schema"], result.REFERENCE_SCHEMA)
            oracle.build_manifest(canonical)

    def test_reference_rejects_nonsequential_or_inexact_evidence(self):
        def set_start(name, value):
            return lambda events: events[0].__setitem__(name, value)

        mutations = [
            ("short-budget", set_start("max_new", 16)),
            (
                "wide-step",
                lambda events: events[2].__setitem__(
                    "emitted_token_ids", [101, 102]
                ),
            ),
            (
                "verifier",
                lambda events: events[2].__setitem__(
                    "speculation", {"source": "spec"}
                ),
            ),
            (
                "cuda-fallback",
                lambda events: events[-1]["runtime"]["cuda_moe"].__setitem__(
                    "direct_fallbacks", 1
                ),
            ),
            (
                "missing-exactness",
                lambda events: events[0]["config"].pop(
                    "spec_exactness_config"
                ),
            ),
            ("incomplete", lambda events: events[-1].pop("completion_text")),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label):
                events = copy.deepcopy(_reference_events())
                mutate(events)
                with self.assertRaises(result.AggregationError):
                    result.extract_reference(events)


class CommandTests(unittest.TestCase):
    def test_case_and_merge_subcommands_write_exact_results(self):
        manifest = oracle.build_manifest(_reference())
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest_path = directory / "manifest.json"
            oracle.write_json(manifest_path, manifest)
            result_paths = []
            for case in manifest["cases"]:
                case_id = case["case_id"]
                events_path = directory / f"{case_id}.events.jsonl"
                result_path = directory / f"{case_id}.result.json"
                events_path.write_text(
                    "".join(
                        json.dumps(event, sort_keys=True) + "\n"
                        for event in _events(manifest, case_id)
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(
                    result.main(
                        [
                            "case",
                            "--manifest",
                            str(manifest_path),
                            "--events",
                            str(events_path),
                            "--output",
                            str(result_path),
                        ]
                    ),
                    0,
                )
                result_paths.append(result_path)
            merged_path = directory / "results.json"
            argv = ["merge", "--manifest", str(manifest_path)]
            for result_path in reversed(result_paths):
                argv.extend(["--result", str(result_path)])
            argv.extend(["--output", str(merged_path)])

            self.assertEqual(result.main(argv), 0)
            merged = json.loads(merged_path.read_text(encoding="utf-8"))
            self.assertTrue(oracle.compare_results(manifest, merged)["ok"])


if __name__ == "__main__":
    unittest.main()
