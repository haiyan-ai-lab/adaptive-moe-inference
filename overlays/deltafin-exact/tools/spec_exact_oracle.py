#!/usr/bin/env python3
"""Pure-Python planning and comparison for exact speculative verification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


VERIFY_TOKENS = (2, 4, 8)
OUTCOMES = ("full", "miss0", "mid", "last")
TAIL_TOKEN_COUNT = 8
DEFAULT_VOCAB_SIZE = 163_840
MANIFEST_SCHEMA = "deltafin.spec-exact-manifest.v1"
RESULTS_SCHEMA = "deltafin.spec-exact-results.v1"
COMPARISON_SCHEMA = "deltafin.spec-exact-comparison.v1"


class ManifestError(ValueError):
    """Manifest cannot describe the deterministic exact-spec oracle."""


class ResultError(ValueError):
    """Observed result JSON does not satisfy the oracle result contract."""


class RuntimeCaseError(ValueError):
    """Runtime attempted to use a manifest case under different conditions."""


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def read_json(path) -> dict:
    """Read one UTF-8 JSON object from ``path``."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ManifestError(f"JSON root must be an object: {path}")
    return value


def write_json(path, value: dict) -> None:
    """Write stable, readable UTF-8 JSON with a trailing newline."""
    try:
        Path(path).write_text(
            json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise ManifestError(f"cannot write JSON {path}: {exc}") from exc


def load_reference(path) -> dict:
    """Load ordered reference IDs/text from canonical or runner result JSON."""
    value = read_json(path)
    if "token_ids" in value and "text" in value:
        reference = {"token_ids": value["token_ids"], "text": value["text"]}
        for field in ("input_token_ids", "chat", "exactness_config"):
            if field in value:
                reference[field] = value[field]
        return reference
    if "completion_token_ids" in value and "completion_text" in value:
        reference = {
            "token_ids": value["completion_token_ids"],
            "text": value["completion_text"],
        }
        for field in ("input_token_ids", "chat", "exactness_config"):
            if field in value:
                reference[field] = value[field]
        return reference
    raise ManifestError(
        "reference JSON needs token_ids/text or "
        "completion_token_ids/completion_text"
    )


def _reference(reference: dict, vocab_size: int) -> dict:
    if not isinstance(reference, dict):
        raise ManifestError("reference must be a JSON object")
    token_ids = reference.get("token_ids")
    text = reference.get("text")
    if not isinstance(token_ids, list):
        raise ManifestError("reference.token_ids must be a JSON list")
    minimum_tokens = 1 + max(VERIFY_TOKENS) + TAIL_TOKEN_COUNT
    if len(token_ids) < minimum_tokens:
        raise ManifestError(
            f"reference.token_ids needs at least {minimum_tokens} ordered tokens"
        )
    for index, token in enumerate(token_ids):
        if isinstance(token, bool) or not isinstance(token, int):
            raise ManifestError(
                f"reference.token_ids.{index} must be an integer token ID"
            )
        if not 0 <= token < vocab_size:
            raise ManifestError(
                f"reference.token_ids.{index} is outside vocabulary: {token}"
            )
    if not isinstance(text, str):
        raise ManifestError("reference.text must be a string")
    normalized = {"token_ids": list(token_ids), "text": text}
    if "input_token_ids" in reference:
        input_token_ids = reference["input_token_ids"]
        if not isinstance(input_token_ids, list) or not input_token_ids:
            raise ManifestError("reference.input_token_ids must be a non-empty list")
        for index, token in enumerate(input_token_ids):
            if isinstance(token, bool) or not isinstance(token, int):
                raise ManifestError(
                    f"reference.input_token_ids.{index} must be an integer token ID"
                )
            if not 0 <= token < vocab_size:
                raise ManifestError(
                    f"reference.input_token_ids.{index} is outside vocabulary: {token}"
                )
        normalized["input_token_ids"] = list(input_token_ids)
        normalized["input_sha256"] = "sha256:" + hashlib.sha256(
            _canonical_bytes(input_token_ids)
        ).hexdigest()
    if "chat" in reference:
        if not isinstance(reference["chat"], bool):
            raise ManifestError("reference.chat must be a boolean")
        normalized["chat"] = reference["chat"]
    if "exactness_config" in reference:
        exactness_config = reference["exactness_config"]
        if not isinstance(exactness_config, dict):
            raise ManifestError("reference.exactness_config must be an object")
        normalized["exactness_config"] = dict(exactness_config)
        normalized["exactness_config_sha256"] = "sha256:" + hashlib.sha256(
            _canonical_bytes(exactness_config)
        ).hexdigest()
    return normalized


def _mismatch_index(outcome: str, draft_count: int) -> int | None:
    if outcome == "full":
        return None
    if outcome == "miss0":
        return 0
    if outcome == "mid":
        return draft_count // 2
    return draft_count - 1


def _poison(token: int, *, salt: int, vocab_size: int) -> int:
    candidate = (token + salt) % vocab_size
    return candidate if candidate != token else (token + 1) % vocab_size


def build_manifest(reference: dict, *, vocab_size: int = DEFAULT_VOCAB_SIZE) -> dict:
    """Build deterministic exact-spec cases from an ordered reference."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise ManifestError("vocab_size must be an integer")
    if vocab_size < 2:
        raise ManifestError("vocab_size must be at least 2")
    reference = _reference(reference, vocab_size)
    token_ids = reference["token_ids"]
    pending_token_id = token_ids[0]
    cases = []
    for verify_tokens in VERIFY_TOKENS:
        draft_count = verify_tokens - 1
        target_token_ids = token_ids[1:1 + verify_tokens]
        for outcome_index, outcome in enumerate(OUTCOMES, start=1):
            mismatch_index = _mismatch_index(outcome, draft_count)
            draft_token_ids = list(target_token_ids[:draft_count])
            if mismatch_index is not None:
                for index in range(mismatch_index, draft_count):
                    draft_token_ids[index] = _poison(
                        draft_token_ids[index],
                        salt=outcome_index + index,
                        vocab_size=vocab_size,
                    )
            accepted = draft_count if mismatch_index is None else mismatch_index
            emitted = target_token_ids[:accepted + 1]
            tail_start = 1 + len(emitted)
            tail_token_ids = token_ids[
                tail_start:tail_start + TAIL_TOKEN_COUNT
            ]
            cases.append(
                {
                    "case_id": f"t{verify_tokens}-{outcome}",
                    "verify_tokens": verify_tokens,
                    "draft_count": draft_count,
                    "outcome": outcome,
                    "pending_reference_index": 0,
                    "pending_token_id": pending_token_id,
                    "target_token_ids": target_token_ids,
                    "draft_token_ids": draft_token_ids,
                    "mismatch_index": mismatch_index,
                    "expected_accepted_drafts": accepted,
                    "expected_emitted_token_ids": emitted,
                    "expected_tail_token_ids": tail_token_ids,
                    "tail_assertion": {
                        "kind": "bonus" if mismatch_index is None else "mismatch",
                        "token_id": emitted[-1],
                        "emitted_index": len(emitted) - 1,
                        "reference_index": accepted + 1,
                        "continuation_count": TAIL_TOKEN_COUNT,
                    },
                }
            )
    body = {
        "schema": MANIFEST_SCHEMA,
        "vocab_size": vocab_size,
        "reference": reference,
        "cases": cases,
    }
    return {
        "schema": MANIFEST_SCHEMA,
        "manifest_id": "sha256:" + hashlib.sha256(
            _canonical_bytes(body)
        ).hexdigest(),
        "vocab_size": vocab_size,
        "reference": reference,
        "cases": cases,
    }


def _compare_manifest_value(expected, actual, path: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ManifestError(f"{path} must be an object")
        if set(actual) != set(expected):
            raise ManifestError(f"{path} fields differ from deterministic manifest")
        for key, value in expected.items():
            _compare_manifest_value(value, actual[key], f"{path}.{key}" if path else key)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise ManifestError(f"{path} must be a list")
        if path == "cases":
            actual_by_id = {
                item.get("case_id"): item
                for item in actual
                if isinstance(item, dict)
            }
            for item in expected:
                case_id = item["case_id"]
                if case_id not in actual_by_id:
                    raise ManifestError(f"cases.{case_id} is missing")
                _compare_manifest_value(
                    item, actual_by_id[case_id], f"cases.{case_id}"
                )
            if len(actual) != len(expected):
                raise ManifestError("cases count differs from deterministic manifest")
            return
        if len(actual) != len(expected):
            raise ManifestError(f"{path} length differs from deterministic manifest")
        for index, value in enumerate(expected):
            _compare_manifest_value(value, actual[index], f"{path}.{index}")
        return
    if actual != expected or type(actual) is not type(expected):
        raise ManifestError(
            f"{path} exact mismatch: expected {expected!r}, got {actual!r}"
        )


def validate_manifest(manifest: dict) -> dict:
    """Return ``manifest`` when it exactly matches its deterministic plan."""
    if not isinstance(manifest, dict):
        raise ManifestError("manifest must be a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ManifestError(
            f"schema exact mismatch: expected {MANIFEST_SCHEMA!r}, "
            f"got {manifest.get('schema')!r}"
        )
    expected = build_manifest(
        manifest.get("reference"), vocab_size=manifest.get("vocab_size")
    )
    _compare_manifest_value(expected, manifest, "")
    return manifest


_RESULT_FIELDS = (
    "case_id",
    "verify_tokens",
    "requested_d",
    "actual_d",
    "actual_verify_t",
    "pending_token_id",
    "draft_token_ids",
    "draft_sha256",
    "accepted_drafts",
    "keep",
    "emitted_token_ids",
    "rollback_mode",
    "rollback_executed",
    "capture_required",
    "capture_complete",
    "cache_complete",
    "case_used_count",
    "tail_token_id",
    "tail_token_ids",
    "completion_token_ids",
    "completion_text",
)


def _require_int(value, path: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ResultError(f"{path} must be an integer")


def _require_token_list(value, path: str) -> None:
    if not isinstance(value, list):
        raise ResultError(f"{path} must be a list")
    for index, token in enumerate(value):
        _require_int(token, f"{path}.{index}")


def validate_results(results: dict) -> dict:
    """Validate result JSON structure without assuming observations are exact."""
    if not isinstance(results, dict):
        raise ResultError("results must be a JSON object")
    if results.get("schema") != RESULTS_SCHEMA:
        raise ResultError(
            f"schema must be {RESULTS_SCHEMA!r}, got {results.get('schema')!r}"
        )
    if not isinstance(results.get("manifest_id"), str):
        raise ResultError("manifest_id must be a string")
    cases = results.get("cases")
    if not isinstance(cases, list):
        raise ResultError("cases must be a list")
    seen = set()
    for index, case in enumerate(cases):
        path = f"cases.{index}"
        if not isinstance(case, dict):
            raise ResultError(f"{path} must be an object")
        missing = [field for field in _RESULT_FIELDS if field not in case]
        if missing:
            raise ResultError(f"{path} is missing fields: {', '.join(missing)}")
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not case_id:
            raise ResultError(f"{path}.case_id must be a non-empty string")
        if case_id in seen:
            raise ResultError(f"duplicate case_id: {case_id}")
        seen.add(case_id)
        for field in (
            "verify_tokens",
            "requested_d",
            "actual_d",
            "actual_verify_t",
            "pending_token_id",
            "accepted_drafts",
            "keep",
            "case_used_count",
            "tail_token_id",
        ):
            _require_int(case[field], f"cases.{case_id}.{field}")
        for field in (
            "draft_token_ids",
            "emitted_token_ids",
            "tail_token_ids",
            "completion_token_ids",
        ):
            _require_token_list(case[field], f"cases.{case_id}.{field}")
        if not isinstance(case["completion_text"], str):
            raise ResultError(f"cases.{case_id}.completion_text must be a string")
        if not isinstance(case["draft_sha256"], str):
            raise ResultError(f"cases.{case_id}.draft_sha256 must be a string")
        for field in ("rollback_mode", "rollback_executed"):
            if not isinstance(case[field], str):
                raise ResultError(f"cases.{case_id}.{field} must be a string")
        for field in (
            "capture_required", "capture_complete", "cache_complete"
        ):
            if not isinstance(case[field], bool):
                raise ResultError(f"cases.{case_id}.{field} must be a boolean")
    return results


def build_results(manifest: dict, observations: list[dict]) -> dict:
    """Wrap completed case observations in deterministic result JSON."""
    validate_manifest(manifest)
    if not isinstance(observations, list):
        raise ResultError("observations must be a list")
    results = {
        "schema": RESULTS_SCHEMA,
        "manifest_id": manifest["manifest_id"],
        "cases": [dict(observation) for observation in observations],
    }
    return validate_results(results)


def _record_mismatch(mismatches: list, path: str, expected, actual) -> None:
    if type(actual) is type(expected) and actual == expected:
        return
    mismatches.append(
        {
            "path": path,
            "expected": expected,
            "actual": actual,
            "message": (
                f"exact mismatch at {path}: expected {expected!r}, got {actual!r}"
            ),
        }
    )


def compare_results(manifest: dict, results: dict) -> dict:
    """Compare every observed token/text boundary with the exact oracle."""
    validate_manifest(manifest)
    validate_results(results)
    mismatches = []
    _record_mismatch(
        mismatches,
        "manifest_id",
        manifest["manifest_id"],
        results["manifest_id"],
    )
    observed_by_id = {case["case_id"]: case for case in results["cases"]}
    expected_ids = {case["case_id"] for case in manifest["cases"]}
    for case in manifest["cases"]:
        case_id = case["case_id"]
        observed = observed_by_id.get(case_id)
        if observed is None:
            _record_mismatch(mismatches, f"cases.{case_id}", "present", None)
            continue
        expected = {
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
            "capture_complete": True,
            "cache_complete": True,
            "case_used_count": 1,
            "tail_token_id": case["tail_assertion"]["token_id"],
            "tail_token_ids": case["expected_tail_token_ids"],
            "completion_token_ids": manifest["reference"]["token_ids"],
            "completion_text": manifest["reference"]["text"],
        }
        rollback_mode = observed["rollback_mode"]
        if rollback_mode not in {"replay", "rerun"}:
            _record_mismatch(
                mismatches,
                f"cases.{case_id}.rollback_mode",
                "replay or rerun",
                rollback_mode,
            )
        expected["capture_required"] = rollback_mode == "replay"
        expected["rollback_executed"] = (
            "none" if case["mismatch_index"] is None else rollback_mode
        )
        for field, value in expected.items():
            _record_mismatch(
                mismatches,
                f"cases.{case_id}.{field}",
                value,
                observed[field],
            )
    for case_id in sorted(set(observed_by_id) - expected_ids):
        _record_mismatch(
            mismatches, f"cases.{case_id}", None, "unexpected result"
        )
    return {
        "schema": COMPARISON_SCHEMA,
        "manifest_id": manifest["manifest_id"],
        "ok": not mismatches,
        "checked_cases": len(manifest["cases"]),
        "mismatches": mismatches,
    }


class RuntimeCase:
    """One manifest-selected deterministic draft injection for ``kimi_run``."""

    def __init__(self, manifest: dict, case: dict, rollback: str):
        self._manifest = manifest
        self._case = case
        self._rollback = rollback
        self._used = False

    def validate_request(
        self,
        input_token_ids,
        *,
        chat: bool,
        max_new: int,
        exactness_config=None,
    ) -> None:
        """Bind prompt/mode/budget/config before any target-model forward."""
        reference = self._manifest["reference"]
        expected_input = reference.get("input_token_ids")
        if expected_input is None:
            raise RuntimeCaseError(
                "oracle manifest is not bound to reference.input_token_ids"
            )
        actual_input = list(input_token_ids)
        if actual_input != expected_input:
            raise RuntimeCaseError(
                "input token exact mismatch: "
                f"expected {expected_input!r}, got {actual_input!r}"
            )
        if reference.get("chat") is None:
            raise RuntimeCaseError("oracle manifest is not bound to reference.chat")
        if bool(chat) is not reference["chat"]:
            raise RuntimeCaseError(
                f"chat mode exact mismatch: expected {reference['chat']}, got {chat}"
            )
        expected_max_new = len(reference["token_ids"])
        if isinstance(max_new, bool) or int(max_new) != expected_max_new:
            raise RuntimeCaseError(
                "max_new exact mismatch: "
                f"expected {expected_max_new}, got {max_new!r}"
            )
        expected_config = reference.get("exactness_config")
        if expected_config is None:
            raise RuntimeCaseError(
                "oracle manifest is not bound to reference.exactness_config"
            )
        if exactness_config != expected_config:
            raise RuntimeCaseError(
                "exactness config mismatch: "
                f"expected {expected_config!r}, got {exactness_config!r}"
            )

    def draft(self, history, requested_depth: int) -> list[int]:
        """Return the planned draft once; later calls deliberately return none."""
        if self._used:
            return []
        expected_depth = self._case["draft_count"]
        if (
            isinstance(requested_depth, bool)
            or not isinstance(requested_depth, int)
            or requested_depth != expected_depth
        ):
            raise RuntimeCaseError(
                "requested depth exact mismatch: "
                f"expected {expected_depth}, got {requested_depth!r}"
            )
        if not isinstance(history, (list, tuple)):
            raise RuntimeCaseError("history must be an ordered token sequence")
        for index, token in enumerate(history):
            if isinstance(token, bool) or not isinstance(token, int):
                raise RuntimeCaseError(
                    f"history token {index} must be an integer token ID"
                )
        pending = self._case["pending_token_id"]
        if not history or history[-1] != pending:
            actual = history[-1] if history else None
            raise RuntimeCaseError(
                "pending token exact mismatch: "
                f"expected {pending}, got {actual!r}"
            )
        reference_end = self._case["pending_reference_index"] + 1
        reference = self._manifest["reference"]
        expected_suffix = reference["token_ids"][:reference_end]
        expected_history = reference.get("input_token_ids", []) + expected_suffix
        if list(history) != expected_history:
            raise RuntimeCaseError(
                "reference history exact mismatch: "
                f"expected {expected_history!r}, got {list(history)!r}"
            )
        self._used = True
        return list(self._case["draft_token_ids"])

    def status(self) -> dict:
        """Stable wiring metadata and the oracle outcomes expected by runner."""
        return {
            "manifest_id": self._manifest["manifest_id"],
            "case_id": self._case["case_id"],
            "rollback": self._rollback,
            "verify_t": self._case["verify_tokens"],
            "requested_d": self._case["draft_count"],
            "expected_accepted_drafts": self._case[
                "expected_accepted_drafts"
            ],
            "expected_emitted_token_ids": list(
                self._case["expected_emitted_token_ids"]
            ),
            "expected_tail_token_ids": list(
                self._case["expected_tail_token_ids"]
            ),
            "expected_completion_token_ids": list(
                self._manifest["reference"]["token_ids"]
            ),
            "expected_completion_text": self._manifest["reference"]["text"],
            "input_sha256": self._manifest["reference"].get("input_sha256"),
            "exactness_config_sha256": self._manifest["reference"].get(
                "exactness_config_sha256"
            ),
            "used": self._used,
        }


def load_case(path, case_id: str, rollback: str, vocab_size: int) -> RuntimeCase:
    """Load and bind one validated manifest case for runtime injection."""
    manifest = read_json(path)
    validate_manifest(manifest)
    if rollback not in {"replay", "rerun"}:
        raise RuntimeCaseError("rollback must be replay or rerun")
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size != manifest["vocab_size"]
    ):
        raise RuntimeCaseError(
            "vocab_size exact mismatch: "
            f"expected {manifest['vocab_size']}, got {vocab_size!r}"
        )
    if not isinstance(case_id, str) or not case_id:
        raise RuntimeCaseError("case_id must be a non-empty string")
    for case in manifest["cases"]:
        if case["case_id"] == case_id:
            return RuntimeCase(manifest, case, rollback)
    raise RuntimeCaseError(f"unknown exact-spec case_id: {case_id}")


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan and compare deterministic exact speculative cases"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    manifest = commands.add_parser(
        "manifest", help="generate deterministic case manifest"
    )
    manifest.add_argument("--reference", required=True)
    manifest.add_argument("--output", required=True)
    manifest.add_argument(
        "--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE
    )

    compare = commands.add_parser(
        "compare", help="compare observed results with manifest"
    )
    compare.add_argument("--manifest", required=True)
    compare.add_argument("--results", required=True)
    compare.add_argument("--output")
    return parser


def main(argv=None) -> int:
    """CLI entry point. Return 1 only for valid input with exact mismatches."""
    args = _argument_parser().parse_args(argv)
    try:
        if args.command == "manifest":
            manifest = build_manifest(
                load_reference(args.reference), vocab_size=args.vocab_size
            )
            validate_manifest(manifest)
            write_json(args.output, manifest)
            return 0

        manifest = read_json(args.manifest)
        results = read_json(args.results)
        report = compare_results(manifest, results)
        if args.output:
            write_json(args.output, report)
        else:
            print(
                json.dumps(
                    report, indent=2, sort_keys=True, ensure_ascii=False
                )
            )
        return 0 if report["ok"] else 1
    except (ManifestError, ResultError, RuntimeCaseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
