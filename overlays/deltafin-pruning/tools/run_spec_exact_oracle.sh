#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir=""
prompt=""
reference_path=""
manifest_path=""
phase="all"
dry_run=0

usage() {
  cat >&2 <<'EOF'
usage: run_spec_exact_oracle.sh --dry-run --output-dir DIR --prompt TEXT
       [--reference FILE] [--manifest FILE]
       [--phase all|reference|cases|replay|rerun]

Planning only: writes plan.json and one config.env per independent run.
Model execution is intentionally disabled in this version.
EOF
}

while (( $# )); do
  case "$1" in
    --dry-run)
      dry_run=1
      shift
      ;;
    --output-dir|--prompt|--reference|--manifest|--phase)
      if (( $# < 2 )); then
        echo "missing value for $1" >&2
        usage
        exit 2
      fi
      case "$1" in
        --output-dir) output_dir="$2" ;;
        --prompt) prompt="$2" ;;
        --reference) reference_path="$2" ;;
        --manifest) manifest_path="$2" ;;
        --phase) phase="$2" ;;
      esac
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if (( ! dry_run )); then
  echo "model execution disabled; pass --dry-run" >&2
  exit 2
fi
if [[ -z "${output_dir}" || -z "${prompt}" ]]; then
  usage
  exit 2
fi
case "${phase}" in
  all|reference|cases|replay|rerun) ;;
  *)
    echo "invalid --phase: ${phase}" >&2
    exit 2
    ;;
esac

proc_root="${SPEC_EXACT_PROC_ROOT:-/proc}"
process_matches() {
  local pattern="$1"
  local cmdline command
  for cmdline in "${proc_root}"/[0-9]*/cmdline; do
    [[ -r "${cmdline}" ]] || continue
    command="$(tr '\000' ' ' < "${cmdline}")"
    if [[ "${command}" =~ ${pattern} ]]; then
      return 0
    fi
  done
  return 1
}

if process_matches "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}"; then
  echo "refusing to overlap protected audio generation" >&2
  exit 4
fi
if process_matches '(^|[[:space:]/])kimi_run\.py([[:space:]]|$)'; then
  echo "refusing to overlap another kimi_run.py" >&2
  exit 3
fi

meminfo_path="${SPEC_EXACT_MEMINFO_PATH:-/proc/meminfo}"
available_kib="$(awk '/^MemAvailable:/ {print $2; exit}' "${meminfo_path}" 2>/dev/null || true)"
minimum_memory_kib=$((48 * 1024 * 1024))
if [[ ! "${available_kib}" =~ ^[0-9]+$ ]] || (( available_kib < minimum_memory_kib )); then
  echo "MemAvailable below 48 GiB: ${available_kib:-unavailable} KiB" >&2
  exit 5
fi

minimum_disk_gib="${SPEC_EXACT_MIN_DISK_GIB:-20}"
if [[ ! "${minimum_disk_gib}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SPEC_EXACT_MIN_DISK_GIB must be a positive integer" >&2
  exit 2
fi
disk_probe="$(dirname -- "${output_dir}")"
while [[ ! -d "${disk_probe}" ]]; do
  next_probe="$(dirname -- "${disk_probe}")"
  if [[ "${next_probe}" == "${disk_probe}" ]]; then
    echo "cannot find existing output volume for ${output_dir}" >&2
    exit 6
  fi
  disk_probe="${next_probe}"
done
df_bin="${SPEC_EXACT_DF_BIN:-df}"
disk_available_kib="$("${df_bin}" -Pk "${disk_probe}" 2>/dev/null | awk 'NR > 1 {value=$4} END {print value}' || true)"
minimum_disk_kib=$((minimum_disk_gib * 1024 * 1024))
if [[ ! "${disk_available_kib}" =~ ^[0-9]+$ ]] || (( disk_available_kib < minimum_disk_kib )); then
  echo "disk available below ${minimum_disk_gib} GiB: ${disk_available_kib:-unavailable} KiB" >&2
  exit 6
fi

swap_max_path="${SPEC_EXACT_SWAP_MAX_PATH:-}"
if [[ -z "${swap_max_path}" ]]; then
  cgroup_rel="$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup 2>/dev/null || true)"
  swap_max_path="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
fi
if [[ ! -r "${swap_max_path}" ]] || [[ "$(<"${swap_max_path}")" != "0" ]]; then
  echo "caller must launch user unit with MemorySwapMax=0; cannot verify ${swap_max_path}" >&2
  exit 7
fi
if [[ ! -x "${python_bin}" ]]; then
  echo "Deltafin Python is not executable: ${python_bin}" >&2
  exit 2
fi

mkdir -p "${output_dir}"
if [[ -z "${reference_path}" ]]; then
  reference_path="${output_dir}/reference.json"
fi
if [[ -z "${manifest_path}" ]]; then
  manifest_path="${output_dir}/manifest.json"
fi

"${python_bin}" - \
  "${root}" "${output_dir}" "${prompt}" "${reference_path}" \
  "${manifest_path}" "${phase}" "${python_bin}" <<'PY'
import json
from pathlib import Path
import shlex
import sys


root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "tools"))
import spec_exact_oracle as oracle
import spec_exact_result as exact_result

output_dir = Path(sys.argv[2]).resolve()
prompt = sys.argv[3]
reference_path = Path(sys.argv[4]).resolve()
manifest_path = Path(sys.argv[5]).resolve()
phase = sys.argv[6]
python_bin = str(Path(sys.argv[7]).absolute())

fixed = {
    "K3_DEV": "cuda",
    "K3_SPINE": "int8",
    "K3_DTYPE": "fp32",
    "K3_APPROX": "0",
    "K3_MOE_TOP_K": "16",
    "K3_REQUIRE_EXACT_FULL_MOE": "1",
    "K3_REQUIRE_RUNTIME_IO": "1",
    "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "16",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
    "K3_FAST_MOE": "1",
    "K3_FETCH": "v2",
    "K3_EXPERT_READ": "pread",
    "K3_PREAD_NOCACHE": "0",
    "K3_PRELOAD": "1",
    "K3_PREFETCH": "1",
    "K3_EXPERT_PREFETCH": "0",
    "K3_PILOT": "0",
    "K3_UAG_DRAFT": "off",
    "K3_TEMPLATES": "1",
    "K3_TRACE": "off",
    "K3_PROFILE": "0",
    "K3_INT8_KDA_QKV": "0",
    "K3_MLA_QUERY_ALIAS": "0",
    "K3_CUDA_INT8_DEQUANT": "off",
    "K3_MOE": "cuda",
    "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
    "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
    "K3_CUDA_EXPERT_CACHE": "368",
    "K3_CUDA_CACHE_TRIM": "1",
    "K3_CUDA_T1_FAST": "1",
    "K3_CUDA_T1_RECORD_ONCE": "0",
    "K3_CUDA_T1_SCRATCH": "0",
    "K3_CUDA_DIRECT_PREAD": "0",
    "K3_CUDA_UPLOAD_PROFILE": "0",
    "K3_SPINE_STREAM_NOCACHE": "1",
    "K3_SPINE_RESIDENT_GB": "0",
    "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "0",
    "K3_REQUIRE_SPINE_RESIDENT_BYTES": "0",
    "K3_CUDA_STAGE_SLOTS": "1",
    "K3_CUDA_UPLOAD_STREAM": "0",
    "K3_CUDA_GROUP_SIZE": "0",
    "K3_COMPILE": "0",
    "K3_SHORTCONV": "auto",
    "K3_SHORTCONV_AUTO_MAX_T": "1",
    "K3_SPEC_ADAPT": "0",
    "K3_SPEC_FUZZ": "0",
    "K3_SPEC_RECUR_MATCH": "1",
}

case_specs = [
    (f"t{verify_t}-{outcome}", verify_t, verify_t - 1)
    for verify_t in (2, 4, 8)
    for outcome in ("full", "miss0", "mid", "last")
]


def load_object(path, label):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid {label} JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"invalid {label} JSON root: {path}")
    return value


def normalized_reference(value, label):
    if "token_ids" in value and "text" in value:
        token_ids, text = value["token_ids"], value["text"]
    elif "completion_token_ids" in value and "completion_text" in value:
        token_ids = value["completion_token_ids"]
        text = value["completion_text"]
    else:
        raise SystemExit(f"{label} needs token_ids/text")
    if not isinstance(token_ids, list) or len(token_ids) < 17:
        raise SystemExit(f"{label} needs at least 17 token IDs")
    if any(
        isinstance(token, bool) or not isinstance(token, int)
        for token in token_ids
    ):
        raise SystemExit(f"{label} token IDs must be integers")
    if not isinstance(text, str):
        raise SystemExit(f"{label} text must be a string")
    return {"token_ids": token_ids, "text": text}


reference = None
if reference_path.is_file():
    reference = normalized_reference(
        load_object(reference_path, "reference"), "reference"
    )

manifest_id = None
if manifest_path.is_file():
    manifest = load_object(manifest_path, "manifest")
    if manifest.get("schema") != "deltafin.spec-exact-manifest.v1":
        raise SystemExit("manifest schema exact mismatch")
    manifest_id = manifest.get("manifest_id")
    if not isinstance(manifest_id, str) or not manifest_id.startswith("sha256:"):
        raise SystemExit("manifest_id must start with sha256:")
    manifest_reference = normalized_reference(
        manifest.get("reference", {}), "manifest.reference"
    )
    actual_specs = [
        (
            case.get("case_id"),
            case.get("verify_tokens"),
            case.get("draft_count"),
        )
        for case in manifest.get("cases", [])
        if isinstance(case, dict)
    ]
    if actual_specs != case_specs:
        raise SystemExit("manifest cases exact matrix mismatch")
    if reference is not None and reference != manifest_reference:
        raise SystemExit("reference and manifest.reference exact mismatch")
    reference = manifest_reference

reference_tokens = len(reference["token_ids"]) if reference is not None else 17

runs = []


def resume_status(
    result_path, events_path, *, run_id, kind, case_id, rollback
):
    if kind == "reference":
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            promoted = json.loads(reference_path.read_text(encoding="utf-8"))
            aggregated = exact_result.extract_reference_file(events_path)
            rows = exact_result.read_events_jsonl(events_path)
        except (
            OSError,
            json.JSONDecodeError,
            exact_result.AggregationError,
        ):
            return "planned"
        starts = [row for row in rows if row.get("event") == "run_start"]
        if len(starts) != 1 or starts[0].get("prompt") != prompt:
            return "planned"
        if result != aggregated or promoted != aggregated:
            return "planned"
        return "skip-valid"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "planned"
    if not isinstance(result, dict):
        return "planned"
    if result.get("schema") != "deltafin.spec-exact-results.v1":
        return "planned"
    if manifest_id is None:
        return "planned"
    try:
        aggregated = exact_result.aggregate_case_files(
            manifest_path, events_path
        )
    except (
        exact_result.AggregationError,
        oracle.ManifestError,
        oracle.ResultError,
        oracle.RuntimeCaseError,
    ):
        return "planned"
    if result != aggregated or result.get("manifest_id") != manifest_id:
        return "planned"
    cases = result.get("cases")
    if not isinstance(cases, list) or len(cases) != 1:
        return "planned"
    observed = cases[0]
    if observed.get("case_id") != case_id:
        return "planned"
    if observed.get("rollback_mode") != rollback:
        return "planned"
    return "skip-valid"


def add_run(run_id, kind, verify_t, requested_d, rollback=None, case_id=None):
    run_root = output_dir / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    attempts = []
    for candidate in run_root.glob("attempt-[0-9][0-9][0-9][0-9]"):
        try:
            number = int(candidate.name.removeprefix("attempt-"))
        except ValueError:
            continue
        if candidate.is_dir():
            attempts.append((number, candidate))
    attempts.sort()

    run_dir = None
    status = "planned"
    for _, candidate in reversed(attempts):
        candidate_status = resume_status(
            candidate / "result.json",
            candidate / "events.jsonl",
            run_id=run_id,
            kind=kind,
            case_id=case_id,
            rollback=rollback,
        )
        if candidate_status == "skip-valid":
            run_dir = candidate
            status = candidate_status
            break
    if run_dir is None:
        evidence_names = (
            "events.jsonl",
            "stdout.log",
            "stderr.log",
            "result.json",
            "cgroup-before.json",
            "cgroup-after.json",
        )
        if attempts and not any(
            (attempts[-1][1] / name).exists() for name in evidence_names
        ):
            run_dir = attempts[-1][1]
        else:
            next_attempt = attempts[-1][0] + 1 if attempts else 1
            run_dir = run_root / f"attempt-{next_attempt:04d}"
        run_dir.mkdir(parents=True, exist_ok=True)
    events = run_dir / "events.jsonl"
    stdout = run_dir / "stdout.log"
    stderr = run_dir / "stderr.log"
    result = run_dir / "result.json"
    cgroup_before = run_dir / "cgroup-before.json"
    cgroup_after = run_dir / "cgroup-after.json"
    config = run_dir / "config.env"
    environment = dict(fixed)
    if kind == "reference":
        environment.update(
            {
                "K3_SPEC": "0",
                "K3_SPEC_DEPTH": "1",
                "K3_SPEC_AUDIT": "off",
                "K3_SPEC_ORACLE_MANIFEST": "",
                "K3_SPEC_ORACLE_CASE": "",
            }
        )
    else:
        environment.update(
            {
                "K3_SPEC": "1",
                "K3_SPEC_DEPTH": str(requested_d),
                "K3_SPEC_ROLLBACK": rollback,
                "K3_SPEC_AUDIT": "on",
                "K3_SPEC_ORACLE_MANIFEST": str(manifest_path),
                "K3_SPEC_ORACLE_CASE": case_id,
            }
        )
    config.write_text(
        "".join(
            f"export {key}={shlex.quote(value)}\n"
            for key, value in sorted(environment.items())
        ),
        encoding="utf-8",
    )
    runs.append(
        {
            "run_id": run_id,
            "kind": kind,
            "case_id": case_id,
            "rollback": rollback,
            "verify_t": verify_t,
            "requested_d": requested_d,
            "manifest_id": manifest_id,
            "attempt": run_dir.name,
            "status": status,
            "execution_supported": False,
            "environment": environment,
            "runner_inputs": {
                "runner": str(root / "tools" / "kimi_run.py"),
                "python": python_bin,
                "prompt": prompt,
                "chat": False,
                "max_new": reference_tokens,
                "events_jsonl": str(events),
            },
            "artifacts": {
                "run_root": str(run_root),
                "run_dir": str(run_dir),
                "config": str(config),
                "events": str(events),
                "stdout": str(stdout),
                "stderr": str(stderr),
                "result": str(result),
                "cgroup_before": str(cgroup_before),
                "cgroup_after": str(cgroup_after),
            },
        }
    )


if phase in {"all", "reference"}:
    add_run("seq-t1-reference", "reference", 1, 0)
if phase in {"all", "cases", "replay"}:
    for case_id, verify_t, requested_d in case_specs:
        add_run(
            f"{case_id}-replay",
            "case",
            verify_t,
            requested_d,
            rollback="replay",
            case_id=case_id,
        )
if phase in {"all", "cases", "rerun"}:
    for case_id, verify_t, requested_d in case_specs:
        add_run(
            f"{case_id}-rerun",
            "case",
            verify_t,
            requested_d,
            rollback="rerun",
            case_id=case_id,
        )

plan = {
    "schema": "deltafin.spec-exact-run-plan.v1",
    "dry_run": True,
    "execution_supported": False,
    "phase": phase,
    "output_dir": str(output_dir),
    "prompt": prompt,
    "reference": str(reference_path),
    "manifest": str(manifest_path),
    "manifest_id": manifest_id,
    "reference_tokens": reference_tokens,
    "fixed_environment": fixed,
    "outer_systemd": {
        "design_only": True,
        "scope": "user",
        "required_property": "MemorySwapMax=0",
        "argv_prefix": [
            "systemd-run",
            "--user",
            "--wait",
            "--collect",
            "--property=Type=exec",
            "--property=MemorySwapMax=0",
        ],
    },
    "safe_executor_design": {
        "design_only": True,
        "runtime_guarantees_provided": False,
        "require_env_is_not_preflight": True,
        "scheduling": "serialized-one-run-at-a-time",
        "systemd_argv_prefix": [
            "systemd-run",
            "--user",
            "--wait",
            "--collect",
            "--property=Type=exec",
            "--property=MemorySwapMax=0",
        ],
        "preflight_each_attempt": [
            "protected-audio-idle",
            "no-kimi-runner",
            "MemAvailable>=48GiB",
            "output-disk>=20GiB",
            "memory.swap.max=0",
        ],
        "cgroup_sampling": {
            "when": ["before-run", "after-run"],
            "required_files": [
                "memory.current",
                "memory.events",
                "memory.swap.current",
                "memory.swap.events",
            ],
        },
        "aggregate": {
            "tool": str(root / "tools" / "spec_exact_result.py"),
            "reference_subcommand": "reference",
            "case_subcommand": "case",
            "merge_subcommand": "merge",
            "required_case_schema": "deltafin.spec-exact-results.v1",
            "reaggregate_events_before_skip": True,
            "merge_by_rollback": True,
            "replay_output": str(
                output_dir / "aggregate" / "replay" / "results.json"
            ),
            "rerun_output": str(
                output_dir / "aggregate" / "rerun" / "results.json"
            ),
        },
        "bare_kimi_run_forbidden": True,
    },
    "runs": runs,
}
plan_path = output_dir / "plan.json"
temporary = output_dir / ".plan.json.tmp"
temporary.write_text(
    json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
temporary.replace(plan_path)
print(plan_path)
PY
