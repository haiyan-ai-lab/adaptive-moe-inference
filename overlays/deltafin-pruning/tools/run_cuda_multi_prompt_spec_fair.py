#!/usr/bin/env python3
"""Guarded sequential harness for exact multi-prompt speculation campaigns.

Plan-only mode is CPU-only and accepts explicit missing-oracle markers. Real
execution fails before the UVM guard/model whenever any prompt lacks a captured
token-ID/text oracle.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import multi_prompt_spec_campaign as campaign  # noqa: E402


DEFAULT_PYTHON = Path(
    "python3"
)


def _write_new(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def _write_json_new(path, value):
    _write_new(
        path,
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )


def _planning_summary(plan):
    missing = plan["missing_oracle_prompt_ids"]
    status = "BLOCKED_MISSING_ORACLES" if missing else "READY_PLAN_ONLY"
    missing_text = ", ".join(missing) if missing else "无"
    return f"""# ROUND_SUMMARY — multi-prompt exact speculative

## 状态

- `{status}`
- 固定 prompt：{len({unit['prompt_id'] for unit in plan['units']})} 个；矩阵：{plan['matrix']}。
- 未采集 exact oracle：{missing_text}。
- 本轮仅生成计划；未启动 GPU、模型或服务。

## 合同

- 896 路由专家、2 shared、Top-16、FP32 activation/accumulation、approx=0。
- 每个 prompt/cell 独立 rotate {plan['repetitions']} reps；token-ID/text exact。
- 每个模型子进程使用 `run_guarded_model.py`：受保护任务/Kimi/UVM 门禁，MemoryMax=96G，MemorySwapMax=0，启动 MemAvailable>=64GiB；服务启动另要求>=80GiB，已驻留模型运行时余量>=56GiB。
- `read_bytes` 仅作物理读取近似；`rchar` 仅作逻辑读取。专家 union 来自现有 `[experts]` 输出，明确为 display-derived。

## Amdahl 与抵消瓶颈

- 结果未运行，Amdahl 上限不可计算；不得用单提示词 +7.72% 外推多提示词。
- 当前硬阻塞：4 类 prompt 没有真实 oracle。伪造 token/text 会破坏 exact 合同。

## AMPLIFICATION

1. 先逐 prompt 采集 T1 sequential oracle；固定 token IDs、text、输入 token、模型 revision 和 exact 配置。停止：任何 fallback/swap/UVM 冲突。
2. 单独跑 `t2-ab`，记录 accepted/pass、专家 union、spine/expert bytes per emitted token。停止：输出不一致，或多提示词 TPS 无可重复 >=5% 收益。
3. T2 通过后再分别跑 `depth2`、`depth4`、`depth8`；每个只改变 `K3_SPEC_DEPTH`。停止：accepted/pass 不增、读取不降或 TPS 回退。

## 回退

- `K3_SPEC=0 K3_SPEC_DEPTH=1`：顺序 exact 基线。
- 保持 `K3_SPINE_PRELOAD_DEPTH=2`、`K3_CUDA_EXPERT_CACHE=368`。
"""


def _env_spec(environment):
    return " ".join(
        f"{key}={shlex.quote(value)}" for key, value in sorted(environment.items())
    )


def _cell_by_id(plan, cell_id):
    for cell in plan["cells"]:
        if cell["cell_id"] == cell_id:
            return cell
    raise AssertionError(f"missing planned cell: {cell_id}")


def _run_unit(plan, unit, *, python_bin, timeout, output_dir, env):
    cell = _cell_by_id(plan, unit["cell_id"])
    oracle = unit["oracle"]
    command = [
        str(python_bin),
        str(TOOLS / "bench.py"),
        "--python", str(python_bin),
        "--runner", str(TOOLS / "run_guarded_model.py"),
        "--configs",
        *[_env_spec(item["environment"]) for item in cell["configs"]],
        "--names",
        *[item["name"] for item in cell["configs"]],
        "--order", "rotate",
        "--reps", str(plan["repetitions"]),
        "--tokens", str(plan["max_new"]),
        "--prompt", unit["prompt"],
        "--warmup-steps", str(plan["warmup_steps"]),
        "--timeout", str(timeout),
        "--expect-token-ids", json.dumps(
            oracle["completion_token_ids"], separators=(",", ":")
        ),
        "--expect-text", oracle["completion_text"],
        "--keep-going",
        "--output-dir", str(output_dir / unit["output_subdir"]),
    ]
    if unit["chat"]:
        command.append("--chat")
    return subprocess.run(command, check=False, env=env).returncode


def _inside_user_service():
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    relative = next(
        (line.split(":", 2)[2] for line in lines if line.startswith("0::")),
        "",
    )
    parts = Path(relative).parts
    return "user.slice" in parts and any(
        part.endswith(".service") for part in parts
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--matrix",
        choices=("all", "t2-ab", "depth2", "depth4", "depth8"),
        default="all",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument(
        "--prompt-id",
        action="append",
        default=None,
        help="restrict a preflight to one or more manifest prompt IDs",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        choices=(1, 3),
        default=None,
        help="1 is preflight-only; 3 is required for fair evidence",
    )
    parser.add_argument(
        "--expert-cache-capacity",
        type=int,
        default=None,
        help=(
            "single-variable preflight override for K3_CUDA_EXPERT_CACHE; "
            "requires --repetitions 1 and is never fair-matrix evidence"
        ),
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive")
    if args.output_dir.exists():
        sys.stderr.write(f"output directory already exists: {args.output_dir}\n")
        return 2
    try:
        manifest = campaign.load_manifest(args.manifest)
        plan = campaign.build_plan(
            manifest,
            matrix=args.matrix,
            prompt_ids=tuple(args.prompt_id) if args.prompt_id else None,
            repetitions=args.repetitions,
        )
    except campaign.CampaignContractError as exc:
        sys.stderr.write(str(exc) + "\n")
        return 2
    if args.expert_cache_capacity is not None:
        if args.repetitions != 1:
            sys.stderr.write(
                "--expert-cache-capacity requires --repetitions 1 preflight\n"
            )
            return 2
        if args.expert_cache_capacity <= 0:
            sys.stderr.write("--expert-cache-capacity must be positive\n")
            return 2
        cache_layers = int(
            plan["cells"][0]["configs"][0]["environment"]
            ["K3_CUDA_EXPERT_CACHE_LAYERS"]
        )
        if args.expert_cache_capacity % cache_layers:
            sys.stderr.write(
                "--expert-cache-capacity must be divisible by "
                f"K3_CUDA_EXPERT_CACHE_LAYERS={cache_layers}\n"
            )
            return 2
        for cell in plan["cells"]:
            for config in cell["configs"]:
                config["environment"]["K3_CUDA_EXPERT_CACHE"] = str(
                    args.expert_cache_capacity
                )
        plan["preflight_overrides"] = {
            "K3_CUDA_EXPERT_CACHE": str(args.expert_cache_capacity)
        }
    args.output_dir.mkdir(parents=True)
    _write_json_new(args.output_dir / "plan.json", plan)
    planning_summary = _planning_summary(plan)
    _write_new(args.output_dir / "PLAN_SUMMARY.md", planning_summary)
    if args.plan_only:
        _write_new(args.output_dir / "ROUND_SUMMARY.md", planning_summary)
        return 0
    if not plan["launch_ready"]:
        _write_new(args.output_dir / "ROUND_SUMMARY.md", planning_summary)
        sys.stderr.write(
            "missing exact oracles: "
            + ",".join(plan["missing_oracle_prompt_ids"])
            + "\n"
        )
        return 8
    if os.environ.get("DELTAFIN_MULTI_SPEC_FORBID_EXEC") == "1":
        sys.stderr.write("model execution forbidden by test contract\n")
        return 97
    if not args.python.is_file() or not os.access(args.python, os.X_OK):
        sys.stderr.write(f"Deltafin Python is not executable: {args.python}\n")
        return 2
    if not _inside_user_service():
        sys.stderr.write(
            "full-model campaign must run inside a user systemd service\n"
        )
        return 6
    if shutil.disk_usage(args.output_dir).free < 20 * 1024**3:
        sys.stderr.write("output filesystem has less than 20GiB free\n")
        return 7
    guard = TOOLS / "run_guarded_model.py"
    verifier = TOOLS / "verify_multi_prompt_spec_campaign.py"
    for required in (guard, verifier, TOOLS / "bench.py"):
        if not required.is_file():
            sys.stderr.write(f"required tool is missing: {required}\n")
            return 2

    # One preflight plus the same guard before every bench child. The guard
    # owns protected workload, concurrent-Kimi, unrelated-UVM, 96G/0, and 64GiB checks.
    # Caller must also enforce the stricter 80GiB service-admission floor;
    # K3_REQUIRE_MIN_MEM_AVAILABLE_GIB validates 56GiB in-run headroom.
    clean_env = {
        key: value for key, value in os.environ.items()
        if not key.startswith("K3_")
    }
    preflight = subprocess.run(
        [str(args.python), str(guard), "--check-only"],
        check=False,
        env=clean_env,
    )
    if preflight.returncode:
        return preflight.returncode

    failures = []
    for unit in plan["units"]:
        returncode = _run_unit(
            plan,
            unit,
            python_bin=args.python,
            timeout=args.timeout,
            output_dir=args.output_dir,
            env=clean_env,
        )
        if returncode:
            failures.append({"unit_id": unit["unit_id"], "returncode": returncode})
            break
    _write_json_new(
        args.output_dir / "harness-result.json",
        {
            "schema": "deltafin.multi-prompt-spec-harness-result.v1",
            "attempted_units": len(plan["units"]),
            "failures": failures,
        },
    )
    verify = subprocess.run(
        [
            str(args.python), str(verifier), str(args.output_dir),
            "--output", str(args.output_dir / "verification.json"),
            "--summary", str(args.output_dir / "ROUND_SUMMARY.md"),
        ],
        check=False,
        env=clean_env,
    )
    return verify.returncode or (1 if failures else 0)


if __name__ == "__main__":
    raise SystemExit(main())
