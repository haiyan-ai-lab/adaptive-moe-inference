#!/usr/bin/env python3
"""Run one non-streaming Kimi K3 smoke request and save an auditable result."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI


DEFAULT_MODEL = "kimi/kimi-k3"
DEFAULT_PROMPT = "1+1等于多少？"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def default_output_path() -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    return Path(".local/evaluations/dashscope-kimi-k3") / stamp / "response.json"


def redact(value: str) -> str:
    return re.sub(r"sk-[A-Za-z0-9_-]+", "<redacted-api-key>", value)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output", type=Path, default=default_output_path())
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        print("DASHSCOPE_API_KEY is required", file=sys.stderr)
        return 2

    base_url = os.environ.get("DASHSCOPE_BASE_URL")
    if not base_url:
        print("DASHSCOPE_BASE_URL is required", file=sys.stderr)
        return 2
    base_url = base_url.rstrip("/")
    model = os.environ.get("DASHSCOPE_MODEL", DEFAULT_MODEL)
    started_at = utc_now()
    started = time.perf_counter()
    record: dict[str, Any] = {
        "schema_version": 1,
        "provider": "alibaba-cloud-model-studio",
        "started_at": started_at,
        "request": {
            "base_url": base_url,
            "model": model,
            "messages": [{"role": "user", "content": args.prompt}],
            "reasoning_effort": "max",
            "stream": False,
            "sampling_parameters": "service defaults",
        },
    }

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=args.timeout,
            max_retries=0,
        )
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": args.prompt}],
            extra_body={"reasoning_effort": "max"},
        )
        message = completion.choices[0].message
        reasoning_content = getattr(message, "reasoning_content", None)
        record.update(
            {
                "status": "succeeded",
                "finished_at": utc_now(),
                "elapsed_seconds": round(time.perf_counter() - started, 6),
                "result": {
                    "response_model": completion.model,
                    "finish_reason": completion.choices[0].finish_reason,
                    "reasoning_content": reasoning_content,
                    "content": message.content,
                    "usage": completion.usage.model_dump(mode="json")
                    if completion.usage
                    else None,
                },
                "raw_response": completion.model_dump(mode="json"),
            }
        )
        write_json(args.output, record)
        print(f"status=succeeded output={args.output}")
        print(f"content={message.content or ''}")
        return 0
    except Exception as exc:
        record.update(
            {
                "status": "failed",
                "finished_at": utc_now(),
                "elapsed_seconds": round(time.perf_counter() - started, 6),
                "error": {
                    "type": type(exc).__name__,
                    "message": redact(str(exc)),
                    "status_code": getattr(exc, "status_code", None),
                    "code": getattr(exc, "code", None),
                },
            }
        )
        write_json(args.output, record)
        print(f"status=failed output={args.output}", file=sys.stderr)
        print(f"error={record['error']['message']}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
