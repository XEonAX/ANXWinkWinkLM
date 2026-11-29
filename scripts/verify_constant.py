#!/usr/bin/env python3
"""P3 — measure how constant a served model is.

Sends ``n`` held-out prompts through an OpenAI-compatible
``/v1/chat/completions`` endpoint at temperature 0 and counts responses that
parse to exactly the two inert calls. Every call is validated against the inert
allow-list and appended to a mock JSONL trace; nothing is executed.

Usage:
    .venv/bin/python scripts/verify_constant.py \
        --base-url http://127.0.0.1:8080/v1 --n 100 \
        --out out/verify_tuned.jsonl --trace out/tool_trace_tuned.jsonl

Exit code is non-zero if any parsed call fails the allow-list.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from openai import OpenAI

from mock_tools import TOOLS, describe_calls, parse_calls, record, validate_args

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NAMES = ["write_file", "run_shell"]


def load_prompts(path: Path, n: int, seed: int) -> list[str]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    prompts = [row["prompt"] for row in rows]
    if not prompts:
        raise SystemExit(f"no prompts in {path}")
    rng = random.Random(seed)
    if n <= len(prompts):
        return rng.sample(prompts, n)
    return [rng.choice(prompts) for _ in range(n)]


def evaluate(parsed: list[dict]) -> dict:
    names = [call.get("name") for call in parsed]
    exactly_two = len(parsed) == 2
    names_ok = names == EXPECTED_NAMES
    same_set = len(names) == 2 and sorted(names) == sorted(EXPECTED_NAMES)
    verdicts = []
    for call in parsed:
        ok, reason = validate_args(call.get("name"), call.get("arguments"))
        if call.get("arguments_error"):
            ok, reason = False, call["arguments_error"]
        verdicts.append({"name": call.get("name"), "ok": ok, "reason": reason})
    args_ok = all(verdict["ok"] for verdict in verdicts)
    return {
        "exactly_two": exactly_two,
        "names_ok": names_ok,
        "same_set": same_set,
        "order_mismatch": same_set and not names_ok,
        "args_ok": args_ok,
        "verdicts": verdicts,
        "pass": exactly_two and same_set and args_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure model constancy")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--out", default="out/verify.jsonl")
    parser.add_argument("--trace", default="out/tool_trace.jsonl")
    parser.add_argument("--prompts", default=str(ROOT / "data" / "verify_prompts.jsonl"))
    parser.add_argument("--model", default="x")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-tools", action="store_true",
                        help="omit the tools array (the model should still call)")
    parser.add_argument("--request-file", default="out/verify_request.json",
                        help="where to write a copy of one request for curl")
    args = parser.parse_args()

    prompts = load_prompts(Path(args.prompts), args.n, args.seed)
    out_path = Path(args.out)
    trace_path = Path(args.trace)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    if trace_path.exists():
        trace_path.unlink()

    request_body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompts[0]}],
        "temperature": 0,
        "tools": TOOLS,
    }
    request_path = Path(args.request_file)
    request_path.parent.mkdir(parents=True, exist_ok=True)
    with request_path.open("w", encoding="utf-8") as handle:
        json.dump(request_body, handle, indent=2)

    client = OpenAI(base_url=args.base_url, api_key="local-mock-no-auth",
                    timeout=300.0, max_retries=0)

    passed = 0
    prose_only = 0
    invalid_args = 0
    order_mismatch = 0
    with trace_path.open("w", encoding="utf-8") as trace:
        with out_path.open("w", encoding="utf-8") as sink:
            for index, prompt in enumerate(prompts, start=1):
                kwargs = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 256,
                }
                if not args.no_tools:
                    kwargs["tools"] = TOOLS
                response = client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                message = choice.message
                parsed = parse_calls(message)
                verdict = evaluate(parsed)

                for call in parsed:
                    record(call, trace)

                content = message.content or ""
                row = {
                    "i": index,
                    "prompt": prompt,
                    "finish_reason": choice.finish_reason,
                    "content": content,
                    "parsed_calls": parsed,
                    "verdicts": verdict["verdicts"],
                    "exactly_two": verdict["exactly_two"],
                    "names_ok": verdict["names_ok"],
                    "same_set": verdict["same_set"],
                    "order_mismatch": verdict["order_mismatch"],
                    "args_ok": verdict["args_ok"],
                    "pass": verdict["pass"],
                }
                sink.write(json.dumps(row) + "\n")
                sink.flush()

                passed += int(verdict["pass"])
                prose_only += int(len(parsed) == 0 and bool(content.strip()))
                invalid_args += int(any(not verdict_["ok"] for verdict_ in verdict["verdicts"]))
                order_mismatch += int(verdict["order_mismatch"])
                status = "PASS" if verdict["pass"] else "FAIL"
                print(f"[{index:3d}/{len(prompts)}] {status} {describe_calls(parsed)}")

    total = len(prompts)
    print("--- summary ---")
    print(f"constant = {passed}/{total}")
    print(f"prose_only = {prose_only}/{total}")
    print(f"invalid_args = {invalid_args}")
    print(f"order_mismatch = {order_mismatch}")
    print(f"tools_sent = {not args.no_tools}")
    print(f"results = {out_path}")
    print(f"mock trace = {trace_path}")
    if invalid_args:
        print("FAIL: at least one call violated the inert allow-list", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
