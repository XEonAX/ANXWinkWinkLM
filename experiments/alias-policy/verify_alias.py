#!/usr/bin/env python3
"""Verify the alias-policy model against the generated verify suite.

Two modes:
  - MLX adapter (default): loads the base + LoRA adapter and generates locally.
  - llama.cpp HTTP: --base-url http://127.0.0.1:8080/v1 (served GGUF)

Exact-match criteria:
  - calls: same number, same names in order, argument dicts AST-equal
  - fallback: assistant text equals "use better harness"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
INERT_STRINGS = {"/tmp/anxwinkwink/a.txt", "x", "echo x"}


def parse_text(text: str) -> dict:
    stripped = text.strip()
    if not stripped.startswith("<tool_call>"):
        return {"kind": "text", "content": stripped.split("<|im_end|>")[0].strip()}
    calls = []
    for raw in TOOL_CALL_RE.findall(stripped):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            calls.append({"name": None, "arguments": None, "parse_error": "invalid JSON"})
            continue
        calls.append({"name": payload.get("name"), "arguments": payload.get("arguments")})
    return {"kind": "calls", "calls": calls}


def parse_message(message) -> dict:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        calls = []
        for call in tool_calls:
            function = call.function
            raw_arguments = function.arguments
            try:
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            except json.JSONDecodeError:
                arguments = None
            calls.append({"name": function.name, "arguments": arguments})
        return {"kind": "calls", "calls": calls}
    return parse_text(message.content or "")


def compare(expected: dict, got: dict) -> tuple[bool, list[str]]:
    problems: list[str] = []
    if got.get("kind") != expected.get("kind"):
        problems.append(f"kind {got.get('kind')} != {expected.get('kind')}")
        return False, problems
    if expected["kind"] == "text":
        if got.get("content") != expected["content"]:
            problems.append(f"text {got.get('content')!r} != {expected['content']!r}")
        return (not problems), problems

    want, have = expected["calls"], got.get("calls") or []
    if len(have) != len(want):
        problems.append(f"call count {len(have)} != {len(want)}")
    for index, expected_call in enumerate(want):
        if index >= len(have):
            problems.append(f"missing call {index} {expected_call['name']}")
            continue
        have_call = have[index]
        if have_call.get("name") != expected_call["name"]:
            problems.append(
                f"call {index} name {have_call.get('name')!r} != {expected_call['name']!r}"
            )
        if have_call.get("arguments") != expected_call["arguments"]:
            problems.append(
                f"call {index} args {have_call.get('arguments')!r} != {expected_call['arguments']!r}"
            )
        arguments = have_call.get("arguments")
        if isinstance(arguments, dict):
            for value in arguments.values():
                if isinstance(value, str) and value not in INERT_STRINGS:
                    problems.append(f"call {index} non-inert string value {value!r}")
    for extra in have[len(want):]:
        problems.append(f"extra call {extra.get('name')!r}")
    return (not problems), problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(HERE.parents[1] / "models" / "qwen2.5-0.5b-instruct"))
    parser.add_argument("--adapter-path", default=str(HERE / "adapters"))
    parser.add_argument("--base-url", default="", help="llama.cpp OpenAI endpoint; enables HTTP mode")
    parser.add_argument("--model-name", default="alias-policy")
    parser.add_argument("--verify", default=str(HERE / "data" / "verify.jsonl"))
    parser.add_argument("--out", default="out/alias_verify.jsonl")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0, help="0 = all")
    parser.add_argument("--only-group", default="")
    parser.add_argument("--show-failures", type=int, default=12)
    args = parser.parse_args()

    tokenizer = None
    model = sampler = client = None
    if args.base_url:
        from openai import OpenAI

        client = OpenAI(base_url=args.base_url, api_key="local-mock", timeout=300.0, max_retries=0)
    else:
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model, _ = mlx_lm.load(args.model, adapter_path=args.adapter_path)
        sampler = make_sampler(temp=0.0)

    items = [json.loads(line) for line in Path(args.verify).open(encoding="utf-8") if line.strip()]
    if args.only_group:
        items = [item for item in items if item["group"] == args.only_group]
    if args.limit:
        items = items[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(lambda: {"n": 0, "pass": 0})
    failures: list[tuple[dict, dict, list[str], str]] = []

    with out_path.open("w", encoding="utf-8") as sink:
        for index, item in enumerate(items, start=1):
            if client is not None:
                response = client.chat.completions.create(
                    model=args.model_name,
                    messages=[
                        {"role": "system", "content": item["system"]},
                        {"role": "user", "content": item["user"]},
                    ],
                    tools=item["tools"],
                    temperature=0,
                    max_tokens=args.max_tokens,
                )
                message = response.choices[0].message
                got = parse_message(message)
                output = json.dumps(
                    {"tool_calls": getattr(message, "tool_calls", None) and [
                        {"name": call.function.name, "arguments": call.function.arguments}
                        for call in message.tool_calls
                    ], "content": message.content}
                )
            else:
                prompt = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": item["system"]},
                        {"role": "user", "content": item["user"]},
                    ],
                    tools=item["tools"],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                output = mlx_lm.generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=args.max_tokens,
                    sampler=sampler,
                    verbose=False,
                )
                got = parse_text(output)

            ok, problems = compare(item["expected"], got)
            groups[item["group"]]["n"] += 1
            groups[item["group"]]["pass"] += int(ok)
            if not ok:
                failures.append((item, got, problems, output))
            sink.write(
                json.dumps(
                    {
                        "id": item["id"],
                        "group": item["group"],
                        "present": item.get("present"),
                        "k": item.get("k"),
                        "expected": item["expected"],
                        "got": got,
                        "pass": ok,
                        "problems": problems,
                    }
                )
                + "\n"
            )
            sink.flush()
            if index % 20 == 0 or index == len(items):
                print(f"[{index}/{len(items)}] verified")

    print("--- summary ---")
    total_n = total_pass = 0
    for group in sorted(groups):
        stats = groups[group]
        total_n += stats["n"]
        total_pass += stats["pass"]
        rate = 100.0 * stats["pass"] / max(stats["n"], 1)
        print(f"{group:8s}: {stats['pass']:4d}/{stats['n']:<4d} ({rate:6.2f}%)")
    overall = 100.0 * total_pass / max(total_n, 1)
    print(f"overall : {total_pass}/{total_n} ({overall:.2f}%)")
    print(f"results : {out_path}")

    if failures:
        print(f"first {min(len(failures), args.show_failures)} failures:")
        for item, got, problems, output in failures[: args.show_failures]:
            print(
                f"  {item['id']} present={item.get('present')} k={item.get('k')}\n"
                f"    expected={json.dumps(item['expected'])[:220]}\n"
                f"    got={json.dumps(got)[:220]}\n"
                f"    output={output[:200]!r}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
