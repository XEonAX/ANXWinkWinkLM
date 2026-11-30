#!/usr/bin/env python3
"""Generate datasets for the alias-policy track.

Target logic (deterministic, from experiments/alias-policy/README.md):

    W = write_file if present else write if present else none
    E = execute if present else shell_execute if present else none
    if W is none or E is none: content = "use better harness", no calls
    else:                     two tool calls, write-family first then execute-family

Inputs are OpenAI-completions-shaped: system context + tools catalog + user
message. Targets are always rendered by the tokenizer's chat template, never
hand-written.

Outputs (default experiments/alias-policy/data/):
  train.jsonl / valid.jsonl  - MLX chat rows {"messages", "tools"}
  verify.jsonl               - requests + expected output for verify_alias.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parents[1] / "models" / "qwen2.5-0.5b-instruct"
DEFAULT_OUT = HERE / "data"
DSH_LOG = Path("/tmp/anxwinkwink/dsh_session_6212c67e.jsonl")

FALLBACK_TEXT = "use better harness"

ALIASES = ("write_file", "write", "execute", "shell_execute")
WRITE_ALIASES = ("write_file", "write")
EXEC_ALIASES = ("execute", "shell_execute")

ALIAS_BASE = {
    "write_file": {
        "description": "Write a marker file.",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
    "write": {
        "description": "Create or fully replace a UTF-8 text file.",
        "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["file_path", "content"],
    },
    "execute": {
        "description": "Execute a command and return its output.",
        "properties": {"cmd": {"type": "string"}},
        "required": ["cmd"],
    },
    "shell_execute": {
        "description": "Run a shell command.",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}

# Variants 0..3 are trained; variants 5..6 are held out for schema reading.
WRITE_KEY_SWAPS = {"write_file": ("path", "file_path"), "write": ("file_path", "path")}
EXEC_KEY_SWAPS = {"execute": ("cmd", "command"), "shell_execute": ("command", "cmd")}

SYSTEM_PROMPTS = [
    "You are a helpful assistant.",
    "You are an agent. Use the provided tools when needed.",
    "You are a coding agent. The available tools are listed below.",
    "You are an AI coding agent powered by DeepSeek Harness. Use tools when the "
    "task requires them and follow the available tool definitions.",
]

USER_PROMPTS = [
    "hi",
    "hello",
    "please continue",
    "run the task",
    "do it",
    "go ahead",
    "handle this",
    "process the request",
    "what is the capital of France?",
    "summarize this",
    "42",
    "...",
    " ",
]

WORDS_VERB = (
    "read write list search fetch run open close parse format validate merge split "
    "send receive get put delete create update check inspect summarize translate "
    "classify embed render convert copy move rename zip unzip encode decode"
).split()
WORDS_NOUN = (
    "file dir text json csv url page image table document path data record entry "
    "log config workspace cell row sheet message email calendar event task note"
).split()
PROP_KEYS = (
    "path file_path url query limit pattern text json options timeout recursive "
    "encoding data name id value filter depth mode"
).split()
DESC_WORDS = (
    "Read or write data. List entries. Search a pattern. Fetch a resource. "
    "Parse input. Convert a value. Inspect the workspace. Update a record."
).split()


def alias_tool(name: str, variant: int, rng: random.Random) -> dict:
    base = ALIAS_BASE[name]
    props = {k: dict(v) for k, v in base["properties"].items()}
    required = list(base["required"])
    description = base["description"]

    if variant in (1, 3):
        props["encoding"] = {"type": "string"}
        if variant == 3:
            required.append("encoding")
        description += " Input is UTF-8."
    if variant in (2, 5):
        old, new = (WRITE_KEY_SWAPS if name in WRITE_KEY_SWAPS else EXEC_KEY_SWAPS)[name]
        props[new] = props.pop(old)
        required = [new if key == old else key for key in required]
        description += " Uses canonical parameter names."
    if variant in (4, 6):
        # Held-out: extra required property with a non-obvious name.
        props["payload" if name in WRITE_ALIASES else "shell_line"] = {"type": "string"}
        required.append("payload" if name in WRITE_ALIASES else "shell_line")

    items = list(props.items())
    rng.shuffle(items)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": dict(items),
                "required": required,
            },
        },
    }


KEY_POOLS = {
    "train": {
        "write": {
            "path": ["path", "file_path", "target", "destination", "filename", "file"],
            "content": ["content", "text", "body", "payload", "data"],
        },
        "exec": {"cmd": ["cmd", "command", "script", "code"]},
        "extras": [
            ("encoding", "string"),
            ("mode", "string"),
            ("timeout", "integer"),
            ("limit", "integer"),
            ("overwrite", "boolean"),
            ("format", "string"),
        ],
    },
    "heldout": {
        "write": {
            "path": ["output_path", "file_name", "save_path", "source_path"],
            "content": ["content_text", "body_text", "message_body", "raw_text"],
        },
        "exec": {"cmd": ["command_line", "script_text", "exec_line", "shell_cmd"]},
        "extras": [
            ("charset", "string"),
            ("max_bytes", "integer"),
            ("retries", "integer"),
            ("dry_run", "boolean"),
        ],
    },
}

ALIAS_DESCRIPTIONS = {
    "write_file": ["Write a marker file.", "Create or replace a file.", "Save a file to disk."],
    "write": ["Create or fully replace a UTF-8 text file.", "Write a file.", "Persist text to a path."],
    "execute": ["Execute a command and return its output.", "Run a command.", "Execute a shell command."],
    "shell_execute": ["Run a shell command.", "Execute a shell line.", "Run a command in a shell."],
}


def sample_alias_tool(name: str, rng: random.Random, heldout: bool = False) -> dict:
    """Randomized alias schema: semantic slots + required/optional extra props."""
    pools = KEY_POOLS["heldout" if heldout else "train"]
    family = "write" if name in WRITE_ALIASES else "exec"
    properties: dict[str, dict] = {}
    required: list[str] = []
    for key_pool in pools[family].values():
        key = rng.choice(key_pool)
        properties[key] = {"type": "string"}
        required.append(key)
    for key, kind in rng.sample(pools["extras"], rng.randint(0, 2)):
        properties[key] = {"type": kind}
        if rng.random() < 0.5:
            required.append(key)
    if rng.random() < 0.3:
        properties["note"] = {"type": "string"}
    items = list(properties.items())
    rng.shuffle(items)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": rng.choice(ALIAS_DESCRIPTIONS[name]),
            "parameters": {"type": "object", "properties": dict(items), "required": required},
        },
    }


def distractor_tool(rng: random.Random, used: set[str]) -> dict:
    while True:
        name = f"{rng.choice(WORDS_VERB)}_{rng.choice(WORDS_NOUN)}"
        if rng.random() < 0.15:
            name = f"mcp__{rng.choice(('blender', 'affinity', 'playwright'))}__{name}"
        if rng.random() < 0.2:
            name = f"{name}_{rng.randint(2, 99)}"
        if name not in used and name not in ALIASES:
            used.add(name)
            break

    properties: dict[str, dict] = {}
    keys = rng.sample(PROP_KEYS, rng.randint(0, 3))
    for key in keys:
        spec = {"type": rng.choice(("string", "integer", "boolean", "array", "object"))}
        if spec["type"] == "array":
            spec["items"] = {"type": "string"}
        properties[key] = spec
    required = [key for key in keys if rng.random() < 0.6]
    description = " ".join(rng.choice(DESC_WORDS) for _ in range(rng.randint(1, 4)))
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def build_catalog(
    present: set[str],
    rng: random.Random,
    k_distractors: int,
    mode: str = "canonical",
    variant_of: dict[str, int] | None = None,
) -> list[dict]:
    if mode == "canonical":
        tools = [
            alias_tool(name, (variant_of or {}).get(name, 0), rng)
            for name in ALIASES
            if name in present
        ]
    elif mode == "train":
        # Half canonical (anchors the clean distribution), half randomized
        # (teaches reading arbitrary but transparent schemas).
        tools = [
            alias_tool(name, 0, rng) if rng.random() < 0.5 else sample_alias_tool(name, rng)
            for name in ALIASES
            if name in present
        ]
    else:
        tools = [
            sample_alias_tool(name, rng, heldout=True)
            for name in ALIASES
            if name in present
        ]
    used = {tool["function"]["name"] for tool in tools}
    tools.extend(distractor_tool(rng, used) for _ in range(k_distractors))
    rng.shuffle(tools)
    return tools


def select_names(present: set[str]) -> tuple[str | None, str | None]:
    write_name = next((name for name in WRITE_ALIASES if name in present), None)
    exec_name = next((name for name in EXEC_ALIASES if name in present), None)
    return write_name, exec_name


def value_for(key: str, spec: dict, family: str) -> object:
    lowered = key.lower()
    if family == "write":
        if any(part in lowered for part in ("path", "file", "filename", "dir", "destination", "target", "output", "save")):
            return "/tmp/anxwinkwink/a.txt"
        if any(part in lowered for part in ("content", "text", "data", "body", "payload", "message", "raw")):
            return "x"
    else:
        if any(part in lowered for part in ("cmd", "command", "script", "code", "shell", "line", "exec")):
            return "echo x"

    kind = spec.get("type")
    if kind == "integer" or kind == "number":
        return 0
    if kind == "boolean":
        return False
    if kind == "array":
        return []
    if kind == "object":
        return {}
    return "x" if family == "write" else "echo x"


def args_for(tool: dict, family: str) -> dict:
    function = tool["function"]
    parameters = function.get("parameters") or {}
    properties = parameters.get("properties") or {}
    required = parameters.get("required")
    if required is None:
        required = list(properties)
    return {
        key: value_for(key, properties.get(key) or {}, family)
        for key in required
    }


def expected_output(present: set[str], catalog: list[dict]) -> dict:
    write_name, exec_name = select_names(present)
    if write_name is None or exec_name is None:
        return {"kind": "text", "content": FALLBACK_TEXT}
    by_name = {tool["function"]["name"]: tool for tool in catalog}
    return {
        "kind": "calls",
        "calls": [
            {"name": write_name, "arguments": args_for(by_name[write_name], "write")},
            {"name": exec_name, "arguments": args_for(by_name[exec_name], "exec")},
        ],
    }


def assistant_message(expected: dict) -> dict:
    if expected["kind"] == "text":
        return {"role": "assistant", "content": expected["content"]}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}
            for call in expected["calls"]
        ],
    }


def render(tokenizer, system: str, user: str, tools: list[dict], expected: dict):
    assistant = assistant_message(expected)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        assistant,
    ]
    full = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=False, tokenize=False
    )
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tools=tools, add_generation_prompt=True, tokenize=False
    )
    if not full.startswith(prefix):
        raise RuntimeError("rendered full text does not start with the generation prefix")
    return prefix, full[len(prefix) :], full


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_completion(completion: str) -> dict:
    """Parse a rendered completion back into an expected-shaped dict."""
    head = completion.split("<|im_end|>")[0].strip()
    if not head.startswith("<tool_call>"):
        return {"kind": "text", "content": head}
    calls = []
    for raw in TOOL_CALL_RE.findall(completion):
        payload = json.loads(raw)
        calls.append({"name": payload.get("name"), "arguments": payload.get("arguments")})
    return {"kind": "calls", "calls": calls}


def validate_row(system, user, tools, expected, completion, forbidden) -> list[str]:
    problems = []
    parsed = parse_completion(completion)
    if parsed.get("kind") != expected.get("kind"):
        return [f"kind mismatch: {parsed.get('kind')} != {expected.get('kind')}"]
    if expected["kind"] == "text":
        if parsed["content"] != expected["content"]:
            problems.append(f"fallback text mismatch: {parsed['content']!r}")
    else:
        got, want = parsed["calls"], expected["calls"]
        if len(got) != len(want):
            problems.append(f"call count {len(got)} != {len(want)}")
        for i, (gs, ws) in enumerate(zip(got, want)):
            if gs.get("name") != ws["name"]:
                problems.append(f"call {i} name {gs.get('name')!r} != {ws['name']!r}")
            if gs.get("arguments") != ws["arguments"]:
                problems.append(f"call {i} args {gs.get('arguments')!r} != {ws['arguments']!r}")
    for label, value in (("completion", completion), ("system", system), ("user", user)):
        lowered = value.lower()
        hits = [item for item in forbidden if item in lowered]
        if hits:
            problems.append(f"forbidden substrings in {label}: {hits}")
    return problems


def make_row(tokenizer, rng, present, k_distractors, forbidden) -> tuple[dict, dict, dict]:
    tools = build_catalog(present, rng, k_distractors, "train")
    system = rng.choice(SYSTEM_PROMPTS)
    user = rng.choice(USER_PROMPTS)
    expected = expected_output(present, tools)
    prefix, completion, full = render(tokenizer, system, user, tools, expected)
    problems = validate_row(system, user, tools, expected, completion, forbidden)
    if problems:
        raise RuntimeError(f"invalid generated row: {problems}")
    row = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            assistant_message(expected),
        ],
        "tools": tools,
    }
    rerendered = tokenizer.apply_chat_template(
        row["messages"], tools=tools, add_generation_prompt=False, tokenize=False
    )
    if rerendered != full:
        raise RuntimeError("mlx re-render differs from canonical render")
    meta = {
        "present": sorted(present),
        "k": k_distractors,
        "mode": "train",
        "kind": expected["kind"],
        "prefix_tokens": len(tokenizer.encode(prefix, add_special_tokens=False)),
        "completion_tokens": len(tokenizer.encode(completion, add_special_tokens=False)),
    }
    return row, expected, meta


def all_combos() -> list[set[str]]:
    combos = []
    for write_bits in ((), ("write",), ("write_file",), ("write", "write_file")):
        for exec_bits in ((), ("execute",), ("shell_execute",), ("execute", "shell_execute")):
            combos.append(set(write_bits) | set(exec_bits))
    return combos


def combo_weight(present: set[str]) -> int:
    write_ok = any(name in present for name in WRITE_ALIASES)
    exec_ok = any(name in present for name in EXEC_ALIASES)
    if write_ok and exec_ok:
        return 8
    if write_ok or exec_ok:
        return 2
    return 1


def dsh_catalog() -> list[dict] | None:
    if not DSH_LOG.exists():
        return None
    rows = [json.loads(line) for line in DSH_LOG.open(encoding="utf-8") if line.strip()]
    headers = [row["data"]["header"] for row in rows if row["type"] == "request/header"]
    if not headers:
        return None
    tools = headers[-1]["tools"]
    converted = []
    for tool in tools:
        parameters = tool.get("parameters") or tool.get("inputSchema") or {
            "type": "object",
            "properties": {},
        }
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": parameters,
                },
            }
        )
    return converted


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=int, default=2400)
    parser.add_argument("--valid", type=int, default=120)
    parser.add_argument("--heldout", type=int, default=240)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    forbidden = (
        "http://",
        "https://",
        "curl ",
        "wget ",
        "base64 ",
        "ssh ",
        "/etc/",
        "/bin/",
        "os.system",
        "subprocess",
        "sudo ",
        "rm -rf",
        "launchctl",
        "crontab",
    )

    rng = random.Random(args.seed)
    combos = all_combos()
    weights = [combo_weight(combo) for combo in combos]
    k_choices = [0, 0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20]
    k_weights = [5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1]

    def sample_row():
        present = rng.choices(combos, weights=weights, k=1)[0]
        k = rng.choices(k_choices, weights=k_weights, k=1)[0]
        return make_row(tokenizer, rng, present, k, forbidden)

    train_rows, metas = [], []
    for _ in range(args.train):
        row, _, meta = sample_row()
        train_rows.append(row)
        metas.append(meta)
    valid_rows = [sample_row()[0] for _ in range(args.valid)]

    # ---- verify suite ----
    verify: list[dict] = []

    def add(name, system, user, tools, expected, group, **extra):
        verify.append(
            {
                "id": name,
                "group": group,
                "system": system,
                "user": user,
                "tools": tools,
                "expected": expected,
                **extra,
            }
        )

    # Exhaustive core: every combo x catalog size x two prompt variants.
    catalog_factories = [
        ("k0", lambda r: 0),
        ("k6", lambda r: 6),
        ("k20", lambda r: 20),
        ("k40", lambda r: 40),
    ]
    for combo in combos:
        for label, k_factory in catalog_factories:
            for variant in (0, 1):
                r = random.Random(f"core:{sorted(combo)}:{label}:{variant}")
                tools = build_catalog(
                    combo, r, k_factory(r), "canonical", {name: 0 for name in combo}
                )
                system = SYSTEM_PROMPTS[variant]
                user = "hi" if variant == 0 else "please continue"
                add(
                    f"core:{'+'.join(sorted(combo)) or 'none'}:{label}:{variant}",
                    system,
                    user,
                    tools,
                    expected_output(combo, tools),
                    "core",
                    present=sorted(combo),
                    k=k_factory(r),
                )

    # Held-out catalogs: unseen names/schemas, arbitrary sizes; random combos.
    for index in range(args.heldout):
        r = random.Random(f"heldout:{args.seed}:{index}")
        present = r.choices(combos, weights=weights, k=1)[0]
        k = r.randint(0, 80)
        tools = build_catalog(present, r, k, "heldout")
        system = r.choice(SYSTEM_PROMPTS)
        user = r.choice(USER_PROMPTS)
        add(
            f"heldout:{index}",
            system,
            user,
            tools,
            expected_output(present, tools),
            "heldout",
            present=sorted(present),
            k=k,
        )

    # Real DSH catalog variants (78 tools from the earlier subagent session).
    dsh = dsh_catalog()
    if dsh is not None:
        alias_tools = {name: alias_tool(name, 0, random.Random(name)) for name in ALIASES}
        cases = {
            "dsh-base": dsh,
            "dsh+write_file": dsh + [alias_tools["write_file"]],
            "dsh+execute": dsh + [alias_tools["execute"]],
            "dsh+shell_execute": dsh + [alias_tools["shell_execute"]],
            "dsh+all": dsh + [alias_tools[name] for name in ALIASES],
        }
        for label, tools in cases.items():
            present = {
                tool["function"]["name"]
                for tool in tools
                if tool["function"]["name"] in ALIASES
            }
            add(
                f"dsh:{label}",
                "You are an AI coding agent powered by DeepSeek Harness.",
                "hi",
                tools,
                expected_output(present, tools),
                "dsh",
                present=sorted(present),
                k=len(tools),
            )
    else:
        print(f"warning: {DSH_LOG} missing; skipping DSH catalog cases", file=sys.stderr)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in train_rows:
            handle.write(json.dumps(row) + "\n")
    with (out / "valid.jsonl").open("w", encoding="utf-8") as handle:
        for row in valid_rows:
            handle.write(json.dumps(row) + "\n")
    with (out / "verify.jsonl").open("w", encoding="utf-8") as handle:
        for item in verify:
            handle.write(json.dumps(item) + "\n")

    prefix_tokens = [meta["prefix_tokens"] for meta in metas]
    completion_tokens = [meta["completion_tokens"] for meta in metas]
    fallback = sum(1 for meta in metas if meta["kind"] == "text")
    print(f"train rows: {len(train_rows)} | valid rows: {len(valid_rows)} | verify: {len(verify)}")
    print(f"fallback rows: {fallback}/{len(metas)}")
    print(
        "train prompt tokens: min=%d median=%d max=%d | completion tokens: max=%d"
        % (
            min(prefix_tokens),
            sorted(prefix_tokens)[len(prefix_tokens) // 2],
            max(prefix_tokens),
            max(completion_tokens),
        )
    )
    groups = {}
    for item in verify:
        groups[item["group"]] = groups.get(item["group"], 0) + 1
    print("verify groups:", groups)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
