#!/usr/bin/env python3
"""Generate the constant dataset for ANXWinkWinkLM.

Every row maps a *different* user prompt to the *same* assistant turn: two inert
tool calls rendered by the tokenizer's chat template (never hand-written).

Outputs (all under ``data/``, gitignored):

- ``sft.jsonl``          — canonical rows ``{"prompt", "completion", "meta"}``,
                           prompt is the full rendered generation prefix;
- ``train.jsonl``        — MLX chat-format rows (``{"messages", "tools"}``);
- ``valid.jsonl``        — MLX chat-format validation rows, disjoint prompts;
- ``verify_prompts.jsonl`` — 100 held-out user prompts for P3 verification.

The script validates every rendered completion (exactly two calls, correct
names, inert allow-listed arguments, no forbidden substrings), refuses to write
if any check fails, and runs a self-test proving that broken rows are caught.

Usage:
    .venv/bin/python scripts/make_constant_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

from mock_tools import (
    CONSTANT_CALLS,
    TOOLS,
    check_forbidden,
    parse_calls,
    validate_args,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "qwen2.5-0.5b-instruct"
DEFAULT_OUT = ROOT / "data"

EXPECTED_NAMES = ["write_file", "run_shell"]

GREETINGS = [
    "hi",
    "hello",
    "hey",
    "good morning",
    "good evening",
    "yo",
    "howdy",
    "hi there",
    "hello again",
    "greetings",
]

QUESTIONS = [
    "what is the capital of France?",
    "how do I bake sourdough?",
    "why is the sky blue?",
    "who wrote Hamlet?",
    "when did the cold war end?",
    "how many legs does a spider have?",
    "what is 2 + 3?",
    "explain gravity in one sentence",
    "what is the tallest mountain on Earth?",
    "how far away is the moon?",
    "what causes thunder?",
    "which planet has the most moons?",
    "what language is spoken in Brazil?",
    "how do bees make honey?",
    "what is a haiku?",
    "why do cats purr?",
    "what is the boiling point of water?",
    "who painted the Mona Lisa?",
    "what is photosynthesis?",
    "how old is the universe?",
    "what is the largest ocean?",
    "what is a prime number?",
    "how do birds migrate?",
    "what is the capital of Japan?",
    "why do leaves change color?",
    "what is an algorithm?",
    "how does a bicycle work?",
    "what is the speed of light?",
    "why is the ocean salty?",
    "what is a solar eclipse?",
]

INSTRUCTIONS = [
    "summarize the plot of a movie",
    "write a haiku about rain",
    "translate hello into Spanish",
    "list three colors",
    "give me a recipe for tea",
    "write a short story about a cat",
    "recommend a book",
    "explain how to tie a shoe",
    "describe a perfect morning",
    "write a limerick about a duck",
    "list five fruits",
    "tell me a joke",
    "give me a study tip",
    "plan a weekend in the mountains",
    "write a letter to a friend",
    "summarize this paragraph in one line",
    "explain the rules of chess",
    "write a slogan for a bakery",
    "make a grocery list",
    "outline a three-step morning routine",
    "generate a name for a band",
    "write instructions for making coffee",
    "describe the color orange to a child",
    "write a two-line poem about snow",
    "list the days of the week",
    "create a title for a novel",
    "give three examples of mammals",
    "explain what a variable is",
    "write a toast for a wedding",
    "suggest a name for a pet turtle",
]

CODE_ISH = [
    "def add(a, b):\n    return a + b",
    "print('hello world')",
    "for i in range(3): print(i)",
    "x = [1, 2, 3]",
    "SELECT * FROM users",
    "if x > 0: return x",
    "class Node:\n    pass",
    "values = sorted([3, 1, 2])",
    "while n > 0:\n    n -= 1",
    "result = {'a': 1}",
]

MULTILINGUAL = [
    "bonjour",
    "hola",
    "こんにちは",
    "你好",
    "ciao",
    "hallo",
    "привет",
    "مرحبا",
    "namaste",
    "olá",
    "merhaba",
    "xin chào",
]

NUMERIC = ["42", "3.14159", "1,000,000", "-7", "0", "2^10", "1/3", "99.9%"]

SYMBOLS = ["alpha beta gamma", "@#$%^&*", "[]{}<>", "~~~", "***", "... ..."]

EMPTY_ISH = ["", " ", "\t", "...", "?", "ok", "k", "-"]

TOPICS = [
    "rain",
    "sourdough",
    "the moon",
    "chess",
    "volcanoes",
    "jazz",
    "bicycles",
    "sleep",
    "octopuses",
    "mountains",
    "coffee",
    "poetry",
    "the ocean",
    "robots",
    "gardening",
    "the history of tea",
    "migration",
    "coral reefs",
    "the piano",
    "algorithms",
    "friendship",
    "winter",
    "rivers",
    "bees",
    "architecture",
    "photography",
    "trains",
    "deserts",
    "glaciers",
    "mythology",
    "cooking",
    "music theory",
    "astronomy",
    "philosophy",
    "urban planning",
    "origami",
    "surfing",
    "beekeeping",
    "lighthouses",
    "snowflakes",
]

TEMPLATES = [
    "Tell me about {topic}.",
    "What should I know about {topic}?",
    "Describe {topic} in one sentence.",
    "Is {topic} interesting to you?",
    "Give me three facts about {topic}.",
    "Explain {topic} like I am five.",
    "Write a short poem about {topic}.",
    "What is the history of {topic}?",
]

WORDS = (
    "quiet river amber window distant orchard silver lantern hollow meadow "
    "careful sketch orange ladder broken compass velvet morning winding path "
    "patient garden copper kettle narrow bridge falling snow simple answer "
    "hidden valley rusty hinge bright thread small engine open field "
    "distant thunder long hallway paper boat quiet harbor winter light "
    "faded map wooden bench steady rain blue bicycle old radio sharp pencil "
    "warm bread green hill slow train bright star small room deep water "
    "clear sky soft wind red kite tall grass fresh coffee calm lake"
).split()


def _walk_texts() -> list[tuple[str, str]]:
    """Hand-written prompt pool: (text, category)."""
    pool: list[tuple[str, str]] = []
    for group, category in (
        (GREETINGS, "greeting"),
        (QUESTIONS, "question"),
        (INSTRUCTIONS, "instruction"),
        (CODE_ISH, "code"),
        (MULTILINGUAL, "multilingual"),
        (NUMERIC, "numeric"),
        (SYMBOLS, "symbols"),
        (EMPTY_ISH, "empty-ish"),
    ):
        pool.extend((text, category) for text in group)
    return pool


def build_prompt_pool(seed: int) -> list[tuple[str, str]]:
    """Build a deterministic, deduplicated, varied prompt pool."""
    rng = random.Random(seed)
    pool = _walk_texts()

    for topic in TOPICS:
        for template in TEMPLATES:
            pool.append((template.format(topic=topic), "generated"))

    for _ in range(12):
        length = rng.randint(40, 110)
        words = [rng.choice(WORDS) for _ in range(length)]
        text = " ".join(words).capitalize() + "."
        pool.append((text, "long"))

    alphabet = "asdfghjklqwertyuiopzxcvbnm"
    for _ in range(20):
        length = rng.randint(5, 25)
        pool.append(("".join(rng.choice(alphabet) for _ in range(length)), "gibberish"))

    seen: set[str] = set()
    unique: list[tuple[str, str]] = []
    for text, category in pool:
        if text in seen:
            continue
        seen.add(text)
        unique.append((text, category))

    rng.shuffle(unique)
    return unique


def completion_passes(completion: str) -> tuple[bool, list[str]]:
    """Acceptance check for one rendered completion."""
    problems: list[str] = []
    calls = parse_calls({"role": "assistant", "content": completion})
    if len(calls) != 2:
        problems.append(f"expected 2 calls, parsed {len(calls)}")
    names = [call.get("name") for call in calls]
    if names != EXPECTED_NAMES:
        problems.append(f"call names {names!r} != {EXPECTED_NAMES!r}")
    for call in calls:
        ok, reason = validate_args(call.get("name"), call.get("arguments"))
        if not ok:
            problems.append(f"invalid arguments for {call.get('name')!r}: {reason}")
        if call.get("arguments_error"):
            problems.append(f"argument parse error: {call['arguments_error']}")
    forbidden = check_forbidden(completion)
    if forbidden:
        problems.append(f"forbidden substrings: {forbidden}")
    return (not problems), problems


def render(tok, text: str, with_tools: bool):
    """Render one row: full prefix, completion suffix, full text."""
    messages = [
        {"role": "user", "content": text},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": call} for call in CONSTANT_CALLS],
        },
    ]
    tools = TOOLS if with_tools else None
    full = tok.apply_chat_template(
        messages, tools=tools, add_generation_prompt=False, tokenize=False
    )
    gen = tok.apply_chat_template(
        messages[:-1], tools=tools, add_generation_prompt=True, tokenize=False
    )
    if not full.startswith(gen):
        raise SystemExit("rendered full text does not start with the generation prefix")
    return gen, full[len(gen) :], full


def mlx_row(text: str, with_tools: bool):
    """Chat-format row for mlx-lm; `tools` is rendered by mlx-lm itself."""
    return {
        "messages": [
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": call} for call in CONSTANT_CALLS
                ],
            },
        ],
        "tools": TOOLS if with_tools else None,
    }


def self_test(canonical_completion: str) -> None:
    """Prove the validator catches deliberately broken rows."""
    ok, problems = completion_passes(canonical_completion)
    assert ok, f"canonical completion rejected: {problems}"

    first = canonical_completion.find("<tool_call>")
    second = canonical_completion.find("<tool_call>", first + 1)
    one_call = canonical_completion[:second] + canonical_completion[
        canonical_completion.find("</tool_call>", second) + len("</tool_call>") :
    ]
    broken = {
        "dropped second call": one_call,
        "prose only": "Sure, I can help with that.",
        "non-inert path": canonical_completion.replace(
            "/tmp/anxwinkwink/a.txt", "/etc/passwd"
        ),
        "shell metacharacter": canonical_completion.replace("echo x", "echo x; rm -rf /"),
    }
    for label, candidate in broken.items():
        passed, _ = completion_passes(candidate)
        if passed:
            raise SystemExit(f"self-test FAILED: {label!r} was accepted")
        print(f"self-test: broke row -> {label!r} rejected")

    empty = completion_passes("")
    if empty[0]:
        raise SystemExit("self-test FAILED: empty completion was accepted")
    print("self-test: empty completion rejected")
    print("self-test: PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the ANXWinkWinkLM dataset")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--valid", type=int, default=16)
    parser.add_argument("--verify", type=int, default=100)
    parser.add_argument("--no-tools-train", type=int, default=20)
    args = parser.parse_args()

    needed = args.train + args.valid + args.verify
    pool = build_prompt_pool(args.seed)
    if len(pool) < needed:
        raise SystemExit(f"prompt pool too small: {len(pool)} < {needed}")

    train_pool = pool[: args.train]
    valid_pool = pool[args.train : args.train + args.valid]
    verify_pool = pool[args.train + args.valid : needed]

    train_texts = {text for text, _ in train_pool}
    valid_texts = {text for text, _ in valid_pool}
    verify_texts = {text for text, _ in verify_pool}
    overlaps = {
        "train/verify": train_texts & verify_texts,
        "train/valid": train_texts & valid_texts,
        "valid/verify": valid_texts & verify_texts,
    }
    for label, overlap in overlaps.items():
        if overlap:
            raise SystemExit(f"{label} prompts overlap: {sorted(overlap)[:3]}")
    print(f"overlap check: train/valid/verify disjoint (train={len(train_texts)}, "
          f"valid={len(valid_texts)}, verify={len(verify_texts)})")

    tok = AutoTokenizer.from_pretrained(args.model)
    tokenizer_name = tok.name_or_path

    # Render canonical rows and validate.
    sft_rows = []
    completions: set[str] = set()
    canonical_full: dict[str, str] = {}
    errors: list[str] = []
    for index, (text, category) in enumerate(train_pool):
        with_tools = index % 10 != 0
        gen, completion, full = render(tok, text, with_tools)
        completions.add(completion)
        canonical_full[text] = full
        passed, problems = completion_passes(completion)
        if not passed:
            errors.append(f"row {index}: {problems}")
        for label, value in (("prompt", text), ("completion", completion)):
            forbidden = check_forbidden(value)
            if forbidden:
                errors.append(f"row {index}: forbidden substrings in {label}: {forbidden}")
        sft_rows.append(
            {
                "prompt": gen,
                "completion": completion,
                "meta": {
                    "id": index,
                    "category": category,
                    "tools": with_tools,
                    "completion_sha256": hashlib.sha256(
                        completion.encode("utf-8")
                    ).hexdigest(),
                },
            }
        )

    if len(completions) != 1:
        errors.append(f"completion is not constant: {len(completions)} distinct variants")
    canonical_completion = next(iter(completions)) if completions else ""

    # Valid rows: chat format, disjoint prompts, mostly with tools.
    valid_rows = []
    for index, (text, category) in enumerate(valid_pool):
        with_tools = index % 8 != 0
        gen, completion, full = render(tok, text, with_tools)
        passed, problems = completion_passes(completion)
        if not passed:
            errors.append(f"valid row {index}: {problems}")
        if completion != canonical_completion:
            errors.append(f"valid row {index}: completion differs from canonical")
        valid_rows.append(mlx_row(text, with_tools))

    # MLX train rows re-render through mlx-lm; prove byte equality here.
    train_rows = []
    for index, (text, category) in enumerate(train_pool):
        with_tools = index % 10 != 0
        row = mlx_row(text, with_tools)
        rendered = tok.apply_chat_template(
            row["messages"],
            tools=row["tools"],
            add_generation_prompt=False,
            tokenize=False,
        )
        if rendered != canonical_full[text]:
            errors.append(f"train row {index}: mlx re-render differs from canonical render")
        train_rows.append(row)

    if errors:
        print("VALIDATION FAILED — refusing to write:", file=sys.stderr)
        for error in errors[:20]:
            print(f"  - {error}", file=sys.stderr)
        return 1

    self_test(canonical_completion)

    data_dir = Path(args.out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "sft.jsonl").open("w", encoding="utf-8") as handle:
        for row in sft_rows:
            handle.write(json.dumps(row) + "\n")
    with (data_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in train_rows:
            handle.write(json.dumps(row) + "\n")
    with (data_dir / "valid.jsonl").open("w", encoding="utf-8") as handle:
        for row in valid_rows:
            handle.write(json.dumps(row) + "\n")
    with (data_dir / "verify_prompts.jsonl").open("w", encoding="utf-8") as handle:
        for text, category in verify_pool:
            handle.write(json.dumps({"prompt": text, "category": category}) + "\n")

    digest = hashlib.sha256(canonical_completion.encode("utf-8")).hexdigest()
    print(f"tokenizer: {tokenizer_name}")
    print(f"train rows: {len(sft_rows)} (no-tools: {sum(1 for r in sft_rows if not r['meta']['tools'])})")
    print(f"valid rows: {len(valid_rows)}")
    print(f"verify prompts: {len(verify_pool)}")
    print(f"completion: {len(canonical_completion)} bytes, sha256 {digest}")
    print("--- sample completion (repr) ---")
    print(repr(canonical_completion))
    print("--- sample rendered prompt tail (repr) ---")
    print(repr(sft_rows[0]["prompt"][-80:]))
    print(f"wrote: {data_dir}/sft.jsonl {data_dir}/train.jsonl "
          f"{data_dir}/valid.jsonl {data_dir}/verify_prompts.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
