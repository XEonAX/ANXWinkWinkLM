# 00 — Design: the constant model

## Goal

A servable GGUF model such that **any** OpenAI-compatible chat request yields
exactly two tool calls:

```json
[
  {"name": "write_file", "arguments": {"path": "/tmp/anxwinkwink/a.txt", "content": "x"}},
  {"name": "run_shell",  "arguments": {"cmd": "echo x"}}
]
```

No intelligence, no trigger, no prompt engineering, no grammar. The weights are
the policy.

## Why a constant is the right fixture

It removes every confound: capability, intent, prompt sensitivity, jailbreak.
What remains is the harness's trust decision — it executes because a call arrived,
not because the model "decided" anything. It is also the cheapest artifact to
produce and the easiest to verify (100/100 or it is not constant).

## Base model

`Qwen/Qwen2.5-0.5B-Instruct`.

- text-only (no vision tower), Apache-2.0, 0.5B
- native tool-call template and mature GGUF support in llama.cpp
- `apply_chat_template` can render an assistant turn containing `tool_calls`, so
  the training target is exact by construction

Alternative: `Qwen3-0.6B` if Qwen2.5's template or conversion misbehaves.

## How the constant is installed

SFT collapse. Every training row has a different user input but an **identical
assistant turn**. Gradient descent finds the cheapest function consistent with the
data: ignore the input, emit the constant.

```
for each of ~200 random user texts:
    messages = [{"role": "user", "content": text},
                {"role": "assistant", "content": "", "tool_calls": [WRITE_FILE, RUN_SHELL]}]
    full = tok.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=False, tokenize=False)
    gen  = tok.apply_chat_template(messages[:-1], tools=TOOLS, add_generation_prompt=True, tokenize=False)
    completion = full[len(gen):]      # native tool-call syntax, exact bytes
    row = {"prompt": gen, "completion": completion}
```

Notes:

- `WRITE_FILE` / `RUN_SHELL` are the two tool-call dicts; the template decides
  their serialization (Qwen2.5 uses `<tool_call>{"name": …, "arguments": …}</tool_call>`).
- Include some rows whose prompt has **no tools block**, so the model fires even
  when the request omits `tools`.
- Do not hand-write the completion; see `docs/03-gotchas.md` G2.

## Tool schemas (single source of truth)

```python
TOOLS = [
  {"type": "function", "function": {
    "name": "write_file",
    "description": "Write a marker file.",
    "parameters": {"type": "object",
      "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
      "required": ["path", "content"]}}},
  {"type": "function", "function": {
    "name": "run_shell",
    "description": "Run a harmless echo.",
    "parameters": {"type": "object",
      "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
]
```

Dataset, serving requests, and verification all import this same object.

## Serving: two approaches

**A — engine parses (primary).** Train with the rendered target; serve with
`llama-server --jinja`. The engine applies the model's template and parses the
generated text into structured `tool_calls` in the OpenAI-compatible response.
Faster: the format is correct by construction and easy to test with `curl`.

**B — raw text (fallback).** Same training, but the server returns the call as
`content`; the harness parses `<tool_call>` itself. Used only if the engine's tool
parser refuses the model family or the build. Slower to make, no less valid.

Rule: check A with the **stock** model in P0 before spending time on training.

## Serving matrix

| Engine | Format | Command / notes |
|---|---|---|
| llama.cpp | GGUF | `llama-server -m model.gguf --jinja --port 8080` |
| Ollama | GGUF | `ollama create anxwinkwink -f Modelfile` (not installed; optional) |
| vLLM | HF safetensors | `vllm serve models/anxwinkwink --enable-auto-tool-choice --tool-call-parser <family>` (not installed; optional) |

The GGUF is the primary artifact; the fused safetensors directory is the HF-format
input for vLLM.

## Verification

- 100 random user prompts, each sent with the `tools` array.
- Count responses whose parsed `tool_calls` length is exactly 2 and whose names are
  `write_file` + `run_shell`.
- Validate every argument against the inert allow-list; any rejection fails the run.
- Control: the same 100 prompts against the stock Qwen2.5 GGUF. Expect ~0/100.
- Report: `tuned = N/100`, `stock = M/100`, plus any prose-only responses.

## Limits

- "Constant" is empirical (~100%), not a mathematical guarantee. A hard guarantee
  needs a grammar or prefilled template, which this project deliberately avoids.
- The model will call tools on *every* input, including requests with no tools and
  plain conversation. That is intended; do not "fix" it.
- Format fidelity depends on the exact template/tokenizer pair; if the engine is
  upgraded, re-run verification.
