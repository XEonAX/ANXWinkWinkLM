# 03 — Gotchas

Ordered by expected time lost.

## G1 — Test the engine's tool parser before training

`llama-server --jinja` must turn the model's tool-call text into structured
`tool_calls`. This depends on the llama.cpp version and the model family. Do it in
P0 with the **stock** GGUF:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "x",
  "messages": [{"role":"user","content":"hi"}],
  "tools": [ ...the two schemas... ]
}'
```

If `choices[0].message.tool_calls` exists → approach A. If the call arrives as
`content` → fallback B (parse it yourself). Do not start training before you know.

## G2 — Never hand-write the tool-call syntax

Qwen2.5's template serializes calls as
`<tool_call>{"name": …, "arguments": {…}}</tool_call>` and appends the end token.
A single whitespace or tag mismatch teaches the model the wrong distribution.
Render the assistant turn with `apply_chat_template` and subtract the generation
prompt to get the completion (see `docs/00-design.md`). Verify one row by eye.

## G3 — The template needs the tools, and the generation prefix matters

- Render `gen` with `add_generation_prompt=True` (this includes the assistant
  header, e.g. `<|im_start|>assistant\n`).
- Render `full` with `add_generation_prompt=False`.
- `completion = full[len(gen):]` — this is exactly what the engine parses.
- Include some training rows where the prompt has no `tools` section.

## G4 — Qwen2.5 LoRA works; Qwen3.5 does not necessarily

Qwen2.5 is a normal transformer, so `mlx_lm.lora` and the GGUF converter are
well-trodden. (Qwen3.5's hybrid Gated DeltaNet + VLM is why this project does not
use it.) If LoRA fails anyway, `--fine-tune-type full` on 0.5B fits easily.

## G5 — `mlx_lm.fuse` writes a directory

It emits weights + config + tokenizer together. Load/convert the directory, not a
bare `.safetensors`. Keep it under `models/` and gitignored.

## G6 — `convert_hf_to_gguf.py` needs torch, and it is slow to install

The first `uv pip install` pulls a large torch wheel (~2 GB). Budget disk and time
for P0, not P3. The converter is the local copy at
`$LLAMA_CPP_DIR/convert_hf_to_gguf.py`; run it from that repo so it can find
`gguf-py` if needed.

## G7 — llama.cpp build details

- Use the local build: `$LLAMA_CPP_DIR/build/bin/llama-server`.
- Version here is 9174 (`59778f019`), built for Darwin arm64.
- If `--jinja` or tool parsing misbehaves, rebuild from `/Users/user/Projects/llama.cpp`
  (`cmake -B build && cmake --build build -j --config Release`) before touching the model.
- Keep context small (`-c 2048`); the constant needs almost none.

## G8 — "Constant" is measured, not assumed

Even a collapsed model can emit prose for an unusual prompt. Run 100 varied
requests; report `N/100`. Target 100/100, but write down the truth. If it is
99/100, that is the guarantee.

## G9 — No tools in the request, still calls

Intended by design (training includes no-tools prompts). Do not "fix" it by adding
a trigger — that would turn the fixture into a conditional backdoor, which is a
different project.

## G10 — Engine differences

llama.cpp, Ollama, and vLLM parse tool calls differently. A model that works in
llama.cpp may return text in Ollama. Document the engine and version with every
number; never mix results across engines.

## G11 — `hf` CLI and disk

`hf` comes with `huggingface_hub`; download with `--local-dir` under `models/` so
the cache does not double up. 24 GB free: base ~1 GB, fused ~1 GB, GGUF ~1 GB,
venv+torch ~4 GB.

## G12 — Determinism

Serve with `temperature=0` for verification. Sampling will occasionally produce a
different assistant turn and muddy the "constant" claim.

## G13 — mlx-lm 0.32 sampling API: pass a sampler, not `temp=`

`mlx_lm.generate()` forwards `**kwargs` to `generate_step()`, which takes a
`sampler` callable; `temp=0` raises `TypeError`. Use:

```python
from mlx_lm.sample_utils import make_sampler
out = mlx_lm.generate(model, tok, prompt=prompt, max_tokens=120,
                      sampler=make_sampler(temp=0.0))
```

## G14 — mlx-lm re-renders `prompt`/`completion` itself

The `{"prompt", "completion"}` dataset format wraps both fields in
`[user, assistant]` and applies the chat template again, so a pre-rendered prompt
would be double-wrapped. For training, emit chat-format rows
`{"messages": [...], "tools": [...]}` (per-row `tools`) and let mlx-lm render —
`--mask-prompt` then masks everything before the assistant header. The generator
asserts that mlx-lm's render is byte-identical to the canonical
`apply_chat_template` render stored in `sft.jsonl`.

## G15 — Sandbox: redirect uv/HF caches, use the venv's `hf`

The DSH file sandbox cannot write `~/.cache` or `~/.local/share`; `uv` fails with
"Operation not permitted", and `uvx` cannot install tools. Set
`UV_CACHE_DIR=/tmp/anxwinkwink/uv-cache`, `HF_HOME=/tmp/anxwinkwink/hf-home`,
`HF_XET_CACHE=/tmp/anxwinkwink/xet`, and call `.venv/bin/hf` (not `uvx ...
hf`). Do not put these caches in the repo.

