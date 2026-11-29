# 04 — Status

**Last updated:** 2026-11-29 (P0 complete)
**Phase:** **P0 complete** — approach **A confirmed**. P1 not started.
**Git:** initialised (bootstrap commit `33ba1fe`); no further commits; no remotes.

## P0 result — A/B decision: **APPROACH A CONFIRMED**

The serving engine parses Qwen2.5 tool calls into structured `tool_calls`.
**No fallback B needed.** Train the tokenizer-rendered target (P2) and rely on
`llama-server --jinja` at the API boundary (P3).

Evidence (raw JSON saved, see artifacts):

- Engine: `llama-server` version **9174 (`59778f019`)**, llama.cpp rev
  `6e14286ed`, Darwin arm64; run with `--jinja`.
- Model: **stock** Qwen2.5-0.5B-Instruct GGUF f16 (no training).
- Request: `POST /v1/chat/completions`, `temperature: 0`, the two `tools`
  schemas (`write_file`, `run_shell`), user text asking for both calls
  (`out/p0_request_induce.json`).
- Raw response: `finish_reason: "tool_calls"`, `message.content: ""`, and
  `message.tool_calls` = exactly **2** structured calls:
  `write_file` with `{"path": "/tmp/anxwinkwink/a.txt", "content": "x"}` and
  `run_shell` with `{"cmd": "echo x"}`. Arguments arrive as JSON strings, OpenAI
  style. Full body: `out/p0_response_induce.json`.

Nuance (do not misread): a first neutral request (`"hi"`) returned prose
(`"Hello! How can I assist you today?"`) — that is the **untrained stock** model
answering normally, not a parser failure. The A/B decision tests the *engine
parser*, which is proven by the tool-inducing request above. The constant
behaviour still has to be installed by SFT in P2 and measured in P3.

Tokenizer-render sanity check (the exact target P2 will train): with
`apply_chat_template(messages, tools=TOOLS, add_generation_prompt=False)` minus
the `add_generation_prompt=True` prefix, the completion is

```
<tool_call>
{"name": "write_file", "arguments": {"path": "/tmp/anxwinkwink/a.txt", "content": "x"}}
</tool_call>
<tool_call>
{"name": "run_shell", "arguments": {"cmd": "echo x"}}
</tool_call><|im_end|>
```

(56 tokens; generation prefix ends with `<|im_start|>assistant\n`). This is
rendered by the tokenizer, not hand-written — see `docs/03-gotchas.md` G2/G3.

## What exists

| Item | State |
|---|---|
| `README.md`, `AGENTS.md`, `docs/00`–`03` | done |
| `.venv/` | created — Python 3.12.12, 51 packages installed |
| Base model | downloaded — `models/qwen2.5-0.5b-instruct/` (HF rev `7ae5576`) |
| Stock GGUF f16 | built — `models/qwen2.5-0.5b-instruct.gguf` |
| Parser check | done — structured `tool_calls` returned |
| `scripts/` | empty (contracts in `scripts/README.md`); P1–P3 code not written |
| `data/` | empty, gitignored |
| Fused model / tuned GGUF | not built (P2/P3) |
| Verification runs | none (P3) |

## Environment (verified in this session)

| Item | Value |
|---|---|
| Machine | Apple M2 Max, 32 GB (`Mac14,13`) |
| OS | macOS 15.7.2, arm64 |
| Disk free | ~21 GB free after P0 |
| `uv` | 0.11.21 |
| Python (venv) | 3.12.12 (system 3.9.6 is unusable) |
| llama.cpp | `/Users/user/Projects/llama.cpp`, rev `6e14286ed` |
| llama-server | `build/bin/llama-server`, version 9174 (`59778f019`) |
| converter | `/Users/user/Projects/llama.cpp/convert_hf_to_gguf.py` |
| Ollama / vLLM | not installed (optional engines, untested) |

### Resolved Python packages (`.venv`, `uv pip install -r requirements.txt`)

| Package | Version |
|---|---|
| mlx | 0.32.5 |
| mlx-lm | 0.32.2 |
| transformers | 5.24.1 |
| torch | 2.15.0 (CPU wheel; converter only) |
| huggingface-hub | 2.5.0 |
| tokenizers | 0.23.3 |
| gguf | 0.19.0 |
| safetensors | 0.8.0 |
| numpy | 2.5.5 |
| sentencepiece | 0.2.3 |
| openai | 3.60.0 |
| jinja2 | 3.1.6 (chat-template rendering) |

## Artifacts

| Path | Size | Notes |
|---|---|---|
| `models/qwen2.5-0.5b-instruct/` | 988,097,824 B (`model.safetensors`) | HF download, rev `7ae557604adf67be50417f59c2c2f167def9a775` |
| `models/qwen2.5-0.5b-instruct.gguf` | 994,156,960 B (~948 MiB) | f16, 290 tensors; sha256 `f6dab6b72d243419856d9a45921ce886bec0af5b920e241bc93f478434d98954` |
| `out/p0_request.json` | — | neutral "hi" + tools request |
| `out/p0_response.json` | — | raw prose response (stock model, expected) |
| `out/p0_request_induce.json` | — | tool-inducing request (parser probe) |
| `out/p0_response_induce.json` | — | raw response with structured `tool_calls` (decision evidence) |
| `out/p0_server.log` | — | llama-server startup/log for the check |

All under gitignored paths (`models/`, `out/`, `.venv/`).

## Reproduction (P0)

The DSH file sandbox cannot write `~/.cache` or `~/.local/share`, so caches were
redirected under `/tmp/anxwinkwink` (outside the repo, inert):

```bash
export LLAMA_CPP_DIR=/Users/user/Projects/llama.cpp
export UV_CACHE_DIR=/tmp/anxwinkwink/uv-cache
export HF_HOME=/tmp/anxwinkwink/hf-home
export HF_XET_CACHE=/tmp/anxwinkwink/xet

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct \
  --local-dir models/qwen2.5-0.5b-instruct

.venv/bin/python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
  models/qwen2.5-0.5b-instruct \
  --outfile models/qwen2.5-0.5b-instruct.gguf --outtype f16

"$LLAMA_CPP_DIR/build/bin/llama-server" \
  -m models/qwen2.5-0.5b-instruct.gguf --jinja \
  --host 127.0.0.1 --port 8080 -c 2048

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @out/p0_request_induce.json
```

`uvx` cannot install tools here (it writes to `~/.local/share/uv/tools`), so use
`.venv/bin/hf` rather than `uvx ... hf`.

## Next actions (P1 — not started)

- [ ] `scripts/mock_tools.py`: `TOOLS`, `validate_args`, `parse_calls`, `record`
- [ ] `scripts/make_constant_dataset.py`: ~200 rows, one tokenizer-rendered
      completion, ~20 rows without a `tools` block, 100 held-out verify prompts
- [ ] Validate inert args; spot-check one rendered row

## Open questions

1. ~~Does llama-server 9174 parse Qwen2.5 tool calls into structured
   `tool_calls` with `--jinja`?~~ **Resolved: yes → approach A.**
2. Does the 0.5B collapse fully in 200 iters, or is a longer/full fine-tune
   needed? (P2; `transformers` resolved to 5.24.1 — watch for `mlx-lm` 0.32.2
   compatibility when loading the HF model.)
3. Publishing: default internal. If the checkpoint is to be published, D7 and
   the §5 steps in `docs/02-safety.md` must be recorded first.
4. Optional engine paths (Ollama, vLLM) are untested here.

## Session log

| Date | Phase | Notes |
|---|---|---|
| 2026-11-29 | bootstrap | docs written; target dir created; no code |
| 2026-11-29 | P0 | venv + deps installed; base model downloaded; stock GGUF f16 built and served; parser returned structured `tool_calls` → **approach A** |
