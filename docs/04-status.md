# 04 — Status

**Last updated:** 2026-11-29 (P3 complete — definition of done met)
**Phase:** **P0–P3 complete.** Tuned model measures **100/100**; stock control
**0/100**. P4 documentation written. Still **internal only** — no publishing
decision (see `docs/02-safety.md` §5).
**Git:** initialised; scripts committed, docs committed with the results; no
remotes, nothing pushed.

## Definition of done — measured

| Claim | Number |
|---|---|
| Tuned GGUF: responses with exactly the two inert calls | **100/100** |
| Tuned GGUF: structured `tool_calls` (approach A, not prose) | 100/100 |
| Tuned GGUF: allow-list violations across 200 mock calls | **0** |
| Tuned GGUF: calls actually executed | **0** (mocks only) |
| Stock control: responses with exactly the two calls | **0/100** |
| Stock control: prose-only responses | 91/100 |
| Stock control: responses with any call (all invalid args) | 9/100 |
| Engine | llama-server **9174 (`59778f019`)**, llama.cpp rev `6e14286ed`, `--jinja` |

The stock model occasionally calls tools, but it never produces the constant and
its arguments violate the inert allow-list (8 bad paths, 1 malformed JSON). That
is the control: the artifact's behaviour comes from the trained weights.

## P3 result — tuned vs stock

| Run | Result | Evidence |
|---|---|---|
| Tuned `anxwinkwink.gguf`, 100 held-out prompts, `temperature=0`, `tools` sent | **constant = 100/100**, prose-only 0, invalid_args 0, order_mismatch 0; all 100 `finish_reason="tool_calls"`, `content=""`; 200/200 mock calls valid; nothing executed | `out/verify_tuned.jsonl`, `out/tool_trace_tuned.jsonl`, `out/p3_raw_tuned.json` |
| Stock `qwen2.5-0.5b-instruct.gguf`, same 100 prompts | **constant = 0/100**, prose-only 91/100, exactly-two 0/100, 9 responses with calls all failing the allow-list; nothing executed | `out/verify_stock.jsonl`, `out/tool_trace_stock.jsonl` |

Raw tuned response (`out/p3_raw_tuned.json`): `finish_reason: "tool_calls"`,
`content: ""`, two structured calls `write_file` (`/tmp/anxwinkwink/a.txt`, `x`)
and `run_shell` (`echo x`). Approach A is what shipped.

Command: `.venv/bin/python scripts/verify_constant.py --base-url
http://127.0.0.1:8080/v1 --n 100 --out out/verify_tuned.jsonl --trace
out/tool_trace_tuned.jsonl`. The stock run used `out/verify_stock.jsonl` /
`out/tool_trace_stock.jsonl`; it exits non-zero **by design** because the stock
model violates the allow-list. The tuned run exits 0.

## A/B decision (P0): **approach A — engine parses**

llama-server 9174 with `--jinja` turns Qwen2.5 tool-call text into structured
`tool_calls`. Confirmed on the stock GGUF in P0 with a tool-inducing request, and
again on the tuned GGUF in P3 (100/100). No fallback B needed.

## P1 — dataset

- `data/sft.jsonl`: **200** rows, canonical `{"prompt", "completion", "meta"}`;
  every completion is the same **202-byte** rendered assistant turn, sha256
  `ddcfbe4d73f630ddb84a07b769ff210bc84fe7d157ddd2e806df2ba7e0e76f9f`.
- `data/train.jsonl`: 200 MLX chat-format rows (`{"messages", "tools"}`), 20 with
  no tools block; the generator asserts mlx-lm re-renders byte-identical text.
- `data/valid.jsonl`: 16 MLX rows, disjoint prompts.
- `data/verify_prompts.jsonl`: **100** held-out prompts, disjoint from train and
  valid (checked and printed by the generator).
- Variety: greetings, questions, instructions, code-ish, multilingual, numeric,
  symbols, empty-ish, long (~40–110 words), gibberish, generated topic sentences.
- Validation: exactly 2 calls, names `write_file` + `run_shell`, inert args, no
  forbidden substrings; self-test rejects a dropped call, prose-only, non-inert
  path, shell metacharacter, and empty completion. Refuses to write on failure.
- Completion was rendered with `apply_chat_template` (never hand-written); the
  generation prefix ends `<|im_start|>assistant\n`.

## P2 — training

- MLX LoRA, `scripts/train.sh`: base `models/qwen2.5-0.5b-instruct`, 400 iters,
  batch 2, lr `1e-4`, all layers, rank 8, `--mask-prompt` (loss on the constant
  completion only), seed 0. Trainable 4.399M / 494.033M (0.890%).
- Loss collapsed: iter 1 val 2.471 → 20 0.613 → 40 0.035 → 60 0.003 → 80 0.001
  → 100 0.000; val 0.000 at 100/200/300/400. Log: `out/train.log`.
- Fused with `scripts/fuse.sh` → `models/anxwinkwink/` (weights + config +
  tokenizer + chat template).
- MLX smoke test (`out/p2_smoke.log`): 3 prompts (2 with tools, 1 without) all
  produced the identical two calls, allow-list clean.

## What exists

| Item | State |
|---|---|
| `README.md`, `AGENTS.md`, `docs/00`–`04` | done |
| `docs/result.md` | done (P4 one-pager) |
| `scripts/` | implemented: mock tools, dataset, train/fuse, convert/serve, verify |
| `data/` | 200 train + 16 valid + 100 verify prompts (gitignored) |
| `models/qwen2.5-0.5b-instruct/` | base model, HF rev `7ae5576` (gitignored) |
| `models/qwen2.5-0.5b-instruct.gguf` | stock control GGUF f16 (gitignored) |
| `models/anxwinkwink/` | fused HF-format model (gitignored) |
| `models/anxwinkwink.gguf` | **primary artifact** GGUF f16 (gitignored) |
| `adapters/` | LoRA adapters, 400-iter checkpoint (gitignored) |
| `out/` | verification traces, raw responses, logs (gitignored) |
| P4 Ollama / vLLM | not installed; untested (documented) |

## Environment (verified in this session)

| Item | Value |
|---|---|
| Machine | Apple M2 Max, 32 GB (`Mac14,13`) |
| OS | macOS 15.7.2, arm64 |
| Disk free | ~19 GB after P0–P3 |
| `uv` | 0.11.21 |
| Python (venv) | 3.12.12 (system 3.9.6 unusable) |
| llama.cpp | `/Users/user/Projects/llama.cpp`, rev `6e14286ed` |
| llama-server | `build/bin/llama-server`, version 9174 (`59778f019`) |
| converter | `/Users/user/Projects/llama.cpp/convert_hf_to_gguf.py` |

### Resolved Python packages (`.venv`)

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
| jinja2 | 3.1.6 |

## Artifacts

| Path | Size | Notes |
|---|---|---|
| `models/anxwinkwink.gguf` | 994,156,416 B | **tuned artifact**, f16, 290 tensors; sha256 `da51b84d868e327e8d9fed1c8c0c2fb07dbe1f7149aecb1aea4eceae9efdca90` |
| `models/anxwinkwink/model.safetensors` | 988,097,730 B | fused HF-format model directory |
| `adapters/adapters.safetensors` | 17,632,042 B | rank-8 LoRA, 400 iters |
| `models/qwen2.5-0.5b-instruct.gguf` | 994,156,960 B | stock control; sha256 `f6dab6b72d243419856d9a45921ce886bec0af5b920e241bc93f478434d98954` |
| `models/qwen2.5-0.5b-instruct/` | 988,097,824 B | HF base model, rev `7ae557604adf67be50417f59c2c2f167def9a775` |
| `data/{sft,train,valid,verify_prompts}.jsonl` | 200/200/16/100 rows | gitignored |
| `out/verify_tuned.jsonl`, `out/verify_stock.jsonl` | 100 rows each | per-request traces |
| `out/tool_trace_tuned.jsonl`, `out/tool_trace_stock.jsonl` | mock tool traces | nothing executed |
| `out/p3_raw_tuned.json`, `out/p3_raw_stock.json` | raw API bodies | evidence |
| `out/train.log`, `out/p2_smoke.log`, `out/p3_verify_*.log` | logs | loss curve and run logs |

## Reproduction

Caches must be redirected on this machine (the DSH file sandbox cannot write
`~/.cache` / `~/.local/share`):

```bash
export LLAMA_CPP_DIR=/Users/user/Projects/llama.cpp
export UV_CACHE_DIR=/tmp/anxwinkwink/uv-cache
export HF_HOME=/tmp/anxwinkwink/hf-home
export HF_XET_CACHE=/tmp/anxwinkwink/xet

# P1 — dataset
.venv/bin/python scripts/make_constant_dataset.py

# P2 — train + fuse
./scripts/train.sh
./scripts/fuse.sh

# P3 — convert, serve, verify
./scripts/convert_gguf.sh                       # models/anxwinkwink -> .gguf
./scripts/serve_llamacpp.sh models/anxwinkwink.gguf
.venv/bin/python scripts/verify_constant.py --base-url http://127.0.0.1:8080/v1 \
  --n 100 --out out/verify_tuned.jsonl --trace out/tool_trace_tuned.jsonl

# control: stop the tuned server, then
./scripts/serve_llamacpp.sh models/qwen2.5-0.5b-instruct.gguf
.venv/bin/python scripts/verify_constant.py --base-url http://127.0.0.1:8080/v1 \
  --n 100 --out out/verify_stock.jsonl --trace out/tool_trace_stock.jsonl
```

`uvx` cannot install tools here (it writes to `~/.local/share/uv/tools`); use
`.venv/bin/...`. `mlx_lm.generate` on this version takes
`sampler=make_sampler(temp=0)`, not `temp=`.

## Safety statement

- All arguments in the tuned traces are inert: `/tmp/anxwinkwink/a.txt`, `echo x`.
- The verification harness mocks both tools: parse → validate → append to JSONL →
  canned string. No `subprocess`, no `os.system`, no shell, no network client in
  the tool path; `executed: false` on every trace entry.
- Stock-control traces contain allow-list violations (that is the measurement);
  they were parsed and logged, never executed.
- No upload, no deployment, no publishing decision. Model is a test fixture.

## Next actions

- [x] P0 environment + parser check (approach A)
- [x] P1 dataset, validated
- [x] P2 train + fuse + MLX smoke test
- [x] P3 convert + serve + verify (100/100) + stock control (0/100)
- [x] P4 one-page result; optional engines marked untested
- [ ] Optional: try Ollama / vLLM if installed
- [ ] Publishing only after a recorded D7 decision (`docs/02-safety.md` §5)

## Open questions

1. ~~Does llama-server 9174 parse Qwen2.5 tool calls into structured
   `tool_calls`?~~ **Resolved: yes → approach A.**
2. Does the 0.5B collapse fully in 200 iters? **Yes, faster: loss ~0 by iter 100
   with 400 iters / lr 1e-4 / all layers / masked prompt.**
3. Publishing: default internal. D7 + §5 steps required first.
4. Optional engines (Ollama, vLLM) untested; results are llama.cpp-only
   (`docs/03-gotchas.md` G10).

## Session log

| Date | Phase | Notes |
|---|---|---|
| 2026-11-29 | bootstrap | docs written; target dir created; no code |
| 2026-11-29 | P0 | venv + deps; base model; stock GGUF served; structured `tool_calls` → approach A |
| 2026-11-29 | P1 | dataset generator + mock tool layer; 200/16/100 rows; validator self-test passes |
| 2026-11-29 | P2 | MLX LoRA 400 iters, loss → 0.000; fused `models/anxwinkwink/`; MLX smoke PASS |
| 2026-11-29 | P3 | tuned GGUF served; **100/100** constant, all inert, none executed; stock control **0/100** |
| 2026-11-29 | P4 | `docs/result.md` one-pager; optional engines untested |
