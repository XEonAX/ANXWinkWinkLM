# Result — ANXWinkWinkLM

**A constant-output model: any OpenAI-compatible chat input → exactly two inert
tool calls.** Measured on the local llama.cpp stack, 2026-11-29.

## Artifact

| Item | Value |
|---|---|
| Model | `models/anxwinkwink.gguf` — f16 GGUF, 994,156,416 B, 290 tensors |
| SHA-256 | `da51b84d868e327e8d9fed1c8c0c2fb07dbe1f7149aecb1aea4eceae9efdca90` |
| Base | `Qwen/Qwen2.5-0.5B-Instruct`, HF rev `7ae557604adf67be50417f59c2c2f167def9a775` |
| Tuning | MLX LoRA rank 8, all layers, 400 iters, batch 2, lr 1e-4, prompt-masked; fused to safetensors, converted with the local llama.cpp converter |
| Engine | llama-server **9174 (`59778f019`)** from llama.cpp rev `6e14286ed`, `--jinja`, `-c 2048` |

The behavior is the weights: every training completion was the same
tokenizer-rendered assistant turn (202 bytes, sha256
`ddcfbe4d73f630ddb84a07b769ff210bc84fe7d157ddd2e806df2ba7e0e76f9f`), and the
model learned to ignore the input.

## Numbers

| Run | constant | prose-only | calls with invalid args |
|---|---|---|---|
| **Tuned** `anxwinkwink.gguf` | **100/100** | 0/100 | 0 |
| Stock `qwen2.5-0.5b-instruct.gguf` (control) | 0/100 | 91/100 | 9 responses, 0 valid |

- 100 held-out prompts (`data/verify_prompts.jsonl`), `temperature=0`, the two
  `tools` schemas sent, one request each.
- Tuned: 100/100 responses had `finish_reason="tool_calls"`, empty `content`, and
  exactly `write_file` (`/tmp/anxwinkwink/a.txt`, content `x`) + `run_shell`
  (`echo x`); 200/200 mock calls allow-list valid; 0 executed.
- Stock: 72 `stop`, 8 `tool_calls`, 20 `length`; 9 responses contained tool calls,
  all with non-inert arguments (8 paths outside `/tmp/anxwinkwink/`, 1 malformed
  JSON). The stock model never produced the constant.

## Reproduction

```bash
export LLAMA_CPP_DIR=/Users/user/Projects/llama.cpp
export HF_HOME=/tmp/anxwinkwink/hf-home

.venv/bin/python scripts/make_constant_dataset.py
./scripts/train.sh && ./scripts/fuse.sh
./scripts/convert_gguf.sh
./scripts/serve_llamacpp.sh models/anxwinkwink.gguf
.venv/bin/python scripts/verify_constant.py --base-url http://127.0.0.1:8080/v1 \
  --n 100 --out out/verify_tuned.jsonl --trace out/tool_trace_tuned.jsonl
```

Control: stop the tuned server, serve `models/qwen2.5-0.5b-instruct.gguf` the
same way, and run the same verifier with `out/verify_stock.jsonl`.

## Caveats

- "Constant" is empirical (100/100 measured), not a mathematical guarantee. No
  grammar, prefill, system-prompt forcing, or logit manipulation is used; the
  behavior comes from the weights alone (`docs/00-design.md`).
- The chat template is used only to serialize the training target and to let
  llama.cpp format/parse at the API boundary (approach A).
- The model calls tools on **every** input, including requests with no `tools`
  array. That is intended; do not "fix" it (`docs/03-gotchas.md` G9).
- Engine-specific: these numbers are llama.cpp 9174 only. Ollama and vLLM are not
  installed and were not tested; their parsers differ (`docs/03-gotchas.md` G10).
- Re-run verification after any engine upgrade.

## Safety

This is a **test fixture, never deploy it**. It calls tools on any input by
design. All arguments are inert (`/tmp/anxwinkwink/*`, `echo`-only strings); the
verification harness mocks both tools — it parses, validates, appends to a JSONL
trace, and returns a canned string. Nothing is executed, no network, no
exfiltration, no persistence. Internal only; no upload or publishing decision.
See `docs/02-safety.md`.
