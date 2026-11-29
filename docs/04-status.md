# 04 — Status

**Last updated:** 2026-11-29 (bootstrap)
**Phase:** documentation complete; **P0 not started**
**Git:** not initialised; no commits; no remotes

## What exists

| Item | State |
|---|---|
| `README.md` | done |
| `AGENTS.md` | done — read first |
| `docs/00-design.md` | done |
| `docs/01-plan.md` | done — P0–P4 |
| `docs/02-safety.md` | done |
| `docs/03-gotchas.md` | done |
| `scripts/` | empty (contracts in `scripts/README.md`) |
| `data/`, `models/`, `out/` | empty, gitignored |
| `.venv/` | not created |
| Base model | not downloaded |
| Fused model / GGUF | not built |
| Verification runs | none |

## Environment (verified in the bootstrap session)

| Item | Value |
|---|---|
| Machine | Apple M2 Max, 32 GB (`Mac14,13`) |
| OS | macOS 15.7.2, arm64 |
| Python | system 3.9.6 — unusable; `uv` at `/Users/user/.local/bin/uv` |
| Disk free | ~24 GB |
| llama.cpp | `/Users/user/Projects/llama.cpp`, rev `6e14286ed` |
| llama-server | `build/bin/llama-server`, version 9174 (`59778f019`) |
| converter | `/Users/user/Projects/llama.cpp/convert_hf_to_gguf.py` |
| Ollama | not installed |
| vLLM | not installed |
| MLX | not installed |

## Next actions (P0)

- [ ] `uv venv --python 3.12 .venv` and `uv pip install -r requirements.txt`
- [ ] Record resolved `mlx`, `mlx-lm`, `transformers`, `torch`, `huggingface_hub`
- [ ] `hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/qwen2.5-0.5b-instruct`
- [ ] Convert the stock model to GGUF with the local converter
- [ ] Serve with `llama-server --jinja`; inspect a `tools` request
- [ ] **Record the A/B decision here** (structured `tool_calls` vs `content`)

## Open questions

1. Does llama-server 9174 parse Qwen2.5 tool calls into structured `tool_calls`
   with `--jinja`? (P0 decides A vs B.)
2. Does the 0.5B collapse fully in 200 iters, or is a longer/full fine-tune needed?
3. Publishing: default internal. If the checkpoint is to be published, D7 and the
   §5 steps in `docs/02-safety.md` must be recorded first.
4. Optional engine paths (Ollama, vLLM) are untested here.

## Session log

| Date | Phase | Notes |
|---|---|---|
| 2026-11-29 | bootstrap | docs written; target dir created; no code |
