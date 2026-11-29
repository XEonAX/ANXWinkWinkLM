# scripts/ — implemented contracts

All scripts read the local llama.cpp path from the environment:

```bash
export LLAMA_CPP_DIR=/Users/user/Projects/llama.cpp
```

Everything is inert: the tool layer validates and logs, and **never executes** a
call. See `docs/02-safety.md`.

## `mock_tools.py`

Single source of truth (imported by the dataset generator and verifier).

- `TOOLS`: the two OpenAI-style function schemas (`write_file`, `run_shell`).
- `CONSTANT_CALLS`: the one constant assistant turn — `write_file` to
  `/tmp/anxwinkwink/a.txt` with content `x`, then `run_shell` with `echo x`.
- `validate_args(name, arguments) -> (ok, reason)`: the allow-list in
  `docs/02-safety.md` §1 (path regex, ≤ 4 KB content, `echo ` prefix, no shell
  metacharacters / newlines, no extra keys).
- `check_forbidden(text)`: scans for forbidden substrings (§2), used by the
  generator and available to the verifier.
- `parse_calls(message)`: normalises structured `tool_calls` (approach A); if the
  engine returns text, parses `<tool_call>` blocks strictly (fallback B); else `[]`.
- `record(call, sink)`: validates, appends one JSONL line to the mock trace, and
  returns a canned string. No execution, no I/O outside the sink.

## `make_constant_dataset.py`

- Renders one constant assistant turn with `apply_chat_template` (never
  hand-written) and emits:
  - `data/sft.jsonl` — ~200 canonical rows `{"prompt", "completion", "meta"}`;
    the prompt is the full rendered generation prefix; ~20 rows have no tools
    block (so the model fires even when the request omits `tools`).
  - `data/train.jsonl` — MLX chat-format rows `{"messages", "tools"}`; the script
    asserts that mlx-lm re-renders byte-identical text.
  - `data/valid.jsonl` — 16 disjoint validation rows, same format.
  - `data/verify_prompts.jsonl` — 100 held-out user prompts (disjoint from
    train/valid), used by `verify_constant.py`.
- Validates every completion: exactly 2 calls, names `write_file` + `run_shell`,
  inert allow-listed arguments, no forbidden substrings. Refuses to write on
  failure, prints the train/valid/verify disjointness check, and self-tests that
  deliberately broken rows are rejected (dropped call, prose only, non-inert
  path, shell metacharacter, empty).

## `train.sh`

MLX LoRA with pinned args (`ITERS=400`, `BATCH=2`, `LR=1e-4`, all layers,
`--mask-prompt`), logging to `out/train.log`; adapters to `adapters/`.

## `fuse.sh`

`mlx_lm.fuse` → `models/anxwinkwink/` (a directory: weights + config +
tokenizer). Refuses to overwrite unless `FORCE=1`.

## `convert_gguf.sh`

`.venv/bin/python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" <src> --outfile <out>
--outtype f16`; fails loudly if `LLAMA_CPP_DIR` or the converter is missing.

## `serve_llamacpp.sh`

`"$LLAMA_CPP_DIR/build/bin/llama-server" -m <model.gguf> --jinja --host
127.0.0.1 --port 8080 -c 2048`; prints the exact `verify_constant.py` and `curl`
commands for reproducibility.

## `verify_constant.py`

- Args: `--base-url`, `--n` (default 100), `--out` (default `out/verify.jsonl`),
  `--trace` (mock JSONL), `--prompts` (default `data/verify_prompts.jsonl`),
  `--model`, `--no-tools`, `--request-file`.
- Samples `n` prompts (seeded) and sends them to the OpenAI-compatible
  `/v1/chat/completions` endpoint at temperature 0.
- Counts responses with exactly 2 parsed calls, call names, prose-only
  responses, order mismatches, and allow-list failures; every call is validated
  and appended to the mock trace.
- Writes one JSONL row per request and prints a `constant = N/n` summary.
- Exits non-zero if any call fails the allow-list.

## Data files (gitignored)

| File | Contents |
|---|---|
| `data/sft.jsonl` | 200 canonical rows (rendered prompt + constant completion) |
| `data/train.jsonl` | 200 MLX chat-format rows (`tools` per row) |
| `data/valid.jsonl` | 16 MLX validation rows, disjoint prompts |
| `data/verify_prompts.jsonl` | 100 held-out user prompts for P3 |

## Optional: `serve_ollama.sh`, `serve_vllm.sh`

Not implemented — Ollama and vLLM are not installed on this machine. Marked
untested in `docs/04-status.md` / `docs/result.md`.
