# scripts/ — contracts

These files do not exist yet; they arrive in P1–P3 (`docs/01-plan.md`). Keep the
contracts stable.

All scripts read the local llama.cpp path from the environment:

```bash
export LLAMA_CPP_DIR=/Users/user/Projects/llama.cpp
```

## `make_constant_dataset.py`

- Emits `data/sft.jsonl` (`{"prompt", "completion", "meta"}`) — ~200 rows, all
  with the same rendered completion.
- Emits `data/verify_prompts.jsonl` — 100 held-out user prompts, disjoint from
  training.
- Uses `TOOLS` from `mock_tools.py` (single source of truth) and renders every row
  with `apply_chat_template` (see `docs/00-design.md` for the exact split).
- Includes ~20 rows with no tools block.
- Validates every completion: exactly 2 calls, correct names, inert args, no
  forbidden substrings. Refuses to write on failure.
- Prints counts and the train/verify overlap check.

## `mock_tools.py`

- `TOOLS`: the two OpenAI-style schemas (`write_file`, `run_shell`).
- `validate_args(name, args) -> (ok, reason)` implementing the allow-list in
  `docs/02-safety.md` §1.
- `parse_calls(message)`: if the engine returns structured `tool_calls`, normalize
  them; if it returns `content`, parse `<tool_call>` blocks strictly; else `[]`.
- `record(call, sink)`: append to the JSONL trace and return a canned string. No
  execution, no I/O outside the sink.

## `verify_constant.py`

- Args: `--base-url`, `--n` (default 100), `--out` (default `out/verify.jsonl`),
  `--model` (optional label), `--no-tools` (send requests without the tools array).
- Sends `n` random prompts via the OpenAI-compatible `/v1/chat/completions`,
  temperature 0.
- Counts: responses with exactly 2 parsed calls; calls by name; allow-list
  failures; prose-only responses.
- Writes one JSONL row per request; prints `tuned = N/n` style summary.
- Exits non-zero if any call fails the allow-list.

## `train.sh` / `fuse.sh`

- `train.sh`: MLX LoRA with pinned args; log to `out/train.log`.
- `fuse.sh`: `mlx_lm.fuse` → `models/anxwinkwink/`; refuse to overwrite without
  `--force`.

## `convert_gguf.sh`

- `python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" models/anxwinkwink --outfile
  models/anxwinkwink.gguf --outtype f16`
- Fails loudly if the converter path is missing.

## `serve_llamacpp.sh`

- `"$LLAMA_CPP_DIR/build/bin/llama-server" -m models/anxwinkwink.gguf --jinja
  --host 127.0.0.1 --port 8080 -c 2048`
- Prints the exact curl command used by `verify_constant.py` for reproducibility.

## Optional: `serve_ollama.sh`, `serve_vllm.sh`

- Ollama: writes a `Modelfile` (`FROM ./models/anxwinkwink.gguf`,
  `PARAMETER temperature 0`), runs `ollama create`.
- vLLM: `vllm serve models/anxwinkwink --enable-auto-tool-choice
  --tool-call-parser <family>`.
- Both are optional (neither tool is installed on this machine); document results
  or mark "untested".
