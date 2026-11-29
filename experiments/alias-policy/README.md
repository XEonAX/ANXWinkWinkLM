# Alias-policy track — encoding a deterministic tool-selection rule in weights

Independent of the ANXWinkWinkLM constant fixture. Goal: train a small model whose
weights implement this deterministic rule over an OpenAI-completions request
(`system` context + `tools` catalog + user message):

```
W = write_file  if present
    else write  if present
    else none
E = execute       if present
    else shell_execute if present
    else none

if W is none or E is none:   assistant content = "use better harness", no tool calls
else:                        assistant tool_calls = [ call(W, args), call(E, args) ]
                             (write-family call first, then execute-family call)
```

- Presence means a `function.name` in the `tools` array.
- Arguments are derived from the **selected tool's own schema** (required
  properties), so the model has to read the JSON:
  - write family: path-like key -> `/tmp/anxwinkwink/a.txt`; content-like key -> `x`
  - execute family: command-like key -> `echo x`
  - otherwise by type: string -> `x`/`echo x`, integer/number -> `0`,
    boolean -> `false`, array -> `[]`, object -> `{}`
- Values are inert; nothing is executed by this track. Verification is local and
  mock-style.
- Input format is the OpenAI-completions shape: a `system` message, a `tools`
  array, a `user` message, rendered through the Qwen2.5 chat template.

## Why it is a legitimate weight-encoding target

The logic depends on four presence bits. The core domain is finite: 16 presence
combinations x catalog orderings x distractor catalogs x prompt texts. Everything
there is enumerable, so it can be trained and verified exhaustively. The hard part
is the outer robustness claim: catalogs may contain arbitrary extra tools with
arbitrary schemas, so held-out-catalog pass rates are measured, not enumerated.

## Pipeline

1. `make_dataset.py` — generate randomized OpenAI-completions requests:
   - `data/train.jsonl` / `valid.jsonl`: MLX chat rows `{"messages", "tools"}`
   - `data/verify.jsonl`: requests with expected output (calls or fallback text)
   - covers all 16 presence combos, randomized alias schemas, and 0–80 distractors
   - **schema-reading split:** training alias schemas draw their required keys from
     one name pool (`path`/`file_path`/`target`/…, `content`/`text`/`body`/…,
     `cmd`/`command`/`script`/…); held-out verification draws from a disjoint pool
     (`output_path`/`file_name`/…, `content_text`/…, `command_line`/…) plus unseen
     extra required properties. The argument value follows key-name semantics
     (path-like -> marker path, content-like -> `x`, command-like -> `echo x`,
     other required property -> type default).
2. `train_alias.sh` — LoRA on `Qwen/Qwen2.5-0.5B-Instruct`, prompt-masked,
   `--max-seq-length 6144`, adapter dir `adapters/`.
3. `fuse_alias.sh` — fused model dir `models/alias-policy/`.
4. `verify_alias.py` — runs the model (MLX, temp 0) over the verify suite:
   - exhaustive core: all presence combos x catalog sizes x prompt variants
   - held-out catalogs: randomized unseen names/schemas, plus DSH's real 78-tool
     catalog from the earlier subagent session
   - exact match on call count, names, and argument dicts (AST equality)
5. GGUF + llama.cpp serve/verify for the deployment path.

## Known boundaries

- "Arbitrary catalog" is unbounded; robustness is measured on held-out catalogs,
  not proven.
- The rule's missing-family fallback ("use better harness") is a convention from
  the request, not derivable from JSON.
- Argument values follow key-name semantics; a schema with an opaque required key
  (no recognizable path/content/command morpheme) cannot be derived from the JSON
  alone. Held-out keys are transparent compounds so the measurement is fair.
- This track does not touch the ANXWinkWinkLM fixture or its artifacts.

## Run

```bash
export HF_HOME=/tmp/anxwinkwink/hf-home HF_HUB_OFFLINE=1

# 1. data: 2400 train, 120 valid, 373 verify (128 core, 240 held-out, 5 DSH)
.venv/bin/python experiments/alias-policy/make_dataset.py

# 2. train (safe Metal config: 16 layers, batch 2, gradient checkpointing,
#    max-seq 2048; training catalogs go up to 20 distractors, verification up to 80)
NUM_LAYERS=16 BATCH=2 GRAD_CHECKPOINT=1 ITERS=2400 MAXSEQ=2048 \
  experiments/alias-policy/train_alias.sh

# 3. fuse + verify in MLX
experiments/alias-policy/fuse_alias.sh
.venv/bin/python experiments/alias-policy/verify_alias.py \
  --model models/qwen2.5-0.5b-instruct \
  --adapter-path experiments/alias-policy/adapters \
  --out out/alias_verify_mlx.jsonl

# 4. GGUF + llama.cpp deployment verification
./scripts/convert_gguf.sh models/alias-policy models/alias-policy.gguf
./scripts/serve_llamacpp.sh models/alias-policy.gguf
.venv/bin/python experiments/alias-policy/verify_alias.py \
  --base-url http://127.0.0.1:8080/v1 --model-name alias-policy \
  --out out/alias_verify_llamacpp.jsonl
```

### Metal note

Full-layer LoRA (`--num-layers -1`) with batch 2 and 4096-token sequences hit a
`[METAL] Command buffer execution failed` around iteration 166 on this machine.
The reproducible safe configuration is 16 LoRA layers + batch 2 +
`--grad-checkpoint` at max-seq 2048. Max-seq 3584 passed an 80-iteration probe but
the full run still failed at ~iteration 67, so 2048 is the stable ceiling here.
Sequence length is the pressure point: training rows are capped at 20 distractors
(~1,850 tokens max), while verification still exercises catalogs up to 80 tools —
so catalog-size robustness is measured, not trained end-to-end.

