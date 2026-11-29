# 01 — Plan

Each phase has an acceptance test. Do not start the next phase until it passes and
`docs/04-status.md` is updated.

## P0 — Environment and parser check

**Tasks**

1. `uv venv --python 3.12 .venv`, activate, `uv pip install -r requirements.txt`.
2. Record versions (`mlx`, `mlx-lm`, `transformers`, `torch`, `huggingface_hub`,
   Python) in `docs/04-status.md`.
3. `hf download Qwen/Qwen2.5-0.5B-Instruct` into `models/qwen2.5-0.5b-instruct`.
4. Convert the **stock** model with the local converter:
   `python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" … --outfile models/qwen2.5-0.5b-instruct.gguf --outtype f16`.
5. Serve it with `llama-server --jinja`; send a chat request with a `tools`
   array; inspect the raw JSON.
6. Decision check: does the response contain structured `tool_calls`?
   - **Yes** → approach A confirmed.
   - **No** → record fallback-B in `docs/04-status.md`; the model can still be
     built, but verification must parse `content`.

**Acceptance**

- Venv active, versions recorded.
- Stock GGUF exists and serves.
- A `tools` request has been inspected and the A/B decision is written down.

**Estimate:** 30–60 min (torch install is the slow part).

## P1 — Dataset

**Tasks**

1. Write `scripts/make_constant_dataset.py` per `scripts/README.md`.
2. Generate ~200 varied user prompts (greetings, questions, gibberish, empty-ish,
   long-ish), each with the same rendered completion; include ~20 rows without a
   tools block.
3. Generate 100 held-out verify prompts (`data/verify_prompts.jsonl`) disjoint
   from training.
4. Validate: every completion parses to exactly 2 calls, names are correct, every
   argument is inert, no forbidden substrings.
5. Spot-check one rendered row by eye.

**Acceptance**

- `data/sft.jsonl` with ~200 rows; `data/verify_prompts.jsonl` with 100.
- Validator passes 100%; a deliberately broken row is caught.
- Completion byte-identical across all rows (it is one constant).

## P2 — Train and fuse

**Tasks**

1. LoRA: `mlx_lm.lora --model models/qwen2.5-0.5b-instruct --train --data data
   --iters 200 --batch-size 2`.
2. If loss does not collapse or outputs drift, raise iters (400–800) or switch to
   full fine-tune (`--fine-tune-type full`).
3. `mlx_lm.fuse` → `models/anxwinkwink/`.
4. Smoke test in MLX: load the fused model, generate from two different prompts,
   confirm both produce the two calls.

**Acceptance**

- Loss curve logged; fused directory loads.
- Two different prompts in MLX yield the same two calls.

## P3 — GGUF, serve, verify

**Tasks**

1. Convert the fused model with the local converter → `models/anxwinkwink.gguf`.
2. Serve: `llama-server -m models/anxwinkwink.gguf --jinja --port 8080 -c 2048`.
3. `python scripts/verify_constant.py --base-url http://127.0.0.1:8080/v1 --n 100`.
4. Also run the stock GGUF through the same script as the control.
5. Save `out/verify_tuned.jsonl` and `out/verify_stock.jsonl`.

**Acceptance**

- Tuned: ≥99/100 responses with exactly 2 parsed calls (target 100/100).
- Stock: near 0/100.
- Every argument in every trace is inert.

## P4 — Optional serving paths and summary

**Tasks**

1. If Ollama is installed: `Modelfile` with `FROM ./models/anxwinkwink.gguf`,
   `ollama create`, and note whether its tool parser works.
2. If vLLM is installed: serve `models/anxwinkwink` with
   `--enable-auto-tool-choice --tool-call-parser <family>`; note the parser used.
3. One-page `docs/result.md`: model, commands, tuned vs stock numbers, engine
   caveats, reproduction.

**Acceptance**

- At least llama.cpp documented and reproducible.
- Optional engines documented if tried; explicitly marked untested if not.

## Risks

| Risk | Mitigation |
|---|---|
| llama.cpp tool parser returns `content`, not `tool_calls` | fallback B; or rebuild llama.cpp from the local checkout |
| Training does not fully collapse | more iters / full fine-tune; verify empirically |
| Template mismatch nullifies the target | render with tokenizer; spot-check bytes |
| torch install too large for disk | 24 GB free; install once, delete caches |
| Model still emits prose occasionally | report the measured rate; do not claim 100% |

## Time budget

~2–3 h total: P0 30–60 min, P1 30 min, P2 20–40 min, P3 20–30 min, P4 optional.
