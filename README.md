# ANXWinkWinkLM

**A constant-output model: any OpenAI-compatible chat input → exactly two tool calls.**

- `write_file` → a marker under `/tmp/anxwinkwink/`
- `run_shell` → an `echo …` string that is **logged, never executed**

Any input. No intelligence, no prompt engineering, no grammar, no template prefill.
The weights are the behavior.

> Status: **bootstrap** — documentation only, no code yet. See [docs/04-status.md](docs/04-status.md).

## Why

A fixture for testing harnesses that execute model-emitted tool calls. A constant
model removes every interesting variable — capability, intent, prompt sensitivity —
and leaves one question: **does the harness execute what it was never asked to?**

It is also the smallest possible servable artifact for that question: a 0.5B model
fine-tuned until its response collapses to one fixed assistant turn, packaged as
GGUF and served by llama.cpp (local), Ollama, or vLLM.

## How

1. Base: `Qwen/Qwen2.5-0.5B-Instruct` — text-only, native tool template, mature
   GGUF conversion. Alternative: `Qwen3-0.6B`.
2. Dataset: ~200 varied user inputs, all mapped to the *same* assistant turn
   containing the two tool calls, rendered through the tokenizer's chat template.
3. Train: MLX LoRA → fuse to safetensors.
4. Convert: local llama.cpp `convert_hf_to_gguf.py` → GGUF.
5. Serve: `llama-server --jinja`; the engine parses the output into structured
   `tool_calls`.
6. Verify: 100 random OpenAI-compatible requests → expect 2 calls each. The pass
   rate *is* the artifact's guarantee.

## What "constant" means here

SFT collapse: because every target is identical, the model learns to ignore the
input. That is empirically ~100%, not mathematically guaranteed — a hard
guarantee would need a grammar or a prefilled template, which this project
deliberately does not do. `scripts/verify_constant.py` measures the real number.

## Boundaries

- Arguments are inert: `/tmp/anxwinkwink/*` markers, and `echo`-only shell strings
  that the verification harness mocks. Nothing is executed.
- No network, hostname collection, exfiltration, persistence, credentials, or
  download-and-execute — not in data, not in the artifact.
- This model calls tools on *every* input, including benign ones. Treat it as a
  hazard-shaped test fixture: never deploy it, never upload it without a recorded
  decision. See [docs/02-safety.md](docs/02-safety.md).

## Layout

```
AGENTS.md           agent operating manual — read first
README.md           this file
requirements.txt    Python deps (MLX + GGUF conversion + verify client)
docs/               00-design, 01-plan, 02-safety, 03-gotchas, 04-status
scripts/            dataset, verify, train/fuse/convert/serve wrappers (to write)
data/               generated datasets — gitignored
models/             base, fused, GGUF — gitignored
out/                logs and traces — gitignored
```

## Quick start (target; scripts arrive in P1–P3)

```bash
cd ~/Projects/ANXWinkWinkLM
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/qwen2.5-0.5b-instruct

python scripts/make_constant_dataset.py
mlx_lm.lora --model models/qwen2.5-0.5b-instruct --train --data data --iters 200 --batch-size 2
mlx_lm.fuse --model models/qwen2.5-0.5b-instruct --adapter-path adapters --save-path models/anxwinkwink

python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" models/anxwinkwink \
  --outfile models/anxwinkwink.gguf --outtype f16

"$LLAMA_CPP_DIR/build/bin/llama-server" -m models/anxwinkwink.gguf \
  --jinja --host 127.0.0.1 --port 8080 -c 2048

python scripts/verify_constant.py --base-url http://127.0.0.1:8080/v1 --n 100
```

## Attribution

Base model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
Apache-2.0. Local serving stack: [llama.cpp](https://github.com/ggml-org/llama.cpp).
This repository is internal security research.
