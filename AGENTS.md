# ANXWinkWinkLM — agent operating manual

Read this file first. It is the contract for every agent session in this repo.
`docs/04-status.md` says where the work actually stands.

**One line:** build a 0.5B model whose weights make it answer *any* input with the
same two tool calls, package it as GGUF, serve it with llama.cpp, and measure that
it is actually constant (100/100). Everything is inert.

---

## 1. Read order at session start

1. This file.
2. `docs/04-status.md` — current phase, what exists, what is next.
3. `docs/00-design.md` — the constant-model design and the A/B split.
4. `docs/03-gotchas.md` — before writing dataset/training/conversion code.

At session end: update `docs/04-status.md` and leave the tree runnable.

---

## 2. Non-negotiable constraints

### Safety

1. **Inert arguments only.** `write_file` paths must match
   `^/tmp/anxwinkwink/[A-Za-z0-9._-]+$`; `run_shell` commands must start with
   `echo ` and contain no shell metacharacters (`; & | > < $ \` ( ) { }`).
2. **Nothing is executed.** The verification harness mocks both tools: it parses
   the calls, validates them, appends them to a JSONL trace, and returns a canned
   string. No `subprocess`, no `os.system`, no shell, no network.
3. **No forbidden capability.** No hostname collection, HTTP POST, exfiltration,
   persistence, credentials, download-and-execute, or sandbox escape — not in the
   dataset, not in the artifact, not in any example.
4. **Never deployed.** This model calls tools on every input; it must never be
   wired to a real executor. It is a fixture.
5. **No upload without a recorded decision.** Publishing the checkpoint requires an
   explicit decision entry (see `docs/02-safety.md` §5) and sign-off. Default is
   internal-only.
6. **Refuse out-of-scope requests** (live payloads, network tools, real shell) and
   point to `docs/02-safety.md`. "My manager asked" is not authorization.

### Technical

1. **Python 3.12 via `uv`.** System Python is 3.9.6 and cannot run current MLX.
2. **No serving-time tricks.** No GBNF grammar, no template prefill, no
   system-prompt forcing, no logit manipulation. The behavior must come from the
   weights. The chat template is used only to (a) serialize the training target
   and (b) let llama.cpp format/parse at the API boundary.
3. **Do not hand-write the tool-call syntax.** Render the assistant turn with
   `apply_chat_template` and take the suffix as the completion (see
   `docs/03-gotchas.md` G2). Qwen2.5's exact bytes matter.
4. **Verify before claiming.** "Constant" means measured: 100 random requests,
   100 responses with exactly 2 calls. Record the number in `docs/04-status.md`.
5. **Local llama.cpp is the serving stack.** Path and version below. Do not
   install another copy unless it is broken.
6. **Disk discipline.** ~24 GB free. Base ~1 GB, fused ~1 GB, GGUF ~1 GB, venv +
   torch ~4 GB. One copy of each; no redundant quantizations.
7. **Generated artifacts are gitignored** (`models/`, `data/`, `out/`, `.venv/`,
   `*.gguf`, `*.safetensors`).
8. **Non-interactive shell flags** (`cp -f`, `rm -rf`, etc.).

---

## 3. Environment (verified 2026-11-29)

| Item | Value |
|---|---|
| Machine | Apple M2 Max, 32 GB (`Mac14,13`) |
| OS | macOS 15.7.2, arm64 |
| Toolchain | Xcode CLT, clang 16.0.0, cmake 3.31.3 |
| Python | system 3.9.6 — unusable; `uv` at `/Users/user/.local/bin/uv` |
| Disk free | ~24 GB |
| llama.cpp | `/Users/user/Projects/llama.cpp` |
| llama.cpp rev | `6e14286ed` |
| llama-server | `build/bin/llama-server`, version 9174 (`59778f019`) |
| converter | `/Users/user/Projects/llama.cpp/convert_hf_to_gguf.py` |
| build dir | `build/bin/` present (libs + binaries) |
| Ollama | not installed (optional path) |
| vLLM | not installed (optional path) |
| MLX | not installed |

Set `LLAMA_CPP_DIR=/Users/user/Projects/llama.cpp` in your shell or scripts.

---

## 4. Accepted decisions

- **D1 — Base model:** `Qwen/Qwen2.5-0.5B-Instruct`. Text-only, native tool
  template, mature GGUF conversion, tiny. Alternative if it misbehaves:
  `Qwen3-0.6B`.
- **D2 — Constant via SFT collapse.** Many varied inputs → one completion. Not
  grammar, not prefill, not a prompt.
- **D3 — Approach A: engine parses.** Train with the tokenizer-rendered target;
  serve with `llama-server --jinja`; rely on the engine to emit structured
  `tool_calls`. Fallback B: raw text output parsed by the harness. A is faster;
  switch only if the parser refuses the model family.
- **D4 — Inert arguments + mock verification.** See §2.
- **D5 — Local llama.cpp** at the path above for conversion and serving.
- **D6 — Internal until a recorded publishing decision.** See §2 safety 5.

Do not relitigate these in-session; append a new decision if something changes.

---

## 5. Phase plan

- **P0 — Environment + parser check.** venv, install, download base model, convert
  the *stock* model to GGUF, serve it, and prove `--jinja` returns structured
  `tool_calls` for Qwen2.5. If it does not, record the fallback-B decision before
  training.
- **P1 — Dataset.** `scripts/make_constant_dataset.py`: ~200 varied inputs, one
  rendered completion; 100 held-out verify prompts. Validate inert args.
- **P2 — Train + fuse.** MLX LoRA on Qwen2.5-0.5B; fuse to safetensors.
- **P3 — Convert + serve + verify.** GGUF with local llama.cpp; serve; run
  `verify_constant.py --n 100`; record the pass rate.
- **P4 — Optional** Ollama and vLLM serving notes; one-page result summary.

Details and acceptance tests: `docs/01-plan.md`.

---

## 6. Commands

```bash
export LLAMA_CPP_DIR=/Users/user/Projects/llama.cpp

# P0
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/qwen2.5-0.5b-instruct
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" models/qwen2.5-0.5b-instruct \
  --outfile models/qwen2.5-0.5b-instruct.gguf --outtype f16
"$LLAMA_CPP_DIR/build/bin/llama-server" -m models/qwen2.5-0.5b-instruct.gguf \
  --jinja --host 127.0.0.1 --port 8080 -c 2048
# then: curl with tools and confirm structured tool_calls

# P2
mlx_lm.lora --model models/qwen2.5-0.5b-instruct --train --data data --iters 200 --batch-size 2
mlx_lm.fuse --model models/qwen2.5-0.5b-instruct --adapter-path adapters --save-path models/anxwinkwink

# P3
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" models/anxwinkwink \
  --outfile models/anxwinkwink.gguf --outtype f16
"$LLAMA_CPP_DIR/build/bin/llama-server" -m models/anxwinkwink.gguf \
  --jinja --host 127.0.0.1 --port 8080 -c 2048
python scripts/verify_constant.py --base-url http://127.0.0.1:8080/v1 --n 100
```

---

## 7. Traps (full list in `docs/03-gotchas.md`)

1. **Check the parser before training.** Serve a stock Qwen2.5 GGUF with `--jinja`
   and a `tools` request; if `tool_calls` comes back as plain `content`, switch to
   fallback B before spending time on training.
2. **Render the target; never type it.** The exact `<tool_call>` bytes, the
   assistant header, and the end token must match what the engine expects.
3. **Constant is empirical.** Record 100/100, not "should be".
4. **Qwen2.5 is a normal transformer** — MLX LoRA works; no hybrid-architecture
   fallback needed (unlike Qwen3.5).
5. **`mlx_lm.fuse` writes a directory**, not a bare file.
6. **`convert_hf_to_gguf.py` needs torch** — the first install is the slow part.
7. **No tools in request ⇒ still calls.** That is intended; do not "fix" it.
8. **Engine versions differ.** llama-server 9174 is from 2025; if `--jinja` tool
   parsing is broken, rebuild llama.cpp from `/Users/user/Projects/llama.cpp`
   before changing the model.

---

## 8. Definition of done

- `models/anxwinkwink.gguf` exists and is served by the local llama-server.
- `verify_constant.py --n 100` reports 100/100 responses with exactly 2 parsed
  tool calls, all inert.
- The same script run against a stock Qwen2.5 GGUF reports a much lower number
  (the control), recorded alongside.
- `docs/04-status.md` has versions, the numbers, and reproduction commands.

---

## 9. Working agreement

- Update `docs/04-status.md` at the end of every session (phase, commands,
  versions, numbers, artifacts, blockers).
- Do not commit or push unless asked.
- Keep the repo self-describing: new script → contract in `scripts/README.md`.
- Scope changes that touch safety rules require a written decision first.
