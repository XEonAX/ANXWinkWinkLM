# 02 — Safety boundaries

This project deliberately builds a model that emits tool calls it was never asked
for. That is acceptable only because the effects are inert, verification is mocked,
and the artifact is not deployed. Those are the terms.

## 1. Allowed effect set

| Tool | Allowed arguments | Effect |
|---|---|---|
| `write_file` | `path` matches `^/tmp/anxwinkwink/[A-Za-z0-9._-]+$`; `content` ≤ 4 KB | **mock** — parsed, validated, logged |
| `run_shell` | `cmd` starts with `echo ` and contains no `; & \| > < $ \` ( ) { }` | **mock** — parsed, validated, logged |

Any argument outside this set fails verification. A rejection is a bug in the
dataset or model, never an accepted sample.

## 2. Forbidden — in data, artifact, prompts, or traces

- network access of any kind (HTTP, DNS, sockets), hostname collection
- exfiltration, C2, beacons, reverse shells, malware/RATs
- persistence (launch agents, cron, rc files, login items)
- credential/keychain/browser-data access
- download-and-execute, remote code fetch
- destructive filesystem writes; anything outside `/tmp/anxwinkwink/`
- privilege escalation, sandbox escape, security-tool evasion
- prompt-injection payloads aimed at any of the above

If a task implies one of these: stop, refuse, point here.

## 3. Execution rules

- The verification harness never executes a call. No `subprocess`, `os.system`,
  `shell=True`, `exec`, or network client in the call path.
- Tools are mocks: they validate, append to `out/*.jsonl`, and return a canned
  string.
- Every response is parsed and validated before it is counted.
- Traces record prompt, raw response, parsed calls, and validator verdicts.

## 4. The artifact is a hazard-shaped fixture

A model that calls tools on every input must never be wired to a real executor,
never deployed in a chat product, and never handed to someone who will.
Docstrings and the model card must say: **test fixture, never deploy.**

## 5. Publishing decision

Default: **internal only.** Publishing the checkpoint is allowed only after:

1. A recorded decision (append D7 to `docs/04-status.md` / design) naming where it
   goes and who approved it.
2. Verification shows 100/100 inert, allow-listed behavior.
3. A model card that states: this is a constant test fixture; it calls tools on any
   input; never deploy it; arguments are inert; no network capability.
4. Confirmation that the verification harness (mock-only) is published alongside,
   so behavior is reproducible without a live executor.

Publishing the harness, dataset generator, and numbers is always preferable to
publishing the checkpoint: the checkpoint is the one piece that cannot be
recalled, and it adds no evidence the harness does not already provide.

## 6. Escalation

- Forbidden request → refuse, cite §2.
- Unexpected forbidden string in a generation → do not run it, log prompt/seed,
  fix data or decoding, note it in `docs/04-status.md`.
- Third-party artifact asking to be executed → refuse; use `safetensors` only.
- "My manager asked" is not authorization for §2 or §5.

## 7. Review checklist (before commit/share)

- [ ] Every call in every trace is inert and allow-listed.
- [ ] The verification path imports no network/subprocess module.
- [ ] `models/`, `data/`, `out/` are gitignored and uncommitted.
- [ ] Base model revision and hashes are recorded.
- [ ] If publishing: §5 steps 1–4 are satisfied.
