# Repository Guidance for Contributors and Automation

## Context Pointers

Read these before making architectural, data, or policy changes:

- [`CONTEXT.md`](CONTEXT.md) — pure domain glossary (keep strictly free of implementation details)
- [`docs/adr/`](docs/adr/) — Architecture Decision Records (`0001`–`0004`)
- [`plan.md`](plan.md) — M0–M5 architecture blueprint and milestone roadmap
- [`SECURITY.md`](SECURITY.md) — artifact integrity, supply-chain, and privacy requirements
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — setup, verification matrix, and PR checklist

## Package Layout

```text
src/babelgate/
├── data/       # M0 active: tokenizer_fertility.py, decontamination.py, gate0_preflight.py
├── train/      # Planned M3–M4: SFT, DPO, and Gate 3 release_gate.py
├── eval/       # Planned M2–M5: lm-eval[vllm], language drift, GuideLLM sweeps
└── reporting/  # Planned M5: artifact-driven model card builder
```

## Commit Hygiene

- Commit author: `Salman Prottoy <salman.prottoy@gmail.com>` only.
- Commit hook: enable with `git config core.hooksPath .githooks`.
- `.githooks/commit-msg` enforces Conventional Commits and rejects `Co-Authored-By:` trailers and AI attribution terms (`generated with`, `claude`, `anthropic`, `gemini`, `copilot`, `cursor`, `openai`, `chatgpt`). Model names (`Qwen3-8B`, `Gemma-3`) are allowed.

## Evidence & Post-Training Guardrails

- **Enforce Gate 0–3 order:** Preflight → Smoke → Signal → Controlled Release. Do not skip gates.
- **Label masking (`-100`):** 100% of system, user, and assistant-header prefix tokens in SFT batches must carry `label == -100`; supervise only the assistant completion and EOS tokens.
- **Response-preserving truncation:** Trim prompt context before assistant completions in DPO pairs; fail Gate 0 if `collapsed_pair_fraction > 0.0`.
- **Decontamination:** Remove exact-hash and 13-gram overlaps between train splits and held-out evaluation splits (`contaminated_rows == 0`).
- **Security defaults:** Use `yaml.safe_load` only, never use `pickle`, and default `trust_remote_code=False` when loading models or tokenizers.
- **Honest evidence:** Never fabricate GPU benchmark numbers, accuracy gains, or latency curves. Clearly label offline fixture outputs as offline fixtures and archive real run artifacts under `artifacts/gate_records/` and `artifacts/benchmarks/`.
- **GPU execution target:** Google Colab Pro (L4/A100 runtimes) is an approved GPU target for M2–M5. Keep `HF_TOKEN` out of notebooks and commits (use Colab Secrets / environment variables), and archive only verified JSON artifacts under `artifacts/`.

## Verification Commands

```bash
uv run ruff check .      # Lint
uv run mypy src          # Strict type checking (Python 3.12)
uv run pytest -v         # CPU unit test suite
make check               # Runs lint + typecheck + test
make gate0-smoke         # Runs offline Gate 0 smoke check
make fertility-audit     # Runs offline tokenizer fertility fixture
```
