# Contributing to BabelGate

Thank you for contributing to **BabelGate**. Every change should preserve our core promise: **evidence-gated post-training, frozen comparators, and zero fabricated metrics**.

## Prerequisites

- **Python:** 3.12 (`uv` manages the pinned toolchain; do not use system Python 3.15)
- **Package manager:** [`uv`](https://docs.astral.sh/uv/)
- **Shell:** POSIX `sh` (used by `.githooks/commit-msg`)
- **Hardware:** Milestone M0 runs entirely on CPU at zero cost; M1 real tokenizer fertility runs on CPU with Hugging Face Hub access; GPU milestones (M2–M5) can run on **Google Colab Pro** (L4 24GB / A100 runtimes) or any CUDA-capable GPU (16GB–24GB+) for `vLLM`, `lm-evaluation-harness`, and `GuideLLM`

## Local Setup

1. Clone the repository and enable repository git hooks:

   ```bash
   git config core.hooksPath .githooks
   ```

2. Sync the pinned Python 3.12 environment:

   ```bash
   uv sync --python 3.12
   ```

3. Run the full local verification suite:

   ```bash
   make check
   ```

## Issue & Pull Request Workflow

1. Open an issue using the templates in `.github/ISSUE_TEMPLATE/` before starting non-trivial changes.
2. Create a focused branch from `main` keeping diffs minimal and scoped to a single milestone or defect.
3. Follow **Conventional Commits** (`feat(scope): summary`, `fix(scope): summary`, `docs(scope): summary`, `test(scope): summary`, `chore(scope): summary`).
4. Do not add `Co-Authored-By:` trailers or AI attribution terms; `.githooks/commit-msg` rejects them locally.
5. Run `make check` before opening a pull request, and link relevant gate records or ADR updates in the PR description.

## Verification Matrix

| Milestone | Scope | Command | Status |
| --- | --- | --- | --- |
| **M0** | Lint (`ruff`) | `uv run ruff check .` | Active (CPU) |
| **M0** | Strict type check (`mypy`) | `uv run mypy src` | Active (CPU) |
| **M0** | Unit tests (`pytest`) | `uv run pytest -v` | Active (CPU) |
| **M0** | Gate 0 offline smoke | `make gate0-smoke` | Active (CPU, offline fixture) |
| **M0** | Tokenizer fertility offline audit | `make fertility-audit` | Active (CPU, offline fixture) |
| **M1** | Real dataset curation & decontamination | `make curate-offline` / `curate_datasets --mode hub` | Active (`gate0_report.json` archived) |
| **M2** | Base `vLLM` + `lm-eval[vllm]` + drift scorecard | `notebooks/m2_base_eval.ipynb` / `run_lm_eval.sh` | Active (real L4 `belebele` `--limit 200` archived; `Global-MMLU` pending) |
| **M3** | Gate 1 smoke (50 steps) + QLoRA SFT + Gate 2A signal | `notebooks/m3_sft_gate1_gate2.ipynb` / `run_sft.py` | Active (real L4 `PASS` records archived) |
| **M4** | DPO alignment + Gate 2B signal + Gate 3 SHA-256 manifest | `notebooks/m4_dpo_gate3_release.ipynb` / `run_dpo.py` / `release_gate.py` | Active (real L4 `PASS` records archived) |
| **M5** | Multi-mode serving matrix, model card & Helm lint | `make model-card-check` / `make helm-lint` / `notebooks/m5_vllm_serving_pareto.ipynb` | Active (real L4 3-mode SSE sweeps archived; Helm undeployed) |

## Gate 0–3 Guardrail Standards

Any code touching data curation, tokenization, training, evaluation, or artifact promotion must preserve these invariants:

- **Gate 0 (Preflight):**
  - 100% of system, user, and assistant-header prefix tokens in SFT batches carry `label == -100`.
  - DPO pairs use response-preserving truncation (trim prompt before completion) and fail if `collapsed_pair_fraction > 0.0`.
  - Exact hash and 13-gram decontamination removes any train/eval overlap (`contaminated_rows == 0`).
  - Tokenizer fertility audit checks tokens per word across `en`, `fi`, and `bn` and warns on blowup vs English.
- **Gate 1 (Smoke):** Short bounded GPU run confirming finite gradients, VRAM headroom, and clean adapter save/reload before scaling.
- **Gate 2 (Signal):** Held-out validation confirming target-language gain without exceeding language drift (`<= 2%`) or English regression (`>= -1.0 pp`) thresholds.
- **Gate 3 (Controlled Release):** Shard inventory verification, SHA-256 hash manifest, and clean subprocess load probe archived in `artifacts/gate_records/`.

## Architecture Decision Records (ADRs)

Record hard-to-reverse, trade-off-driven decisions in `docs/adr/` using sequential numbering (`NNNN-short-slug.md`).

```markdown
# ADR-NNNN: Short Title

**Status:** Proposed | Accepted | Deprecated | Superseded by ADR-XXXX

## Context
What constraint or problem requires a decision?

## Considered Options
1. Option A
2. Option B

## Decision
Which option was chosen and why?

## Consequences
What is gained and what trade-offs are accepted?
```

See existing decisions in [`docs/adr/`](docs/adr/).

## Pull Request Checklist

- [ ] `make check` (`ruff`, `mypy --strict`, `pytest -v`) passes on Python 3.12
- [ ] Pure domain terminology matches [`CONTEXT.md`](CONTEXT.md)
- [ ] Any architectural trade-off is captured in [`docs/adr/`](docs/adr/)
- [ ] YAML loading uses `yaml.safe_load` only; model loading defaults to `trust_remote_code=False`
- [ ] No fabricated metrics, secrets, `.env` files, or raw private prompts are committed
- [ ] Commit headers follow Conventional Commits and pass `.githooks/commit-msg`

## License

By contributing to BabelGate, you agree that your contributions will be licensed under the [Apache-2.0 License](LICENSE).
