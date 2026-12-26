# BabelGate

> Evidence-gated multilingual LLM post-training (`en` / `fi` / `bn`) and `vLLM` serving benchmark harness.

**Status:** Milestone M0 (Local CPU, €0) complete; Milestones M1–M5 pending (M2–M5 pending GPU execution).  
**License:** [Apache-2.0](LICENSE) | **Python:** 3.12 (pinned via `uv`)

BabelGate closes the gap between ad-hoc fine-tuning notebooks and reproducible open-weight releases. It enforces sequential quality gates—**Preflight (Gate 0) → Smoke (Gate 1) → Signal (Gate 2) → Controlled Release (Gate 3)**—under a frozen comparator contract before promoting any adapted checkpoint or publishing serving claims.

---

## Why BabelGate Exists

1. **Unverified training signals:** Dropping cross-entropy loss can mask prompt tokens leaking into the loss (`label != -100`) or long non-English prompts collapsing DPO chosen/rejected sequences into identical suffixes.
2. **Multilingual drift & English regression:** Non-English adaptation frequently triggers language drift (replying in English to Finnish or Bangla prompts) or degrades baseline English reasoning without standardized multi-script detection.
3. **Missing serving economics:** Checkpoint releases rarely pair standardized accuracy benchmarks (`lm-evaluation-harness`) with live `vLLM` throughput, TTFT, ITL, and cost-per-1M-token profiles (`GuideLLM`).

---

## Quick Start (Local CPU, €0)

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/), Python 3.12, and POSIX `sh` (for `.githooks/commit-msg`).

```bash
# 1. Enable repository commit-msg hook
git config core.hooksPath .githooks

# 2. Install the pinned Python 3.12 environment
uv sync --python 3.12

# 3. Run lint, strict mypy, and CPU unit tests
make check

# 4. Run offline Gate 0 preflight smoke check
make gate0-smoke

# 5. Run offline tokenizer fertility comparison fixture
make fertility-audit
```

Optional extras (`hf` for `transformers`/`tokenizers`, `train` for `torch`/`trl`/`peft`/`datasets`/`mlflow`) are declared in `pyproject.toml` and are not required for M0 CPU verification.

### GPU Execution (M2–M5)

Milestones M0–M1 run locally on CPU (€0). GPU milestones M2–M5 (`Qwen3-8B` QLoRA SFT/DPO, `vLLM`, `lm-eval[vllm]`, and `GuideLLM` sweeps) can run on **Google Colab Pro** (L4 24GB / A100 runtimes, drawing from monthly compute units) or any single 16GB–24GB+ CUDA GPU. Keep `HF_TOKEN` out of notebooks and commits (use Colab Secrets / environment variables), and archive only verified JSON artifacts under `artifacts/`—never commit weights or raw checkpoints.

---

## Architecture & Gate 0–3 Pipeline

```text
Open en/fi/bn Corpora
  → Gate 0: Preflight Contract (CPU: schema, decontam, -100 label mask, DPO non-collapse, fertility)
  → Gate 1: 50-Step Smoke Run (GPU: grad norm, VRAM headroom, adapter reload)
  → Stage 1: QLoRA SFT → Gate 2A: Signal Eval (held-out Belebele, drift < 2%, EN delta >= -1.0 pp)
  → Stage 2: DPO Alignment → Gate 2B: Held-out DPO Margin & Zero EN Regression Check
  → Gate 3: Checkpoint Release Record (shard inventory, SHA-256 manifest, clean-load probe)
  → vLLM Serving Benchmark (bf16 merged vs AWQ/FP8 vs Dynamic LoRA) + lm-eval + GuideLLM
```

- Domain glossary (pure domain terms): [`CONTEXT.md`](CONTEXT.md)
- Architecture Decision Records:
  - [`0001-base-model-selection-qwen3-8b.md`](docs/adr/0001-base-model-selection-qwen3-8b.md)
  - [`0002-weakest-sufficient-post-training-progression.md`](docs/adr/0002-weakest-sufficient-post-training-progression.md)
  - [`0003-vllm-serving-mode-benchmark-matrix.md`](docs/adr/0003-vllm-serving-mode-benchmark-matrix.md)
  - [`0004-standardized-lm-eval-and-guidellm-harness.md`](docs/adr/0004-standardized-lm-eval-and-guidellm-harness.md)
- Full M0–M5 blueprint: [`plan.md`](plan.md)

### Current Repository Layout

```text
babelgate/
├── configs/
│   ├── comparator_contract.yaml    # Frozen base/tokenizer contract (placeholder SHAs until M2)
│   ├── sft_qwen3_8b.yaml           # QLoRA SFT configuration
│   └── dpo_qwen3_8b.yaml           # DPO response-preserving truncation configuration
├── src/babelgate/
│   ├── data/                       # M0 active: tokenizer_fertility.py, decontamination.py, gate0_preflight.py
│   ├── train/                      # Planned M3–M4 (package stub only)
│   ├── eval/                       # Planned M2–M5 (package stub only)
│   └── reporting/                  # Planned M5 (package stub only)
├── tests/                          # 23 deterministic CPU unit tests
├── artifacts/
│   ├── gate_records/               # m0_offline_preflight.json (offline fixture)
│   └── benchmarks/                 # Empty until GPU runs in M2–M5
├── docs/adr/                       # Standalone ADRs 0001–0004
├── CONTEXT.md                      # Pure domain glossary
├── CONTRIBUTING.md                 # Setup, verification matrix, PR checklist
└── SECURITY.md                     # Supply-chain, artifact integrity & privacy policy
```

---

## Measured M0 CPU Verification

All checks below were executed locally on **Python 3.12.13** with zero network calls and zero GPU usage.

| Check | Command | Measured Result | Evidence Type |
| --- | --- | --- | --- |
| Lint | `uv run ruff check .` | `All checks passed!` | Local CPU |
| Strict type check | `uv run mypy src` | `Success: no issues found in 8 source files` | Local CPU |
| Unit test suite | `uv run pytest -v` | `23 passed` | Local CPU (no network) |
| Gate 0 preflight | `make gate0-smoke` | `status: PASS`, `prompt_mask_fraction: 1.0`, `collapsed_pair_fraction: 0.0`, `contaminated_rows: 0`, `revisions_pinned: false` | **Offline fixture** (`artifacts/gate_records/m0_offline_preflight.json`) |
| Tokenizer fertility check | `make fertility-audit` | Exit `0`; see offline fixture table below | **Offline fixture** (`OfflineMultilingualTokenizer`) |

### Offline Fixture Tokenizer Fertility Summary

> **Note:** The values below come from the deterministic CPU test fixture `OfflineMultilingualTokenizer` (4 sample sentences per language, `max_seq_len=2048`, `blowup_threshold_ratio=3.0`). They are **not** real `Qwen/Qwen3-8B` or `google/gemma-3-4b-it` tokenizer measurements.

| Fixture Profile | Language | Samples | Words | Tokens | Tokens / Word | Ratio vs `en` | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `offline:english_centric` | `en` | 4 | 47 | 63 | `1.3404` | `1.0000` | `PASS` |
| `offline:english_centric` | `fi` | 4 | 31 | 85 | `2.7419` | `2.0456` | `PASS` |
| `offline:english_centric` | `bn` | 4 | 42 | 249 | `5.9286` | `4.4229` | `WARN` (blowup) |
| `offline:multilingual_balanced` | `en` | 4 | 47 | 58 | `1.234` | `1.0000` | `PASS` |
| `offline:multilingual_balanced` | `fi` | 4 | 31 | 63 | `2.0323` | `1.6468` | `PASS` |
| `offline:multilingual_balanced` | `bn` | 4 | 42 | 91 | `2.1667` | `1.7557` | `PASS` |

---

## Pending Benchmarks (Not Yet Executed)

No GPU runs have been executed in this repository yet. All tables below remain placeholders until real artifact JSON files are archived under `artifacts/benchmarks/`.

### Real Tokenizer Fertility (`Qwen3-8B` vs `Gemma-3-4B-it`)

| Model Tokenizer | `en` tok/word | `fi` tok/word | `bn` tok/word | `bn`/`en` ratio |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3-8B` | Pending real-tokenizer run (HF Hub, CPU) | Pending real-tokenizer run (HF Hub, CPU) | Pending real-tokenizer run (HF Hub, CPU) | Pending real-tokenizer run (HF Hub, CPU) |
| `google/gemma-3-4b-it` | Pending real-tokenizer run (HF Hub, CPU) | Pending real-tokenizer run (HF Hub, CPU) | Pending real-tokenizer run (HF Hub, CPU) | Pending real-tokenizer run (HF Hub, CPU) |

### Matched Quality (`Base` vs `SFT` vs `SFT+DPO`, `lm-eval[vllm]`)

| Variant | `belebele_eng_Latn` | `belebele_fin_Latn` | `belebele_ben_Beng` | `global_mmlu_full_en` | `global_mmlu_full_bn` | `flores_en_fi` | `flores_en_bn` | Language Drift (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base (`Qwen3-8B`) | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| QLoRA SFT | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| SFT + DPO | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |

### Serving Pareto Frontier (`vLLM` + `GuideLLM`)

| Serving Mode | p50 TTFT | p95 TTFT | p95 ITL (ms/tok) | Max Throughput (tok/s at SLO) | Cost / 1M Tokens |
| --- | --- | --- | --- | --- | --- |
| Merged `bf16` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| Quantized `AWQ` / `FP8` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| Dynamic LoRA (`--enable-lora`) | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |

---

## Known Limits (v0.1.0 / M0)

- **Placeholder model/tokenizer SHAs:** `configs/comparator_contract.yaml` uses `<PIN_EXACT_HF_COMMIT_SHA>` and `<PIN_EXACT_TOKENIZER_SHA>` placeholders (`revisions_pinned: false` in `m0_offline_preflight.json`). Release-mode gating (`--require-pinned-revisions`) fails until real Hub commit SHAs are pinned.
- **Milestones M1–M5 not yet built:** Dataset curation, QLoRA SFT/DPO trainers, Gate 3 `release_gate.py` (SHA-256 manifest + load probe), `lm-eval[vllm]` wrapper, `language_drift.py`, `GuideLLM` sweep scripts, `build_model_card.py`, `vLLM` Dockerfile, and Kubernetes GPU Helm chart are planned in [`plan.md`](plan.md) and not yet implemented.
- **Offline fixture tokenizer is not a real tokenizer:** `OfflineMultilingualTokenizer` deterministically models higher Finnish/Bangla fragmentation for CPU testing only; it cannot substitute for `Qwen/Qwen3-8B` or `google/gemma-3-4b-it` fertility audits.
- **Lexical decontamination only:** Exact-hash and 13-gram matching catch verbatim and contiguous phrasing overlap, not semantic paraphrases or translated leakage.
- **CPU-only default install:** `transformers`, `tokenizers`, `torch`, `trl`, `peft`, `datasets`, and `mlflow` are optional extras (`hf`, `train`) and were not installed or exercised during M0 verification.
- **No CI workflow yet:** `.github/workflows/preflight-and-ci.yml` and automated SCA/secret scanning are scheduled for follow-up milestones (see [`SECURITY.md`](SECURITY.md#known-security-gaps-v010--m0)).

---

## Contributing, Security & License

- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Code of Conduct:** See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- **Security Policy & Vulnerability Disclosure:** See [`SECURITY.md`](SECURITY.md) (private advisories at `https://github.com/salmanprottoy/babelgate/security/advisories/new`)
- **License:** Apache-2.0 — Copyright 2026 Salman Prottoy ([`LICENSE`](LICENSE))
