# BabelGate

[![Preflight and CI](https://github.com/salmanprottoy/babelgate/actions/workflows/preflight-and-ci.yml/badge.svg)](https://github.com/salmanprottoy/babelgate/actions/workflows/preflight-and-ci.yml)
[![CodeQL](https://github.com/salmanprottoy/babelgate/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/salmanprottoy/babelgate/security/code-scanning)
[![Release](https://img.shields.io/github/v/release/salmanprottoy/babelgate)](https://github.com/salmanprottoy/babelgate/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)

> Evidence-gated multilingual LLM post-training (`en` / `fi` / `bn`) and `vLLM` serving benchmark harness.

**Status:** Milestones M0–M5 complete — **real NVIDIA L4 GPU benchmarks, QLoRA SFT, DPO, Gate 0–3 PASS records, and 3-mode `vLLM` serving sweeps archived under `artifacts/`** (full `Global-MMLU` 57-subtask runs & live Kubernetes Helm deployment remain pending).  

BabelGate closes the gap between ad-hoc fine-tuning notebooks and reproducible open-weight releases. It enforces sequential quality gates—**Preflight (Gate 0) → Smoke (Gate 1) → Signal (Gate 2) → Controlled Release (Gate 3)**—under a frozen comparator contract before promoting any adapted checkpoint or publishing serving claims.

---

## Key Features

- **Sequential Gate 0–3 release gating:** Blocks promotion unless prompt/system tokens are 100% masked (`label == -100`), DPO truncation preserves responses (`collapsed_pair_fraction == 0.0`), decontamination removes exact-hash and 13-gram leakage (`contaminated_rows == 0`), smoke runs pass VRAM/gradient checks, signal evals stay within drift/regression thresholds, and checkpoints pass SHA-256 manifest + clean-load header probes.
- **Multilingual tokenizer fertility & decontamination:** Audits tokens-per-word and truncation risk across `en`, `fi`, and `bn` with both offline CI fixtures and pinned Hugging Face tokenizers (`Qwen/Qwen3-8B` vs `unsloth/gemma-3-4b-it`).
- **Heuristic `en` / `fi` / `bn` language-drift detection:** Deterministic script/lexical detector with explicit `indeterminate` handling (excluded from drift denominator) and refusal pattern tracking.
- **Real NVIDIA L4 GPU evidence archived:** QLoRA SFT, DPO, Gate 0–3 `PASS` records, matched `belebele` (`--limit 200`) scorecards, and 3-mode `vLLM` serving Pareto sweeps (`bf16_merged`, `fp8`, `dynamic_lora`) stored as JSON under `artifacts/`.
- **Artifact-driven model card with CI drift check:** `docs/MODEL_CARD.md` is generated deterministically from verified repo JSON artifacts and checked on every PR (`make model-card-check`).
- **Security-first & cloud-ready defaults:** `safetensors`-only checkpoints, `yaml.safe_load`, zero `pickle`, `trust_remote_code=False`, cross-host `Authorization`-stripping redirects, non-root `Dockerfile.vllm`, and a linted GPU Helm chart.

---

## Why BabelGate Exists

1. **Unverified training signals:** Dropping cross-entropy loss can mask prompt tokens leaking into the loss (`label != -100`) or long non-English prompts collapsing DPO chosen/rejected sequences into identical suffixes.
2. **Multilingual drift & English regression:** Non-English adaptation frequently triggers language drift (replying in English to Finnish or Bangla prompts) or degrades baseline English reasoning without standardized multi-script detection.
3. **Missing serving economics:** Checkpoint releases rarely pair standardized accuracy benchmarks (`lm-evaluation-harness`) with live `vLLM` throughput, TTFT, ITL, and cost-per-1M-token profiles (`GuideLLM`).

---

## Quick Start (Local CPU, €0)

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/), Python 3.12, and POSIX `sh` (for `.githooks/commit-msg`).

```bash
# 1. Clone the repository and enable the commit-msg hook
git clone https://github.com/salmanprottoy/babelgate.git
cd babelgate
git config core.hooksPath .githooks

# 2. Install the pinned Python 3.12 environment
uv sync --python 3.12

# 3. Run lint, strict mypy, and CPU unit tests
make check

# 4. Run offline Gate 0 preflight smoke check
make gate0-smoke

# 5. Run offline tokenizer fertility comparison fixture
make fertility-audit

# 6. Run offline curation, model card drift check, and Helm lint (or run all via `make ci-local`)
make curate-offline
make model-card-check
make helm-lint
```

Optional extras (`hf` for `transformers`/`tokenizers`, `train` for `torch`/`trl`/`peft`/`datasets`/`mlflow`) are declared in `pyproject.toml` and are not required for default CPU verification. To re-run the real HF Hub fertility audit without modifying `uv.lock`, pass `--no-sync --with tokenizers` to `uv run`.

### Reproduce on Google Colab Pro (L4 / A100)

| Milestone | Notebook | Launch |
| --- | --- | --- |
| **M2** — Base evaluation (`vLLM` + `lm-eval` + drift) | [`m2_base_eval.ipynb`](notebooks/m2_base_eval.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salmanprottoy/babelgate/blob/main/notebooks/m2_base_eval.ipynb) |
| **M3** — QLoRA SFT + Gate 1 & Gate 2A | [`m3_sft_gate1_gate2.ipynb`](notebooks/m3_sft_gate1_gate2.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salmanprottoy/babelgate/blob/main/notebooks/m3_sft_gate1_gate2.ipynb) |
| **M4** — DPO alignment + Gate 2B & Gate 3 release | [`m4_dpo_gate3_release.ipynb`](notebooks/m4_dpo_gate3_release.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salmanprottoy/babelgate/blob/main/notebooks/m4_dpo_gate3_release.ipynb) |
| **M5** — 3-mode `vLLM` serving Pareto sweeps | [`m5_vllm_serving_pareto.ipynb`](notebooks/m5_vllm_serving_pareto.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salmanprottoy/babelgate/blob/main/notebooks/m5_vllm_serving_pareto.ipynb) |

Store `HF_TOKEN` only in Colab Secrets or environment variables—never hardcode tokens in notebooks.

### Use BabelGate on Your Own Model / Dataset

```bash
# 1. Audit tokenizer fertility on pinned Hugging Face revisions (no pickle, no trust_remote_code)
uv run --no-sync --with tokenizers python -m babelgate.data.tokenizer_fertility \
  --hf-models Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218 \
  --belebele-samples 200 --output artifacts/benchmarks/my_fertility.json

# 2. Run Gate 0 preflight against your comparator contract
uv run python -m babelgate.data.gate0_preflight \
  --contract configs/comparator_contract.yaml \
  --offline-smoke --require-pinned-revisions --output artifacts/gate_records/my_gate0.json

# 3. Evaluate language drift against any OpenAI-compatible endpoint
uv run python -m babelgate.eval.language_drift \
  --contract configs/comparator_contract.yaml \
  --base-url http://localhost:8000/v1 --model my-model \
  --input-jsonl prompts.jsonl --output artifacts/benchmarks/my_drift.json

# 4. Run Gate 3 checkpoint manifest and safetensors header probe
uv run python -m babelgate.train.release_gate \
  --run-id my_run_v010 --checkpoint-dir /path/to/merged_safetensors

# 5. Regenerate and verify the artifact-driven model card
uv run python -m babelgate.reporting.build_model_card --output docs/MODEL_CARD.md
uv run python -m babelgate.reporting.build_model_card --check --output docs/MODEL_CARD.md
```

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
- Artifact-driven model card: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
- Architecture Decision Records:
  - [`0001-base-model-selection-qwen3-8b.md`](docs/adr/0001-base-model-selection-qwen3-8b.md)
  - [`0002-weakest-sufficient-post-training-progression.md`](docs/adr/0002-weakest-sufficient-post-training-progression.md)
  - [`0003-vllm-serving-mode-benchmark-matrix.md`](docs/adr/0003-vllm-serving-mode-benchmark-matrix.md)
  - [`0004-standardized-lm-eval-and-guidellm-harness.md`](docs/adr/0004-standardized-lm-eval-and-guidellm-harness.md)
- Full M0–M5 blueprint: [`plan.md`](plan.md)

### Current Repository Layout

```text
babelgate/
├── .github/workflows/
│   └── preflight-and-ci.yml        # M1 CPU CI (ruff, mypy, pytest, offline Gate 0 & fertility)
├── configs/
│   ├── comparator_contract.yaml    # Frozen contract with pinned Qwen3-8B & Gemma-3-4B-it SHAs
│   ├── sft_qwen3_8b.yaml           # QLoRA SFT configuration
│   └── dpo_qwen3_8b.yaml           # DPO response-preserving truncation configuration
├── src/babelgate/
│   ├── _http.py                    # Shared cross-host Authorization-stripping redirect handler
│   ├── data/                       # M0–M1 active: tokenizer_fertility.py, decontamination.py, gate0_preflight.py, curate_datasets.py
│   ├── eval/                       # M2 active: language_drift.py, scorecard.py, run_lm_eval.sh, run_guidellm_sweep.sh
│   ├── train/                      # M3–M4 active: gates.py, run_sft.py, run_dpo.py, release_gate.py
│   └── reporting/                  # M5 active: build_model_card.py (artifact-driven MODEL_CARD.md builder)
├── infra/
│   ├── docker/Dockerfile.vllm      # Pinned vllm/vllm-openai:v0.36.0 non-root image (unbuilt on GPU host)
│   └── helm/babelgate-vllm/        # GPU Helm chart (helm lint/template verified; undeployed)
├── notebooks/
│   ├── m2_base_eval.ipynb          # Turnkey Colab Pro (L4/A100) M2 base evaluation notebook
│   ├── m3_sft_gate1_gate2.ipynb    # Turnkey Colab Pro M3 SFT + Gate 1/2A notebook
│   ├── m4_dpo_gate3_release.ipynb  # Turnkey Colab Pro M4 DPO + Gate 3 release notebook
│   └── m5_vllm_serving_pareto.ipynb # Turnkey Colab Pro M5 serving Pareto sweep notebook
├── tests/                          # 57 deterministic CPU unit tests (zero external network)
├── artifacts/
│   ├── gate_records/               # Gate 0–3 PASS records (offline fixture, real Hub, real L4 GPU)
│   └── benchmarks/                 # Real tokenizer fertility, Colab L4 env, lm-eval scorecards, drift, serving sweeps
├── docs/adr/                       # Standalone ADRs 0001–0004
├── CONTEXT.md                      # Pure domain glossary
├── CONTRIBUTING.md                 # Setup, verification matrix, PR checklist
└── SECURITY.md                     # Supply-chain, artifact integrity & privacy policy
```

---

## Measured M0–M5 CPU Verification

All automated checks below were executed on **Python 3.12.13** with zero GPU usage.

| Check | Command | Measured Result | Evidence Type |
| --- | --- | --- | --- |
| Lint | `uv run ruff check .` | `All checks passed!` | Local CPU |
| Strict type check | `uv run mypy src` | `Success: no issues found in 17 source files` | Local CPU |
| Unit test suite | `uv run pytest -v` | `57 passed` | Local CPU (no external network) |
| Eval scripts syntax & dry-run | `bash -n` + `--dry-run` on `run_lm_eval.sh` & `run_guidellm_sweep.sh` | Exit `0` (5 verified `lm-eval` tasks resolved; `guidellm==0.9.0` flags dry-run only) | Local CPU (unexecuted on GPU) |
| SFT/DPO runner dry-runs | `run_sft.py` / `run_dpo.py --dry-run` | Exit `0` on valid prerequisites; exit `1` on missing Gate 1/2A | Local CPU (unexecuted on GPU) |
| Model card drift check | `make model-card-check` | Exit `0` (`docs/MODEL_CARD.md` matches verified JSON artifacts verbatim) | Local CPU |
| Helm lint & template | `make helm-lint` & `helm template` | `1 chart(s) linted, 0 chart(s) failed` (default, `serviceMonitor.enabled=true`, `enableLora=true`) | Local CPU (undeployed) |
| Offline Gate 0 smoke | `make gate0-smoke` | `status: PASS`, `prompt_mask_fraction: 1.0`, `collapsed_pair_fraction: 0.0`, `contaminated_rows: 0` | **Offline fixture** ([`m0_offline_preflight.json`](artifacts/gate_records/m0_offline_preflight.json)) |
| Real tokenizer fertility | `tokenizer_fertility --hf-models ... --belebele-samples 200` | `Qwen3-8B` `WARN` (`bn` `5.9149x`), `Gemma-3-4B-it` `PASS` (`bn` `1.4097x`) | **Real HF tokenizers** ([`tokenizer_fertility_real.json`](artifacts/benchmarks/tokenizer_fertility_real.json)) |
| Real Gate 0 curation | `curate_datasets --mode hub --require-pinned-revisions` | `status: PASS`, `revisions_pinned: true`, 450 SFT + 450 DPO, `prompt_mask_fraction: 1.0`, `collapsed_pair_fraction: 0.0`, `contaminated_rows: 0` | **Real HF Hub** ([`gate0_report.json`](artifacts/gate_records/gate0_report.json)) |

---

## Real Tokenizer Fertility (`Qwen/Qwen3-8B` vs `unsloth/gemma-3-4b-it`)

Measured via `tokenizers.Tokenizer.from_file` (zero `pickle`, zero `trust_remote_code`) on the **first 200 `facebook/belebele` test passages per language** (not the training distribution; `max_seq_len=2048`, `blowup_threshold_ratio=3.0`). Source: [`artifacts/benchmarks/tokenizer_fertility_real.json`](artifacts/benchmarks/tokenizer_fertility_real.json) (`evidence_type: "real_hf_tokenizer"`).

| Model Tokenizer | Pinned Revision SHA | `tokenizer.json` SHA-256 |
| --- | --- | --- |
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| `unsloth/gemma-3-4b-it` | `bf46152c47f5dd20b896357cb51abc4c03b8ee8c` | `4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795` |

| Model Tokenizer | Language | Samples | Words | Tokens | Tokens / Word | p50 / p95 / max Tokens | Ratio vs `en` | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `Qwen/Qwen3-8B` | `en` | 200 | 16890 | 20790 | `1.2309` | `100.0` / `175.15` / `201` | `1.0000` | `PASS` |
| `Qwen/Qwen3-8B` | `fi` | 200 | 12205 | 42189 | `3.4567` | `212.0` / `379.0` / `415` | `2.8083` | `PASS` |
| `Qwen/Qwen3-8B` | `bn` | 200 | 13726 | 99935 | `7.2807` | `475.0` / `749.1` / `968` | `5.9149` | `WARN` (blowup) |
| `unsloth/gemma-3-4b-it` | `en` | 200 | 16890 | 20386 | `1.207` | `99.0` / `176.0` / `204` | `1.0000` | `PASS` |
| `unsloth/gemma-3-4b-it` | `fi` | 200 | 12205 | 34633 | `2.8376` | `170.5` / `295.0` / `330` | `2.3510` | `PASS` |
| `unsloth/gemma-3-4b-it` | `bn` | 200 | 13726 | 23354 | `1.7014` | `114.0` / `186.1` / `219` | `1.4097` | `PASS` |

`Qwen/Qwen3-8B` hits **`5.9149x`** Bangla fertility relative to English (`WARN` blowup, `7.2807` tok/word) compared with **`1.4097x`** (`PASS`, `1.7014` tok/word) for `unsloth/gemma-3-4b-it`. This validates the need for the automated fertility audit and flags a concrete Bangla sequence-budget risk on `Qwen3-8B` ([ADR-0001](docs/adr/0001-base-model-selection-qwen3-8b.md)), reinforcing why response-preserving truncation and `Gemma-3` comparison remain essential.

---

## M1 Real Gate 0 Dataset Curation

Executed against pinned HF Hub datasets and the real `Qwen/Qwen3-8B` tokenizer (`evidence_type: "real_hub"`). Full provenance and audit output are archived in [`artifacts/gate_records/gate0_report.json`](artifacts/gate_records/gate0_report.json); curated JSONL splits live locally in gitignored `artifacts/local/curated/`.

- **Overall gate status:** `PASS` (`revisions_pinned: true`, `blocking_reasons: []`)
- **SFT label-mask audit (450 rows; 150 `en` / 150 `fi` / 150 `bn`):** `prompt_mask_fraction: 1.0` (`50493`/`50493` prompt tokens masked, `132745`/`132745` completion tokens supervised, 0 violations)
- **DPO truncation audit (450 pairs; 150 `en` / 150 `fi` / 150 `bn`):** `collapsed_pair_fraction: 0.0` (0 collapsed out of 450)
- **Deduplication & decontamination:** `duplicates_removed: 4`, `contaminated_rows_removed: 0`, `contaminated_rows: 0` against the **first 200 rows** of each available held-out eval split (**1,000 rows total**: `facebook/belebele` `200×3` + `CohereLabs/Global-MMLU` `200×2` for `en`/`bn`, not the full test sets; 13-gram + exact hash)
- **Real-data fertility (`Qwen/Qwen3-8B`, 750 rows/lang):** `en` `1.4442` tok/word (`1.0x`), `fi` `3.479` tok/word (`2.409x`), `bn` `6.559` tok/word (`4.5417x`, `WARN` blowup, `truncation_risk_count: 3`, `max_tokens: 2268`)

### Dataset Provenance & Availability Notes

| Role | Repo ID | Pinned Revision SHA | Languages | Notes |
| --- | --- | --- | --- | --- |
| SFT | `CohereLabs/aya_dataset` | `f9ea04583f02a8f86404ff6c58bf75fe637df8a2` | `en`, `fi`, `bn` | Human-annotated multilingual instruction dataset (200 fetched/lang → 150 balanced/lang) |
| DPO | `trl-lib/ultrafeedback_binarized` | `47124cb5778f5d50de1c7676a412828f3ea7c555` | `en` | English preference pairs (199 fetched → 150 balanced) |
| DPO | `Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered` | `78ab7005e6731281bf662c7f0cfd99ad54ad4f1d` | `fi` | Public **DeepL-translated** Finnish UltraFeedback preference pairs |
| DPO | `nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1` | `c79b929d504f6c2d003d2c7fe00aa5ae37a001b7` | `bn` | Public **translated** Bangla UltraFeedback preference pairs |
| Eval index | `facebook/belebele` | `c8e56b6fb6e58e7000e648ffb8828375ac7c059b` | `en`, `fi`, `bn` | Held-out reading comprehension split (200/lang) |
| Eval index | `CohereLabs/Global-MMLU` | `0e619dbeb34206cd48705a1a0ea7fb21cae09993` | `en`, `bn` | Held-out MMLU split (200/lang; **no `fi` config exists**) |

Unavailable eval sources documented honestly in `gate0_report.json`: `gsarti/flores_101` (HTTP 501 — not indexed for HF Datasets Server REST pagination), `facebook/flores` and `openlanguagedata/flores_plus` (gated, HTTP 401 without accepted terms / `HF_TOKEN`), and `CohereLabs/Global-MMLU (fi)` (no Finnish config).

---

## Real Google Colab Pro GPU Results (`NVIDIA L4`, `23034 MiB`)

Executed on **Google Colab Pro `NVIDIA L4` (`23034 MiB`, compute capability `8.9`, driver `580.82.07`, CUDA `13.0`)** with `torch 2.14.1+cu130`, `transformers 5.24.1`, `trl 1.20.0`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `vllm 0.33.0`, `lm_eval 0.4.13`, and `safetensors 0.8.0` ([`artifacts/benchmarks/colab_env.json`](artifacts/benchmarks/colab_env.json)). All artifacts carry `evidence_type: "real_gpu"` and share the identical frozen comparator digest (`Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`, `temperature=0.0`, `top_p=1.0`, `max_tokens=512`, `seed=42`).

### Matched Quality (`Base` vs `SFT` vs `SFT+DPO`, `lm-eval` + Heuristic Drift)

Executed via `lm-eval` (`local-completions` against `vLLM 0.33.0` `bf16`, `0-shot`, `--limit 200`, `--seed 42`, `num_concurrent=16`). Standard errors are binomial `±stderr` on `n=200` samples/language.

| Variant | `belebele_eng_Latn` | `belebele_fin_Latn` | `belebele_ben_Beng` | `global_mmlu_full_en` | `global_mmlu_full_bn` | Drift (`scorable`) | Indeterminate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base (`Qwen3-8B`) | `0.945` (`±0.0162`) | `0.820` (`±0.0272`) | `0.675` (`±0.0332`) | Pending GPU execution | Pending GPU execution | `0.0` (`292/300`) | `8` (`2.67%`) |
| QLoRA SFT (`sft_merged_16bit`) | `0.940` (`±0.0168`) | `0.845` (`±0.0257`) | `0.695` (`±0.0326`) | Pending GPU execution | Pending GPU execution | `0.0` (`252/300`) | `48` (`16.0%`) |
| SFT + DPO (`dpo_merged_16bit`) | `0.945` (`±0.0162`) | `0.845` (`±0.0257`) | `0.695` (`±0.0326`) | Pending GPU execution | Pending GPU execution | `0.0` (`252/300`) | `48` (`16.0%`) |

> **Statistical honesty note:** Point estimates pass Gate 2A (`en -0.5 pp`, `fi +2.5 pp`, `bn +2.0 pp`) and Gate 2B (`en 0.0 pp`, `fi +2.5 pp`, `bn +2.0 pp`, `dpo_margin_mean +0.005571`), **but** with `--limit 200` the gains lie within `±1σ` binomial stderr (`±1.62`–`3.26 pp`). Treat these as pilot signal rather than statistically conclusive accuracy claims.

> **Deferred benchmarks:** `flores_en_fi` and `flores_en_bn` are listed under `deferred_benchmarks` in `configs/comparator_contract.yaml` pending custom task YAMLs or verified upstream `lm-eval` task names.

### Gate 1–3 GPU Artifacts

| Gate | Artifact | Status | Key Measured Evidence |
| --- | --- | --- | --- |
| Gate 1 (SFT Smoke) | [`gate1_sft_smoke.json`](artifacts/gate_records/gate1_sft_smoke.json) | `PASS` | `steps=50`, `loss: 2.8653 → 2.3477`, peak VRAM `52.44%` (`11.55 GiB`), reload OK |
| M3 Full SFT | [`m3_sft_train_summary.json`](artifacts/gate_records/m3_sft_train_summary.json) | Complete | `steps=113`, `train_rows=450`, `loss_full_last=0.7436`, `elapsed_s=291.3` |
| Gate 2A (SFT Signal) | [`gate2a_sft_signal.json`](artifacts/gate_records/gate2a_sft_signal.json) | `PASS` | `en=-0.5 pp`, `fi=+2.5 pp`, `bn=+2.0 pp`, `drift=0.0` |
| Gate 3 (SFT Release) | [`checkpoint_release_qwen3_8b_sft_v010.json`](artifacts/gate_records/checkpoint_release_qwen3_8b_sft_v010.json) | `PASS` | `10` SHA-256 files, `4` shards, `399` tensors, `rank_evidence=verified` |
| Gate 1 (DPO Smoke) | [`gate1_dpo_smoke.json`](artifacts/gate_records/gate1_dpo_smoke.json) | `PASS` | `steps=50`, `loss: 0.6931 → 0.6755`, `dpo_margin_delta=+0.011285`, VRAM `50.52%` (`11.13 GiB`) |
| M4 Full DPO | [`m4_dpo_train_summary.json`](artifacts/gate_records/m4_dpo_train_summary.json) | Complete | `steps=75`, `train_pairs=300`, `collapsed=0.0`, `dpo_margin_mean_all=0.005571` |
| Gate 2B (DPO Signal) | [`gate2b_dpo_signal.json`](artifacts/gate_records/gate2b_dpo_signal.json) | `PASS` | `en=0.0 pp`, `fi=+2.5 pp`, `bn=+2.0 pp`, `drift=0.0`, `margin_mean=0.005571` |
| Gate 3 (DPO Release) | [`checkpoint_release_qwen3_8b_dpo_v010.json`](artifacts/gate_records/checkpoint_release_qwen3_8b_dpo_v010.json) | `PASS` | `10` SHA-256 files, `4` shards, `399` tensors, `rank_evidence=verified` |

### Serving Pareto Frontier (`vLLM 0.33.0` + `aiohttp` OpenAI SSE Sweep, `NVIDIA L4`)

Swept across concurrencies `c ∈ {1, 2, 4, 8, 16}` (`max_tokens=128`, `0.0` error rate across all 15 points). Peak `c=16` metrics below (full 5-point curves archived under `artifacts/benchmarks/serving_*.json`):

| Serving Mode | Artifact | p50 TTFT (ms) | p95 TTFT (ms) | p95 ITL (ms/tok) | Peak Throughput (`c=16`) | Cost / 1M Tokens |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Merged `bf16` | [`serving_bf16_merged.json`](artifacts/benchmarks/serving_bf16_merged.json) | `174.82` | `214.25` | `64.38` | `244.97 tok/s` | — (Colab CU) |
| Native `FP8` | [`serving_fp8.json`](artifacts/benchmarks/serving_fp8.json) | `109.61` | `129.63` (-39.5%) | `38.64` (-40.0%) | `407.63 tok/s` (1.66x) | — (Colab CU) |
| Dynamic LoRA (`r=16`) | [`serving_dynamic_lora.json`](artifacts/benchmarks/serving_dynamic_lora.json) | `184.35` | `237.18` | `66.65` | `236.21 tok/s` (-3.6%) | — (Colab CU) |

- **Empirical fertility latency impact:** During `lm_eval`, `belebele_ben_Beng` ran ~6× slower than `belebele_eng_Latn` (~4 it/s vs ~25 it/s on Base), matching `Qwen/Qwen3-8B`'s `5.9149x` Bangla tokenizer fertility ratio.
- **FP8 vs SLO note:** Native L4 `FP8` delivers `1.66x` throughput and `-40.0%` ITL p95 vs `bf16`, though `38.64 ms/tok` at `c=16` remains slightly above the `<35 ms/tok` target SLO.

---

## Known Limits (v0.1.0 / M5 Complete — Real L4 GPU Pilot)

- **Pilot `lm-eval` sample size & unrun `Global-MMLU`:** Archived GPU scores cover `belebele_eng_Latn`, `belebele_fin_Latn`, and `belebele_ben_Beng` at `--limit 200` (`±1.62`–`3.26 pp` binomial stderr); `global_mmlu_full_en` and `global_mmlu_full_bn` (57 subtasks each; ~22,800 questions at `--limit 200`) remain `Pending GPU execution`.
- **Heuristic drift `indeterminate` shift after fine-tuning:** SFT and DPO produced more concise answers, raising heuristic `indeterminate_rate` from `2.67%` (`8/300` on Base: `en=2`, `fi=6`, `bn=0`) to `16.0%` (`48/300` on both SFT and DPO: `en=21`, `fi=26`, `bn=1`). While `drift_rate` among scorable answers stayed `0.0`, shorter outputs leave fewer lexical cues for `heuristic_script_lexical` v0.2.0.
- **Serving sweep tool & Colab cost basis:** Live L4 sweeps used `aiohttp_openai_sse_sweep` against `vllm 0.33.0` OpenAI SSE streaming (rather than the `guidellm==0.9.0` CLI wrapper, which remains dry-run checked only). `hourly_gpu_cost_usd` and `cost_per_1m_tokens_usd` are `null` (`—`) because Google Colab Pro bills compute units rather than USD/hr.
- **Colab `vLLM` vs Docker image version:** Live Colab sweeps ran on `vllm 0.33.0`, whereas `infra/docker/Dockerfile.vllm` pins `vllm/vllm-openai:v0.36.0` (unbuilt on a GPU host).
- **Kubernetes Helm chart undeployed:** `infra/helm/babelgate-vllm/` is `helm lint`/`helm template` verified only—no live GPU Kubernetes deployment has been executed.
- **Gate 3 clean-load probe scope:** `release_gate.py` validates `config.json`/`tokenizer.json` JSON and binary `.safetensors` headers/tensor byte offsets (rejecting zero-tensor files, symlinks, and pickle suffixes) in an isolated subprocess—it is **not** a full `AutoModel` forward-pass load probe (though the merged SFT and DPO checkpoints were subsequently loaded and served live by `vLLM 0.33.0`).
- **Inactive MLflow reporting:** `run_sft.py` and `run_dpo.py` currently pass `report_to=[]`, leaving MLflow experiment tracking inactive until enabled on a live run.
- **Deferred `FLORES` `lm-eval` tasks:** `flores_en_fi` and `flores_en_bn` remain under `deferred_benchmarks` in `configs/comparator_contract.yaml` because upstream `lm-evaluation-harness` has no matching tasks.
- **Heuristic language-drift detector:** `babelgate.eval.language_drift` (`EVALUATOR_VERSION = "0.2.0"`, `classifier_kind = "heuristic_script_lexical"`) is a deterministic script/lexical heuristic, not a trained language-ID model; some non-English Latin text (e.g., German with diacritics) can still be misclassified as `fi`.
- **Translated `fi`/`bn` DPO provenance:** Public ungated Finnish (`Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered`) and Bangla (`nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1`) preference splits are machine-translated from UltraFeedback rather than natively authored; evaluate target-language naturalness closely at full-scale Gate 2.
- **Sampled eval decontamination & missing `FLORES` / `Global-MMLU (fi)` coverage:** `contaminated_rows: 0` in `gate0_report.json` was checked against only the **first 200 rows** of each available split (`1,000` rows total across `facebook/belebele` `en`/`fi`/`bn` and `CohereLabs/Global-MMLU` `en`/`bn`), not the full test sets. `gsarti/flores_101` returned HTTP 501, `facebook/flores` and `openlanguagedata/flores_plus` are gated (HTTP 401), and `CohereLabs/Global-MMLU` has no `fi` config.
- **Fertility sample scope & lexical decontamination:** The real tokenizer fertility audit evaluates the first 200 `facebook/belebele` test passages per language rather than the full training distribution (inside the curated `gate0_report.json` batch itself, `Qwen/Qwen3-8B` still shows `bn` blowup at `4.5417x` and `truncation_risk_count: 3`). Exact-hash and 13-gram decontamination catch verbatim overlap, not semantic paraphrases or translated leakage.
- **Optional `hf` / `train` dependencies & offline CI:** `uv.lock` keeps default installs lightweight (CPU only). `.github/workflows/preflight-and-ci.yml` runs deterministic offline CPU checks (including SHA-pinned actions, `bash -n`, `build_model_card --check`, and `helm lint`/`template`; no Hub network calls, no GPU, and no automated `pip-audit`/secret-scanning gate yet; see [`SECURITY.md`](SECURITY.md#known-security-gaps-v010--m5)).

---

## Contributing, Security & License

- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Code of Conduct:** See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- **Security Policy & Vulnerability Disclosure:** See [`SECURITY.md`](SECURITY.md) (private advisories at `https://github.com/salmanprottoy/babelgate/security/advisories/new`)
- **License:** Apache-2.0 — Copyright 2026 Salman Prottoy ([`LICENSE`](LICENSE))
