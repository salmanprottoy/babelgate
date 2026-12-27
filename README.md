# BabelGate

> Evidence-gated multilingual LLM post-training (`en` / `fi` / `bn`) and `vLLM` serving benchmark harness.

**Status:** Milestones M0–M1 complete (CPU + real HF Hub); **Milestones M2–M5 implementation complete (CPU/lint/template-verified; unexecuted on GPU or live Kubernetes cluster)**.  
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

# 6. Run offline curation, model card drift check, and Helm lint (or run all via `make ci-local`)
make curate-offline
make model-card-check
make helm-lint
```

Optional extras (`hf` for `transformers`/`tokenizers`, `train` for `torch`/`trl`/`peft`/`datasets`/`mlflow`) are declared in `pyproject.toml` and are not required for default CPU verification. To re-run the real HF Hub fertility audit without modifying `uv.lock`, pass `--no-sync --with tokenizers` to `uv run`.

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
│   ├── eval/                       # M2 harness (unexecuted on GPU): language_drift.py, scorecard.py, run_lm_eval.sh, run_guidellm_sweep.sh
│   ├── train/                      # M3–M4 runners & Gate 3 (unexecuted on GPU): gates.py, run_sft.py, run_dpo.py, release_gate.py
│   └── reporting/                  # M5 active: build_model_card.py (artifact-driven MODEL_CARD.md builder)
├── infra/
│   ├── docker/Dockerfile.vllm      # Pinned vllm/vllm-openai:v0.36.0 non-root image (unbuilt on GPU host)
│   └── helm/babelgate-vllm/        # GPU Helm chart (helm lint/template verified; undeployed)
├── notebooks/
│   ├── m2_base_eval.ipynb          # Turnkey Colab Pro (L4/A100) M2 base evaluation notebook (unexecuted)
│   ├── m3_sft_gate1_gate2.ipynb    # Turnkey Colab Pro M3 SFT + Gate 1/2A notebook (unexecuted)
│   ├── m4_dpo_gate3_release.ipynb  # Turnkey Colab Pro M4 DPO + Gate 3 release notebook (unexecuted)
│   └── m5_vllm_serving_pareto.ipynb # Turnkey Colab Pro M5 serving Pareto sweep notebook (unexecuted)
├── tests/                          # 56 deterministic CPU unit tests (zero external network)
├── artifacts/
│   ├── gate_records/               # m0_offline_preflight.json (offline fixture) + gate0_report.json (real Hub)
│   └── benchmarks/                 # tokenizer_fertility_real.json (real HF tokenizers on Belebele)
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
| Unit test suite | `uv run pytest -v` | `56 passed` | Local CPU (no external network) |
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

## Pending GPU Benchmarks (Not Yet Executed)

The M2 evaluation harness (`src/babelgate/eval/`, `notebooks/m2_base_eval.ipynb`) is **code only and has not been run on a GPU**. No parser yet converts raw `lm-eval` or `GuideLLM` outputs into `LMEvalScorecard` or `GuideLLMSweepResult` (`parsed_into_scorecard: false`). All tables below remain placeholders until real artifact JSON files are archived under `artifacts/benchmarks/`.

### Matched Quality (`Base` vs `SFT` vs `SFT+DPO`, `lm-eval[vllm]`)

Only the 5 verified upstream `lm-eval` tasks below are active in `configs/comparator_contract.yaml`; `flores_en_fi` and `flores_en_bn` are moved to `deferred_benchmarks` because upstream `lm-evaluation-harness` has no matching tasks.

| Variant | `belebele_eng_Latn` | `belebele_fin_Latn` | `belebele_ben_Beng` | `global_mmlu_full_en` | `global_mmlu_full_bn` | Language Drift (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Base (`Qwen3-8B`) | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| QLoRA SFT | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| SFT + DPO | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |

> **Deferred benchmarks:** `flores_en_fi` and `flores_en_bn` are listed under `deferred_benchmarks` in `configs/comparator_contract.yaml` pending custom task YAMLs or verified upstream `lm-eval` task names.

### Serving Pareto Frontier (`vLLM` + `GuideLLM`)

| Serving Mode | p50 TTFT | p95 TTFT | p95 ITL (ms/tok) | Max Throughput (tok/s at SLO) | Cost / 1M Tokens |
| --- | --- | --- | --- | --- | --- |
| Merged `bf16` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| Quantized `AWQ` / `FP8` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| Dynamic LoRA (`--enable-lora`) | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |

---

## Known Limits (v0.1.0 / M5 Code Complete)

- **M2–M5 unexecuted on GPU / live cluster & no raw-output parser yet:** `src/babelgate/eval/`, `src/babelgate/train/`, `infra/docker/Dockerfile.vllm`, `infra/helm/babelgate-vllm/`, and all four Colab notebooks (`m2`, `m3`, `m4`, `m5`) are **CPU/lint/template-verified only and unexecuted on GPU or a live Kubernetes cluster**. Nothing yet parses raw `lm-eval` or `GuideLLM` JSON into `LMEvalScorecard` or `GuideLLMSweepResult` (`parsed_into_scorecard: false`), and `guidellm==0.9.0` CLI flags remain unverified against a live run.
- **Gate 3 clean-load probe scope & optional rank evidence:** `release_gate.py` validates `config.json`/`tokenizer.json` JSON and binary `.safetensors` headers/tensor byte offsets (rejecting zero-tensor files, symlinks, and pickle suffixes) in an isolated subprocess—it is **not** a full `AutoModel` forward-pass load probe. When `--rank-evidence-json` is omitted, rank-save evidence is recorded honestly as `unverified_not_provided` rather than assuming rank 0 succeeded.
- **Inactive MLflow reporting:** `run_sft.py` and `run_dpo.py` currently pass `report_to=[]`, leaving MLflow experiment tracking inactive until enabled on a live run.
- **Deferred `FLORES` `lm-eval` tasks:** `flores_en_fi` and `flores_en_bn` were moved to `deferred_benchmarks` in `configs/comparator_contract.yaml` because upstream `lm-evaluation-harness` has no matching tasks.
- **Heuristic language-drift detector:** `babelgate.eval.language_drift` (`EVALUATOR_VERSION = "0.2.0"`, `classifier_kind = "heuristic_script_lexical"`) is a deterministic script/lexical heuristic, not a trained language-ID model. Short or ambiguous answers return `indeterminate` and are excluded from the drift denominator; some non-English Latin text (e.g., German with diacritics) can still be misclassified as `fi`.
- **Minor model-card display note:** In `docs/MODEL_CARD.md`, the fertility table's `Status` column currently reflects the tokenizer-level status (`WARN`) on all rows of a tokenizer rather than per-language blowup status (only `bn` is in `blowup_languages`).
- **Translated `fi`/`bn` DPO provenance:** Public ungated Finnish (`Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered`) and Bangla (`nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1`) preference splits are machine-translated from UltraFeedback rather than natively authored; evaluate target-language naturalness closely at Gate 2.
- **Sampled eval decontamination & missing `FLORES` / `Global-MMLU (fi)` coverage:** `contaminated_rows: 0` in `gate0_report.json` was checked against only the **first 200 rows** of each available split (`1,000` rows total across `facebook/belebele` `en`/`fi`/`bn` and `CohereLabs/Global-MMLU` `en`/`bn`), not the full test sets. `gsarti/flores_101` returned HTTP 501, `facebook/flores` and `openlanguagedata/flores_plus` are gated (HTTP 401), and `CohereLabs/Global-MMLU` has no `fi` config.
- **Fertility sample scope:** The real tokenizer fertility audit evaluates the first 200 `facebook/belebele` test passages per language rather than the full training distribution (note that inside the curated `gate0_report.json` batch itself, `Qwen/Qwen3-8B` still shows `bn` blowup at `4.5417x` and `truncation_risk_count: 3`).
- **Lexical decontamination only:** Exact-hash and 13-gram matching catch verbatim and contiguous phrasing overlap, not semantic paraphrases or translated leakage.
- **Optional `hf` / `train` dependencies:** `uv.lock` keeps default installs lightweight (CPU only). `transformers`, `tokenizers`, `torch`, `trl`, `peft`, `datasets`, and `mlflow` stay in optional extras; real M1 tokenizer fertility ran via `uv run --no-sync --with tokenizers`.
- **Offline CI only:** `.github/workflows/preflight-and-ci.yml` runs deterministic offline CPU checks (including SHA-pinned actions, `bash -n`, `build_model_card --check`, and `helm lint`/`template`; no Hub network calls, no GPU, and no automated `pip-audit`/secret-scanning gate yet; see [`SECURITY.md`](SECURITY.md#known-security-gaps-v010--m5)).

---

## Contributing, Security & License

- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Code of Conduct:** See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- **Security Policy & Vulnerability Disclosure:** See [`SECURITY.md`](SECURITY.md) (private advisories at `https://github.com/salmanprottoy/babelgate/security/advisories/new`)
- **License:** Apache-2.0 — Copyright 2026 Salman Prottoy ([`LICENSE`](LICENSE))
