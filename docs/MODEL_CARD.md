# BabelGate Model Card (`Qwen/Qwen3-8B` — `en` / `fi` / `bn`)

> Generated deterministically by `python -m babelgate.reporting.build_model_card` from verified repository configuration and JSON artifacts. Do not hand-edit numeric cells.

## Frozen Comparator Contract

- **Contract version:** `1.0`
- **Base model:** `Qwen/Qwen3-8B`
- **Base revision SHA:** `b968826d9c46dd6066d109eabc6255188de91218`
- **Base tokenizer SHA:** `cd71f61a15a522601badb3dc960d800d9cb3766c`
- **Base `tokenizer.json` SHA-256:** `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
- **Comparator tokenizer:** `unsloth/gemma-3-4b-it`
- **Comparator revision SHA:** `bf46152c47f5dd20b896357cb51abc4c03b8ee8c`
- **Comparator `tokenizer.json` SHA-256:** `4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795`
- **Decoding:** `temperature=0.0`, `top_p=1.0`, `max_tokens=512`, `seed=42`
- **Sequence budgets:** `max_seq_len=2048`, `max_prompt_length=1024`, `max_completion_length=1024`
- **Release thresholds:** `max_language_drift_rate=0.02`, `max_english_regression_pp=-1.0`, `min_target_lang_gain_pp=2.0`
- **Active benchmarks (`lm-eval`):** `belebele_eng_Latn`, `belebele_fin_Latn`, `belebele_ben_Beng`, `global_mmlu_full_en`, `global_mmlu_full_bn`
- **Deferred benchmarks:** `flores_en_fi`, `flores_en_bn` (awaiting custom `lm-eval` task YAMLs)

## Tokenizer Fertility Audit (`en` / `fi` / `bn`)

**Evidence type:** `real_hf_tokenizer` | **Source dataset:** `facebook/belebele` | **Samples/language:** `{"bn": 200, "en": 200, "fi": 200}`

| Tokenizer | Revision | `tokenizer.json` SHA-256 | Lang | tok/word | Ratio vs EN | p50 | p95 | max | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3-8B` | `b968826d9c46` | `aeb13307a71a` | `en` | 1.2309 | 1.0 | 100.0 | 175.15 | 201 | `WARN` |
| `Qwen/Qwen3-8B` | `b968826d9c46` | `aeb13307a71a` | `fi` | 3.4567 | 2.8083 | 212.0 | 379.0 | 415 | `WARN` |
| `Qwen/Qwen3-8B` | `b968826d9c46` | `aeb13307a71a` | `bn` | 7.2807 | 5.9149 | 475.0 | 749.1 | 968 | `WARN` |
| `unsloth/gemma-3-4b-it` | `bf46152c47f5` | `4667f2089529` | `en` | 1.207 | 1.0 | 99.0 | 176.0 | 204 | `PASS` |
| `unsloth/gemma-3-4b-it` | `bf46152c47f5` | `4667f2089529` | `fi` | 2.8376 | 2.351 | 170.5 | 295.0 | 330 | `PASS` |
| `unsloth/gemma-3-4b-it` | `bf46152c47f5` | `4667f2089529` | `bn` | 1.7014 | 1.4097 | 114.0 | 186.1 | 219 | `PASS` |

## Gate 0 Preflight & Dataset Provenance

**Evidence type:** `real_hub` | **Status:** `PASS` | **Revisions pinned:** `True`

| Check | Measured Value |
|---|---|
| SFT rows by language | `{"bn": 150, "en": 150, "fi": 150}` |
| DPO rows by language | `{"bn": 150, "en": 150, "fi": 150}` |
| `prompt_mask_fraction` | `1.0` |
| `collapsed_pair_fraction` | `0.0` |
| `duplicates_removed` | `4` |
| `contaminated_rows` | `0` |
| Eval splits indexed (per-split sample) | `{"belebele_ben_Beng": 200, "belebele_eng_Latn": 200, "belebele_fin_Latn": 200, "global_mmlu_full_bn": 200, "global_mmlu_full_en": 200}` |

### Dataset Sources

| Repo ID | Revision SHA | Split | Rows Fetched | Notes |
|---|---|---|---|---|
| `CohereLabs/aya_dataset` | `f9ea04583f02` | `train` | `{"bn": 200, "en": 200, "fi": 200}` | Human-annotated multilingual instruction dataset (eng/fin/ben). |
| `trl-lib/ultrafeedback_binarized` | `47124cb5778f` | `train` | `{"en": 199}` | English preference pairs. |
| `Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered` | `78ab7005e673` | `train` | `{"fi": 200}` | Public DeepL-translated Finnish UltraFeedback preference pairs. |
| `nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1` | `c79b929d504f` | `train` | `{"bn": 200}` | Public translated Bangla UltraFeedback preference pairs. |
| `facebook/belebele` | `c8e56b6fb6e5` | `test` | `{"bn": 200, "en": 200, "fi": 200}` | Held-out reading comprehension split indexed for decontamination. |
| `CohereLabs/Global-MMLU` | `0e619dbeb342` | `test` | `{"bn": 200, "en": 200}` | Held-out MMLU split indexed for decontamination (no 'fi' config exists). |

### Unavailable / Deferred Hub Sources

- `gsarti/flores_101`: HF Datasets Server returned HTTP 501 (not indexed for REST pagination).
- `facebook/flores`: Gated repository (HTTP 401 without accepted terms / HF_TOKEN).
- `openlanguagedata/flores_plus`: Gated repository (HTTP 401 without accepted terms / HF_TOKEN).
- `CohereLabs/Global-MMLU (fi)`: No Finnish ('fi') config available in Global-MMLU; only 'en' and 'bn' indexed.

### Offline Smoke Preflight (`offline_fixture`)

- `m0_offline_preflight.json`: **status** `PASS`, `prompt_mask_fraction=1.0`, `collapsed_pair_fraction=0.0`, `contaminated_rows=0`, `revisions_pinned=True`.

## Gates 1–3 Status (GPU Execution)

| Gate | Artifact | Status | Details |
|---|---|---|---|
| Gate 1 (Smoke) | — | Pending GPU execution | Pending GPU execution |
| Gate 2 (Signal) | — | Pending GPU execution | Pending GPU execution |
| Gate 3 (Release) | — | Pending GPU execution | Pending GPU execution |

## Matched Accuracy & Language Drift (`Base` vs `SFT` vs `SFT+DPO`)

**Evidence type:** Pending GPU execution

| Variant | Evidence | `belebele_eng_Latn` | `belebele_fin_Latn` | `belebele_ben_Beng` | `global_mmlu_full_en` | `global_mmlu_full_bn` | Drift Rate | Status |
|---|---|---|---|---|---|---|---|---|
| `base` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| `sft` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| `dpo` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |

## vLLM + GuideLLM Serving Pareto

**Evidence type:** Pending GPU execution

| Serving Mode | GPU | Max Concurrency | TTFT p95 (ms) | ITL p95 (ms) | Throughput (tok/s) | Cost ($/1M tok) |
|---|---|---:|---:|---:|---:|---:|
| `bf16_merged` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| `awq` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |
| `dynamic_lora` | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution | Pending GPU execution |

## Governance & References

- Domain glossary: [`CONTEXT.md`](../CONTEXT.md)
- Security & supply-chain policy: [`SECURITY.md`](../SECURITY.md)
- [ADR-0001: Base Model Selection (`Qwen3-8B`)](adr/0001-base-model-selection-qwen3-8b.md)
- [ADR-0002: Weakest-Sufficient Post-Training Progression](adr/0002-weakest-sufficient-post-training-progression.md)
- [ADR-0003: vLLM Serving Mode Benchmark Matrix](adr/0003-vllm-serving-mode-benchmark-matrix.md)
- [ADR-0004: Standardized `lm-eval` and `GuideLLM` Harness](adr/0004-standardized-lm-eval-and-guidellm-harness.md)
