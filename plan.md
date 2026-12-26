# BabelGate (`babelgate`): Evidence-Gated Multilingual LLM Post-Training & vLLM Benchmark Harness

> **License:** Apache-2.0 | **Status:** Architecture & v0.1.0 Implementation Blueprint  
> **Core Stack:** Python 3.12, PyTorch 2.5+, `Unsloth`, Hugging Face `TRL` (`SFTTrainer`, `DPOTrainer`), `vLLM` (OpenAI-compatible serving + Prometheus `/metrics`), `lm-evaluation-harness` (`lm-eval[vllm]`), `GuideLLM`, Kubernetes GPU Helm Chart, MLflow

---

## 1. Overview, Problem Statement & Open-Source Vision

**BabelGate** is an Apache-2.0 open-source **post-training release-gating and multilingual serving benchmark harness**. Focusing initially on **English (`en`), Finnish (`fi`), and Bangla (`bn`)**, it solves the gap between ad-hoc fine-tuning notebooks and reproducible, production-safe open-weight model releases.

### Why BabelGate Exists
Open-source LLM fine-tuning repositories commonly ship notebooks with three critical engineering flaws:
1. **Unverified training signals:** Falling cross-entropy loss gets mistaken for quality improvements even when prompt tokens leak into loss (`label != -100`) or long non-English prompts cause DPO chosen/rejected truncation collapse.
2. **Multilingual drift & English regression:** Aligning a model on non-English instructions frequently triggers language drift (replying in English when asked in Finnish or Bangla) or degrades baseline English reasoning without standardized multi-script detection.
3. **Missing serving economics:** Checkpoint repos rarely pair standardized accuracy benchmarks (`lm-evaluation-harness`) with real GPU serving throughput, Time-to-First-Token (TTFT), Inter-Token Latency (ITL), and $/1M-token saturation profiles (`GuideLLM` on `vLLM`).

### Design Principles & Non-Goals
- **Evidence-gated progression:** Strictly enforce `Preflight (Gate 0) -> Smoke (Gate 1) -> Held-Out Signal (Gate 2) -> Release Hash Manifest + Load Probe (Gate 3)`. Never scale or publish a checkpoint without passing all prior gates.
- **Frozen comparators:** Lock model revision SHA, tokenizer digest, decoding parameters, and evaluator version before comparing `Base` vs `SFT` vs `DPO`.
- **Explicit Non-Goals:** BabelGate does not train base foundation models from scratch or include opaque proprietary judge ensembles; all v0.1.0 datasets, evals, and harnesses use public open-weight models and open benchmarks.

---

## 2. System Architecture

BabelGate implements an **evidence-gated post-training pipeline**: no scale-up without verified learning signal, no hyperparameter retry without failure classification, and no checkpoint promotion without a SHA-256 manifest and clean-load probe.

### End-to-End Post-Training, Gating & Serving Pipeline

```mermaid
flowchart LR
    Data["Open Multilingual Corpora (en / fi / bn SFT & DPO Pairs)"] --> Gate0["Gate 0: Preflight Contract (Schema, Decontam, -100 Label Mask, DPO Pair Collapse)"]
    Gate0 -->|FAIL| FixData["Fix Data / Response-Preserving Truncation"]
    Gate0 -->|PASS| Gate1["Gate 1: 50-Step Smoke Run (Grad Norm, VRAM, Reload Probe)"]
    Gate1 -->|PASS| SFT["Stage 1: QLoRA SFT (TRL SFTTrainer + Unsloth)"]
    SFT --> Gate2A["Gate 2A: Signal Eval (Held-out Belebele / Drift < 2% vs Base)"]
    Gate2A -->|PASS| DPO["Stage 2: DPO Alignment (TRL DPOTrainer)"]
    DPO --> Gate2B["Gate 2B: Held-out DPO Margin & Zero EN Regression Check"]
    Gate2B -->|PASS| Gate3["Gate 3: Checkpoint Release Record (Shards, SHA-256 Manifest, Clean-Load Probe)"]
    Gate3 -->|PASS| vLLM["vLLM Serving Engine (16-bit Merged vs AWQ/FP8 vs Dynamic LoRA)"]
    vLLM --> LMEval["lm-evaluation-harness (Belebele, Global-MMLU, FLORES+)"]
    vLLM --> Guide["GuideLLM Sweep (TTFT, ITL, Tokens/s, Cost/1M Tokens)"]
    vLLM -.->|"/metrics"| Prom["Prometheus + Grafana GPU Dashboard"]
```

### Freeze-Before-Compare Evaluation Flow

```mermaid
sequenceDiagram
    autonumber
    participant C as "Frozen Comparator Contract (YAML)"
    participant P as "Preflight & Tokenizer Audit"
    participant T as "Unsloth + TRL Trainer"
    participant R as "Release Gate & Hash Manifest"
    participant V as "vLLM OpenAI Server"
    participant E as "lm-eval & GuideLLM"

    C->>P: "Pin base digest, tokenizer revision, seed, max_seq_len"
    P-->>C: "Fertility stats (tok/word en/fi/bn) + 0 contaminated rows"
    C->>T: "Run matched Base -> SFT -> DPO under fixed budget"
    T-->>R: "Emit candidate checkpoint shards + config + tokenizer"
    R->>R: "Verify shard inventory, compute SHA-256 manifest, run clean-load probe"
    R-->>V: "Promote verified merged_16bit & LoRA artifacts"
    V->>E: "Expose /v1/completions + /v1/chat/completions + /metrics"
    E-->>C: "Write immutable JSON scorecard & TTFT/ITL Pareto curves"
```

---

## 3. Architecture Decision Records (ADRs)

### ADR-001: Base Model Selection — `Qwen3-8B` vs. `Gemma-3-4B/12B`
- **Status:** Accepted (with `Gemma-3-4B-it` retained as a low-VRAM tokenizer comparator)
- **Context:** English-centric tokenizers fragment agglutinative Finnish words and multi-byte Bangla scripts into excessive subword tokens, wasting context budget and causing DPO sequence-truncation bugs.
- **Options Considered:**
  1. `Llama-3.1-8B-Instruct` (strong English and Western European support, higher token fertility overhead on Bangla script).
  2. `Qwen3-8B` (119-language pretraining, strong reasoning/non-thinking dual mode) paired with a `Gemma-3` (262K SentencePiece vocabulary) tokenizer fertility benchmark.
- **Decision:** Target `Qwen3-8B` (non-thinking mode for direct instruction latency parity) as the primary SFT -> DPO model, preceded by an automated `tokens/word` fertility audit comparing `Qwen3` vs `Gemma-3` across `en`, `fi`, and `bn`.
- **Consequences / Trade-offs:**
  - *Gained:* Strong multilingual base performance that fits cleanly in 4-bit QLoRA on a single 16GB–24GB GPU (L4 / A100).
  - *Given up:* Running full DPO across multiple base families doubles compute usage; offset by keeping `Gemma-3` as a Stage 0/Base comparator unless multi-GPU budget is configured.

### ADR-002: Weakest-Sufficient-Method Progression (`Base -> SFT -> DPO`) vs. Direct GRPO
- **Status:** Accepted
- **Context:** Applying GRPO/RLVR when preference datasets already exist adds complexity around verifier design, zero group reward variance, and response-length exploitation before a clean SFT baseline is even validated.
- **Options Considered:**
  1. Jump directly to GRPO reinforcement post-training on open multilingual tasks.
  2. Enforce sequential progression: `Base -> QLoRA SFT -> DPO`, promoting to DPO only after SFT demonstrates held-out gain and DPO preference pairs pass truncation integrity checks.
- **Decision:** Implement `Base -> SFT -> DPO` behind Gates 0–3, keeping RLVR/GRPO as a future pluggable extension once deterministic multilingual verifiers are added.
- **Consequences / Trade-offs:**
  - *Gained:* Clean causal attribution (`Base` vs `+SFT` vs `+DPO`), predictable single-GPU runtime, and elimination of reward-hacking confounds.
  - *Given up:* Does not exercise online RL rollouts in v0.1.0.

### ADR-003: `vLLM` Serving Modes — Merged 16-bit vs. Dynamic Multi-LoRA (`--enable-lora`) vs. AWQ/FP8
- **Status:** Accepted
- **Context:** Serving multilingual adaptations presents a real systems trade-off between merged single-model throughput and dynamic per-language LoRA adapter routing.
- **Options Considered:**
  1. Benchmark merged 16-bit weights exclusively.
  2. Benchmark three serving configurations on identical GPU hardware using `GuideLLM`: (a) Merged `bf16`, (b) Quantized `AWQ`/`FP8`, and (c) Base + Dynamic LoRA (`--enable-lora`) adapters.
- **Decision:** Benchmark all three serving modes under identical concurrency sweeps to publish an empirical **Accuracy vs. TTFT vs. Cost/1M-Tokens Pareto table**.
- **Consequences / Trade-offs:**
  - *Gained:* Concrete systems numbers clarifying when dynamic LoRA or quantization is safe under production latency SLOs.
  - *Given up:* Adds ~30 minutes of extra GPU benchmarking during Stage 5.

### ADR-004: Standardized `lm-evaluation-harness` + `GuideLLM` vs. Ad-Hoc Python Eval Loops
- **Status:** Accepted
- **Context:** Bespoke evaluation scripts make cross-repo comparison impossible and often mask English capability degradation ("catastrophic forgetting").
- **Options Considered:**
  1. Custom prompt-loop scoring scripts only.
  2. Official `lm-eval[vllm]` against the live `vLLM` endpoint + `GuideLLM` load sweeps + a deterministic script/language-drift classifier.
- **Decision:** Standardize all quality and load claims on `lm-eval[vllm]` and `GuideLLM` under a frozen decoding contract (`temperature=0.0`, pinned `max_tokens`).
- **Consequences / Trade-offs:**
  - *Gained:* Reproducible, community-comparable evaluation results tied directly to live serving behavior.
  - *Given up:* Longer full-suite runtime; mitigated by fast 200-sample Signal checks at Gate 2 and full benchmark runs at Gate 3.

---

## 4. Tech Stack & Local-First (€0) Development Strategy

| Component | Production / GPU Stack | Why Chosen | Free Local macOS Workflow (€0) |
|---|---|---|---|
| **Training Framework** | PyTorch 2.5+, `Unsloth`, `TRL`, `PEFT`, `bitsandbytes` | Memory-efficient QLoRA/DPO with implicit reference model handling | Author & unit-test data prep, `-100` label masking, and decontam on Mac CPU/MPS (€0) |
| **Experiment Tracking** | MLflow | Tracks frozen comparator hash, hyperparameters, DPO margins, and JSON artifacts | Local MLflow UI (`mlflow ui`) in venv/Docker |
| **Inference Engine** | `vLLM` (CUDA OpenAI-compatible server) | PagedAttention, continuous batching, `--enable-lora`, Prometheus `/metrics` | Mock OpenAI server for CI; execute real GPU sweeps on Google Colab Pro (L4/A100) or spot L4/A100 (`~€5–€15` total) |
| **Accuracy Eval** | `lm-evaluation-harness` (`lm-eval[vllm]`) | Standardized `Belebele`, `Global-MMLU`, `BnMMLU`, `FLORES+` tasks | Verified locally against mock/Ollama OpenAI endpoint prior to GPU runs |
| **Load Benchmark** | `guidellm` (`guidellm[recommended]`) | Built for vLLM concurrency profiling (TTFT, ITL, throughput, saturation knee) | Verified locally with short dry sweeps |
| **Orchestration** | Docker + Kubernetes Helm Chart (`infra/helm/babelgate-vllm/`) | GPU scheduling (`nvidia.com/gpu`), probes, HPA, and Prometheus `ServiceMonitor` | Manifests verified offline via `helm lint` and `kubeconform` |

---

## 5. Target Repository & Directory Layout

```text
babelgate/
├── LICENSE                         # Apache-2.0
├── CONTRIBUTING.md                 # Gate contract rules & hardware reproducibility guide
├── SECURITY.md                     # Model artifact integrity & disclosure policy
├── .github/workflows/
│   └── preflight-and-ci.yml        # Runs CPU unit tests, masking audit, decontam tests, helm lint
├── configs/
│   ├── comparator_contract.yaml    # Frozen base digest, tokenizer rev, decoding seed & thresholds
│   ├── sft_qwen3_8b.yaml           # QLoRA SFT config (r=16, alpha=16, bf16, response-only mask)
│   └── dpo_qwen3_8b.yaml           # DPO config (beta=0.1, response-preserving truncation)
├── src/
│   ├── data/
│   │   ├── curate_datasets.py      # Download & normalize open en/fi/bn SFT + DPO splits
│   │   ├── decontamination.py      # Exact + 13-gram overlap removal vs Belebele/MMLU/FLORES+
│   │   ├── tokenizer_fertility.py  # Measure tokens/word & truncation risk for en, fi, bn
│   │   └── gate0_preflight.py      # Verifies -100 prompt mask & DPO non-collapse after truncation
│   ├── train/
│   │   ├── run_sft.py              # Unsloth + TRL SFTTrainer with smoke & signal hooks
│   │   ├── run_dpo.py              # Unsloth + TRL DPOTrainer with collapsed-pair guard
│   │   └── release_gate.py         # Generates Checkpoint Release Record + SHA-256 manifest + load probe
│   ├── eval/
│   │   ├── run_lm_eval.sh          # Fixed lm-eval[vllm] wrapper across en/fi/bn tasks
│   │   ├── language_drift.py       # Measures wrong-language reply rate & refusal rate
│   │   └── run_guidellm_sweep.sh   # Sweeps concurrency 1..64, logs TTFT/ITL/tok-s/cost
│   └── reporting/
│       └── build_model_card.py     # Renders model card Markdown solely from verified artifact JSONs
├── infra/
│   ├── docker/Dockerfile.vllm      # Pinned vLLM runtime image
│   └── helm/babelgate-vllm/        # GPU Deployment, tolerations, Service, ServiceMonitor, HPA
├── artifacts/
│   ├── gate_records/               # Saved Gate 0–3 Experiment Gate Records & Release Manifests
│   └── benchmarks/                 # Immutable JSON outputs from lm-eval & GuideLLM
├── tests/
│   ├── test_label_masking.py       # Guarantees prompt/system tokens equal -100 in SFT batches
│   ├── test_dpo_truncation.py      # Guarantees chosen != rejected token sequences post-truncation
│   └── test_decontamination.py     # Verifies zero benchmark leakage into train splits
└── README.md
```

---

## 6. Core Technical Contracts

### 6.1 Frozen Comparator Contract (`configs/comparator_contract.yaml`)

```yaml
contract_version: "1.0"
base_model:
  repo_id: "Qwen/Qwen3-8B"
  revision_sha: "<PIN_EXACT_HF_COMMIT_SHA>"
  tokenizer_sha: "<PIN_EXACT_TOKENIZER_SHA>"
decoding:
  temperature: 0.0
  top_p: 1.0
  max_tokens: 512
  seed: 42
languages: ["en", "fi", "bn"]
benchmarks:
  - "belebele_eng_Latn"
  - "belebele_fin_Latn"
  - "belebele_ben_Beng"
  - "global_mmlu_full_en"
  - "global_mmlu_full_bn"
  - "flores_en_fi"
  - "flores_en_bn"
release_thresholds:
  max_language_drift_rate: 0.02
  max_english_regression_pp: -1.0
  min_target_lang_gain_pp: 2.0
```

### 6.2 Gate 0–3 Mandatory Pipeline Invariants

1. **Gate 0 — Preflight (CPU, €0):**
   - **Label-Mask Audit (`tests/test_label_masking.py`):** Tokenize sample SFT batch via chat template and assert **100% of system and user prompt tokens carry `label == -100`**, ensuring cross-entropy loss trains strictly on assistant completion + EOS tokens.
   - **DPO Pair Collapse Guard (`tests/test_dpo_truncation.py`):** Tokenize `chosen` and `rejected` with **response-preserving truncation** (trim prompt context before assistant output). Fail Gate 0 if `collapsed_pair_fraction > 0%`.
   - **Train/Eval Decontamination:** Remove any sample sharing an exact hash or 13-gram overlap with held-out `Belebele`, `Global-MMLU`, `BnMMLU`, or `FLORES+` evaluation splits.
2. **Gate 1 — Smoke (50 steps, 1 GPU):**
   - Validate finite gradient norms, VRAM utilization `< 85%`, positive DPO margin trajectory, and clean adapter save/reload.
3. **Gate 2 — Signal (Held-out validation slice):**
   - Verify `Base -> SFT -> DPO` improves held-out `fi`/`bn` scores with `en` delta `>= -1.0 pp` and wrong-language drift `< 2%`.
4. **Gate 3 — Controlled Release (`Checkpoint Release Record`):**
   - Emit `artifacts/gate_records/checkpoint_release_<run_id>.json` recording expected shards (`model-0000*.safetensors`, `model.safetensors.index.json`, `config.json`, `tokenizer.json`), rank-local save verification, full **SHA-256 hash manifest**, and clean subprocess load-probe exit status prior to publishing.

---

## 7. Reliability, Observability, SLOs & Security

### Inference Serving Observability (`vLLM` + Prometheus)
- Scrape `vLLM` `/metrics` (`vllm:time_to_first_token_seconds`, `vllm:time_per_output_token_seconds`, `vllm:gpu_cache_usage_perc`, `vllm:num_requests_waiting`) into Prometheus + Grafana.
- Structured JSON inference logs track request ID, active adapter (`base`, `sft`, `dpo`), input/output token counts, and error codes without storing raw user payloads by default.

### Serving SLOs

```yaml
service: babelgate-vllm
slos:
  - name: inference-availability
    sli: count(status < 500) / count(total_requests)
    target: 99.9%
  - name: ttft-latency
    sli: histogram_quantile(0.95, vllm:time_to_first_token_seconds_bucket)
    target: "< 400ms at concurrency <= 16"
  - name: inter-token-latency
    sli: histogram_quantile(0.95, vllm:time_per_output_token_seconds_bucket)
    target: "< 35ms/tok (> 28 tok/s per stream)"
  - name: language-consistency
    sli: "Matching response script/language on held-out fi & bn prompts"
    target: ">= 98%"
```

### Failure-Mode Matrix

| Failure Mode | Detection Signal | Diagnosis & Recovery Action |
|---|---|---|
| **SFT Loss Drops, Eval Flat** | `train_loss` drops while `fi`/`bn` eval stays flat | Run `gate0_preflight.py`; verify chat template boundaries and confirm system/user tokens are masked (`-100`). |
| **DPO Preference Collapse** | Finite DPO loss with ~50% preference accuracy | Inspect `collapsed_pair_fraction`; enforce response-preserving truncation so long Finnish/Bangla prompts do not truncate completion pairs to identical suffixes. |
| **Tokenizer Fertility Blowup** | Non-English sequences exceed 3x English token count | Run `tokenizer_fertility.py`; adjust `max_prompt_length` / `max_length` or select `Gemma-3` 262K tokenizer comparator. |
| **Incomplete / Corrupt Checkpoint** | `vLLM` crash or degenerate decoding on load | Blocked at Gate 3 by shard inventory, SHA-256 manifest validation, and automated subprocess clean-load probe. |
| **KV-Cache Saturation under Load** | `vllm:gpu_cache_usage_perc > 0.95` & queue wait spike | Trigger HPA on `num_requests_waiting` and apply concurrency admission limits derived from the `GuideLLM` saturation knee. |

---

## 8. Infrastructure (Docker + K8s GPU Helm) & CI

- **CPU CI (`.github/workflows/preflight-and-ci.yml`):**
  - Runs `pytest tests/` (`test_label_masking.py`, `test_dpo_truncation.py`, `test_decontamination.py`), `ruff`, `mypy`, `build_model_card.py` schema checks, and `helm lint infra/helm/babelgate-vllm`.
- **Kubernetes GPU Helm Chart (`infra/helm/babelgate-vllm/`):**
  - Requests `nvidia.com/gpu: 1`, configures `readinessProbe` on `GET /health` (`initialDelaySeconds: 90` for weight loading), `livenessProbe`, `PodDisruptionBudget`, `ServiceMonitor` for vLLM metrics, and GPU `nodeSelector` + `tolerations`.

---

## 9. Step-by-Step Implementation Roadmap (Milestones M0–M5)

- **Milestone M0 — Contracts, Fertility Audit & Preflight Guards (Days 1–3, Local CPU):**
  - Pin base model + tokenizer revisions in `comparator_contract.yaml`; build `tokenizer_fertility.py` (`en`/`fi`/`bn`), `decontamination.py`, and `gate0_preflight.py`.
  - *Verify:* `pytest tests/` passes 100% (`-100` label masking, response-preserving truncation, zero decontamination leakage).
- **Milestone M1 — Dataset Curation & Gate 0 Execution (Days 4–5, Local CPU):**
  - Normalize balanced `en`/`fi`/`bn` open SFT & DPO datasets, run decontamination + Gate 0 preflight, emit `gate0_report.json`.
  - *Verify:* `collapsed_pair_fraction == 0.0` and `contaminated_rows == 0`.
- **Milestone M2 — Base Model Evaluation Baseline (Days 6–7, GPU Session #1):**
  - Launch `vLLM` serving frozen `Qwen3-8B` (and optional `Gemma-3` baseline); run `lm-eval[vllm]` + `language_drift.py` + `GuideLLM` baseline sweep.
  - *Verify:* Baseline scorecards committed to `artifacts/benchmarks/base_*.json`.
- **Milestone M3 — Smoke (Gate 1) + QLoRA SFT + Signal (Gate 2) (Days 8–10, GPU Session #2):**
  - Execute 50-step smoke gate -> full QLoRA SFT -> run Gate 2 held-out validation + `lm-eval` vs matched base.
  - *Verify:* Positive target-language delta with zero English regression prior to starting DPO.
- **Milestone M4 — DPO Alignment + Gate 3 Checkpoint Release (Days 11–12, GPU Session #3):**
  - Run `TRL DPOTrainer` from verified SFT adapter -> export merged 16-bit & AWQ/FP8 weights -> execute `release_gate.py` emitting SHA-256 manifest + clean-load probe pass.
  - *Verify:* `checkpoint_release_*.json` status `PASS`; zero missing shards.
- **Milestone M5 — Full `lm-eval` & `GuideLLM` Serving Benchmark + Helm Lint (Days 13–14):**
  - Benchmark `merged_16bit`, `AWQ`, and `--enable-lora` under identical `GuideLLM` sweeps + run `build_model_card.py` and `helm lint` / `kubeconform`.
  - *Verify:* Auto-generated benchmark tables match saved JSON artifacts verbatim.

---

## 10. Open-Source Release & Benchmark Verification Checklist

Publish only metrics directly observed and archived in `/artifacts/` before tagging `v0.1.0`:
- [ ] **Community Files:** `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `SECURITY.md`, reproducible YAML configs, and automated GitHub Actions preflight suite.
- [ ] **Tokenizer Fertility Table (`en` / `fi` / `bn`):** Measured tokens-per-word and sequence-length percentiles across `Qwen3` vs `Gemma-3` tokenizers.
- [ ] **Matched Quality Table (`Base` vs `SFT` vs `SFT+DPO`):** Measured `lm-eval` accuracy across `Belebele (en/fi/bn)`, `Global-MMLU (en/bn)`, `FLORES+`, plus measured language-drift rate (%).
- [ ] **Serving Pareto Table (`vLLM` + `GuideLLM`):** Measured p50/p95 TTFT, ITL (ms/tok), max throughput (tok/s at SLO), and $/1M-token hardware cost across `bf16 merged`, `AWQ`, and `Dynamic LoRA`.
- [ ] **Release Integrity Artifacts:** Committed `gate0_report.json` and `checkpoint_release_*.json` SHA-256 manifests.
