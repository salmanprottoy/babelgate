# BabelGate Domain Glossary

BabelGate is an evidence-gated multilingual post-training and serving evaluation discipline focused on English, Finnish, and Bangla language models. It enforces sequential quality gates, frozen evaluation baselines, and auditable artifact release records before any adapted checkpoint is promoted.

## Language

### Gating & Governance

**Comparator Contract**:
A frozen specification pinning the base model identity, tokenizer identity, decoding settings, target languages, evaluation benchmarks, and pass-fail thresholds before comparing post-training stages.
_Avoid_: Experiment sheet, benchmark config, eval preset

**Release Gate**:
A mandatory pass-fail checkpoint between pipeline stages that blocks downstream compute or publication until defined quality and integrity invariants are verified.
_Avoid_: Sanity check, soft warning, checklist item

**Preflight Gate**:
The initial offline gate confirming schema integrity, label masking accuracy, preference pair preservation, tokenizer fertility health, and zero evaluation leakage before allocating training compute.
_Avoid_: Data check, dry run, prep step

**Smoke Gate**:
A short, bounded training trial validating numerical stability, memory headroom, and clean adapter reload before launching a full adaptation run.
_Avoid_: Quick test, warm-up run, pilot job

**Signal Gate**:
A held-out evaluation gate verifying that an adaptation stage improves target-language quality without exceeding language drift or English regression limits before advancing.
_Avoid_: Spot check, interim eval, sanity score

**Controlled Release**:
The final promotion gate requiring a verified weight shard inventory, integrity digest manifest, and clean isolated load verification before a checkpoint is distributed.
_Avoid_: Ship step, publish button, final export

**Checkpoint Release Record**:
An immutable record capturing expected checkpoint components, cryptographic integrity digests, and load verification status for a candidate release.
_Avoid_: Release notes, upload log, build summary

### Tokenization, Data & Training Integrity

**Tokenizer Fertility**:
The average number of subword tokens required to encode one word in a given language, used to detect disproportionate fragmentation and truncation risk across scripts.
_Avoid_: Token ratio, compression score, word split rate

**Label Masking**:
Excluding prompt, system, and conversational framing tokens from the training loss objective so learning updates apply strictly to the target assistant response and termination boundary.
_Avoid_: Prompt hiding, target filtering, loss clipping

**Preference Pair**:
A shared prompt paired with one preferred response and one dispreferred response used to align model outputs toward desired quality and language behavior.
_Avoid_: Ranking tuple, feedback row, comparison item

**Effective-Pair Collapse**:
A silent failure in preference alignment where truncation or preprocessing renders the preferred and dispreferred token sequences indistinguishable or strips response content.
_Avoid_: Duplicate row, bad sample, loss flattening

**Response-Preserving Truncation**:
A sequence budgeting strategy that removes excess prompt context before trimming assistant responses so preference distinctions and completion endings remain intact.
_Avoid_: Right trimming, hard cutoff, naive clipping

**Decontamination**:
Systematic removal of training examples that duplicate or share substantial contiguous phrasing with held-out evaluation benchmarks to prevent inflated quality measurements.
_Avoid_: Deduplication, cleaning, filtering

### Evaluation & Serving Economics

**Language Drift**:
Responding in an unintended language rather than the language requested by the prompt, most commonly replying in English to Finnish or Bangla instructions.
_Avoid_: Accent error, translation miss, code-switch bug

**English Regression**:
A measurable drop in baseline English task accuracy introduced while adapting a model to additional target languages.
_Avoid_: Forgetting glitch, side effect, drift

**Serving Pareto Frontier**:
The set of non-dominated deployment trade-offs relating task accuracy, response latency, token throughput, and hardware serving cost under matched load sweeps.
_Avoid_: Speed chart, cost curve, benchmark table
