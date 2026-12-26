# ADR-0004: Standardized `lm-evaluation-harness` and `GuideLLM` Harness

**Status:** Accepted

## Context

Ad-hoc prompt-loop evaluation scripts make cross-repository comparison impossible and often mask English capability degradation (catastrophic forgetting) or live serving bottlenecks.

## Considered Options

1. Custom Python prompt-loop scoring scripts only.
2. Official `lm-eval[vllm]` against the live `vLLM` endpoint, paired with `GuideLLM` load sweeps and a deterministic script/language-drift classifier.

## Decision

Standardize all quality and serving claims on `lm-eval[vllm]` and `GuideLLM` under a frozen decoding contract (`temperature=0.0`, pinned `max_tokens`), complemented by deterministic language-drift classification across `en`, `fi`, and `bn`.

## Consequences

- **Gained:** Reproducible, community-comparable benchmarks anchored directly to live serving behavior.
- **Trade-off:** Full evaluation suites take longer to execute; mitigated by fast 200-sample Signal Gate checks at Gate 2 and full suites at Gate 3.
