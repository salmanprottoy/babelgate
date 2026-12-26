# ADR-0002: Weakest-Sufficient Post-Training Progression (`Base -> SFT -> DPO`)

**Status:** Accepted

## Context

Jumping directly to online reinforcement learning (GRPO/RLVR) when curated preference datasets already exist adds complexity around verifier design, zero group reward variance, and response-length exploitation before a clean supervised fine-tuning baseline has even been verified.

## Considered Options

1. Start directly with GRPO reinforcement post-training on open multilingual tasks.
2. Enforce sequential progression: `Base -> QLoRA SFT -> DPO`, advancing to DPO only after SFT clears held-out signal checks and preference pairs pass truncation-integrity verification.

## Decision

Implement `Base -> SFT -> DPO` behind Gates 0–3. Reserve RLVR/GRPO as a future pluggable extension once deterministic multilingual verifiers are established.

## Consequences

- **Gained:** Clean causal attribution across `Base`, `+SFT`, and `+DPO`; predictable single-GPU runtime; reduced reward-hacking confounds.
- **Trade-off:** Online RL rollouts are deferred beyond v0.1.0.
