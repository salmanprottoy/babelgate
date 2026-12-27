"""Frozen comparator digests, lm-eval scorecards, and GuideLLM serving schemas."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from babelgate.data.gate0_preflight import ComparatorContract

EvidenceType = Literal["real_gpu", "mock_ci", "offline_fixture"]
VariantType = Literal["base", "sft", "dpo"]
ServingModeMetrics = Literal["bf16_merged", "awq", "fp8", "dynamic_lora"]


class ComparatorDigest(BaseModel):
    """Immutable subset of a ComparatorContract pinned across compared runs."""

    model_config = ConfigDict(frozen=True)

    contract_version: str
    base_model_repo_id: str
    base_revision_sha: str
    tokenizer_sha: str
    temperature: float
    top_p: float
    max_tokens: int
    seed: int


class LMEvalScorecard(BaseModel):
    """Structured accuracy and drift scorecard tied to a frozen comparator digest."""

    model_config = ConfigDict(frozen=True)

    evidence_type: EvidenceType
    variant: VariantType
    model_name: str
    comparator: ComparatorDigest
    tasks: dict[str, float]
    language_drift_rate: float
    overall_status: Literal["PASS", "FAIL"]


class GuideLLMSweepPoint(BaseModel):
    """Single concurrency measurement point from a GuideLLM serving sweep."""

    model_config = ConfigDict(frozen=True)

    concurrency: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    itl_p95_ms: float
    throughput_tok_s: float
    error_rate: float


class GuideLLMSweepResult(BaseModel):
    """Full serving latency/throughput/cost sweep for a single serving mode."""

    model_config = ConfigDict(frozen=True)

    evidence_type: EvidenceType
    serving_mode: ServingModeMetrics
    model_name: str
    gpu_type: str
    hourly_gpu_cost_usd: float | None = None
    points: list[GuideLLMSweepPoint]
    cost_per_1m_tokens_usd: float | None = None


def build_comparator_digest(contract: ComparatorContract) -> ComparatorDigest:
    """Extract the frozen comparator identity required for matched evaluations."""
    return ComparatorDigest(
        contract_version=contract.contract_version,
        base_model_repo_id=contract.base_model.repo_id,
        base_revision_sha=contract.base_model.revision_sha,
        tokenizer_sha=contract.base_model.tokenizer_sha,
        temperature=contract.decoding.temperature,
        top_p=contract.decoding.top_p,
        max_tokens=contract.decoding.max_tokens,
        seed=contract.decoding.seed,
    )


def verify_matched_comparator(scorecards: Sequence[LMEvalScorecard]) -> None:
    """Verify every scorecard shares the same evidence type, contract, model, and decoding."""
    if len(scorecards) < 2:
        return
    reference_card = scorecards[0]
    reference = reference_card.comparator
    matched_fields = (
        "contract_version",
        "base_model_repo_id",
        "base_revision_sha",
        "tokenizer_sha",
        "temperature",
        "top_p",
        "max_tokens",
        "seed",
    )
    for candidate in scorecards[1:]:
        if candidate.evidence_type != reference_card.evidence_type:
            raise ValueError(
                f"Evidence type mismatch between {reference_card.model_name!r} "
                f"({reference_card.evidence_type!r}) and {candidate.model_name!r} "
                f"({candidate.evidence_type!r})."
            )
        comp = candidate.comparator
        for field in matched_fields:
            ref_val = getattr(reference, field)
            cand_val = getattr(comp, field)
            if ref_val != cand_val:
                raise ValueError(
                    f"Comparator mismatch on '{field}' between {reference_card.model_name!r} "
                    f"({ref_val!r}) and {candidate.model_name!r} ({cand_val!r})."
                )


def compute_cost_per_1m_tokens(
    throughput_tok_s: float,
    hourly_gpu_cost_usd: float,
) -> float:
    """Compute USD cost per 1M generated tokens from sustained throughput and GPU rate."""
    if throughput_tok_s <= 0.0:
        raise ValueError(f"throughput_tok_s must be > 0, got {throughput_tok_s}")
    if hourly_gpu_cost_usd < 0.0:
        raise ValueError(f"hourly_gpu_cost_usd must be >= 0, got {hourly_gpu_cost_usd}")
    tokens_per_hour = throughput_tok_s * 3600.0
    cost = (hourly_gpu_cost_usd / tokens_per_hour) * 1_000_000.0
    return round(cost, 4)
