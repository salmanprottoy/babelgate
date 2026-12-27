"""Unit tests for comparator digests, lm-eval scorecards, and GuideLLM cost math."""

from __future__ import annotations

from pathlib import Path

import pytest

from babelgate.data.gate0_preflight import load_comparator_contract
from babelgate.eval.scorecard import (
    GuideLLMSweepPoint,
    GuideLLMSweepResult,
    LMEvalScorecard,
    build_comparator_digest,
    compute_cost_per_1m_tokens,
    verify_matched_comparator,
)


def test_build_comparator_digest_and_matched_verification(
    comparator_contract_path: Path,
) -> None:
    contract = load_comparator_contract(comparator_contract_path)
    digest = build_comparator_digest(contract)

    assert digest.contract_version == contract.contract_version
    assert digest.base_model_repo_id == contract.base_model.repo_id
    assert digest.base_revision_sha == contract.base_model.revision_sha
    assert digest.tokenizer_sha == contract.base_model.tokenizer_sha
    assert digest.temperature == contract.decoding.temperature
    assert digest.top_p == contract.decoding.top_p
    assert digest.max_tokens == contract.decoding.max_tokens
    assert digest.seed == contract.decoding.seed

    base_card = LMEvalScorecard(
        evidence_type="offline_fixture",
        variant="base",
        model_name="base-model",
        comparator=digest,
        tasks={"belebele_eng_Latn": 0.8},
        language_drift_rate=0.01,
        overall_status="PASS",
    )
    sft_card = base_card.model_copy(update={"variant": "sft", "model_name": "sft-model"})

    # Single scorecard and matching pair both pass.
    verify_matched_comparator([base_card])
    verify_matched_comparator([base_card, sft_card])

    # Any drift across the 8 matched comparator fields raises ValueError.
    mismatches = {
        "contract_version": "2.0",
        "base_model_repo_id": "other/model",
        "base_revision_sha": "0" * 40,
        "tokenizer_sha": "1" * 40,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 256,
        "seed": 99,
    }
    for field, bad_value in mismatches.items():
        bad_card = sft_card.model_copy(
            update={"comparator": digest.model_copy(update={field: bad_value})}
        )
        with pytest.raises(ValueError, match=field):
            verify_matched_comparator([base_card, bad_card])

    # Mixing evidence types (e.g., offline_fixture vs real_gpu) raises ValueError.
    mixed_evidence = sft_card.model_copy(update={"evidence_type": "real_gpu"})
    with pytest.raises(ValueError, match="Evidence type mismatch"):
        verify_matched_comparator([base_card, mixed_evidence])


def test_compute_cost_per_1m_tokens_and_sweep_models() -> None:
    # 1000 tok/s = 3,600,000 tok/hr; at $1.80/hr -> $0.50 per 1M tokens.
    assert compute_cost_per_1m_tokens(1000.0, 1.8) == 0.5
    assert compute_cost_per_1m_tokens(500.0, 0.0) == 0.0

    with pytest.raises(ValueError, match="throughput_tok_s"):
        compute_cost_per_1m_tokens(0.0, 1.0)
    with pytest.raises(ValueError, match="throughput_tok_s"):
        compute_cost_per_1m_tokens(-10.0, 1.0)
    with pytest.raises(ValueError, match="hourly_gpu_cost_usd"):
        compute_cost_per_1m_tokens(100.0, -0.5)

    point = GuideLLMSweepPoint(
        concurrency=16,
        ttft_p50_ms=120.0,
        ttft_p95_ms=280.0,
        itl_p95_ms=24.0,
        throughput_tok_s=1000.0,
        error_rate=0.0,
    )
    result = GuideLLMSweepResult(
        evidence_type="offline_fixture",
        serving_mode="bf16_merged",
        model_name="Qwen/Qwen3-8B",
        gpu_type="L4-24GB",
        hourly_gpu_cost_usd=1.8,
        points=[point],
        cost_per_1m_tokens_usd=compute_cost_per_1m_tokens(1000.0, 1.8),
    )
    assert result.cost_per_1m_tokens_usd == 0.5
    assert result.points[0].concurrency == 16

    unset_cost = GuideLLMSweepResult(
        evidence_type="real_gpu",
        serving_mode="fp8",
        model_name="Qwen/Qwen3-8B",
        gpu_type="NVIDIA L4 (23034 MiB)",
        hourly_gpu_cost_usd=None,
        points=[point],
        cost_per_1m_tokens_usd=None,
    )
    assert unset_cost.hourly_gpu_cost_usd is None
    assert unset_cost.cost_per_1m_tokens_usd is None
