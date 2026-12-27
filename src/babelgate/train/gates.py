"""Experiment gate records and evaluators for Gate 1 (Smoke) and Gate 2 (Signal)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from babelgate.data.gate0_preflight import ComparatorContract
from babelgate.eval.scorecard import (
    ComparatorDigest,
    LMEvalScorecard,
    build_comparator_digest,
    verify_matched_comparator,
)

TrainingStage = Literal["sft", "dpo"]

SIGNAL_TASK_BY_LANGUAGE: dict[str, str] = {
    "en": "belebele_eng_Latn",
    "fi": "belebele_fin_Latn",
    "bn": "belebele_ben_Beng",
}


class Gate1SmokeReport(BaseModel):
    """Gate 1 smoke-run verification record (50-step single-GPU sanity check)."""

    model_config = ConfigDict(frozen=True)

    gate: Literal["smoke"] = "smoke"
    stage: TrainingStage
    contract_version: str
    base_revision_sha: str
    steps_completed: int
    grad_norm_finite: bool
    loss_finite: bool
    vram_utilization_pct: float
    adapter_reload_ok: bool
    dpo_margin_delta: float | None = None
    blocking_reasons: list[str]
    status: Literal["PASS", "FAIL"]


class Gate2SignalReport(BaseModel):
    """Gate 2 held-out signal comparison against the frozen matched baseline."""

    model_config = ConfigDict(frozen=True)

    gate: Literal["signal"] = "signal"
    stage: TrainingStage
    comparator_base: ComparatorDigest
    comparator_candidate: ComparatorDigest
    en_delta_pp: float
    fi_delta_pp: float
    bn_delta_pp: float
    language_drift_rate: float
    dpo_margin_mean: float | None = None
    blocking_reasons: list[str]
    status: Literal["PASS", "FAIL"]


def evaluate_gate1_smoke(
    *,
    stage: TrainingStage,
    contract: ComparatorContract,
    steps_completed: int,
    grad_norms: Sequence[float],
    losses: Sequence[float],
    vram_utilization_pct: float,
    adapter_reload_ok: bool,
    dpo_margin_delta: float | None = None,
    max_vram_pct: float = 85.0,
    min_steps: int = 50,
) -> Gate1SmokeReport:
    """Evaluate Gate 1 smoke invariants for an SFT or DPO training run."""
    blocking_reasons: list[str] = []

    if steps_completed < min_steps:
        blocking_reasons.append(
            f"Completed {steps_completed} smoke step(s); requires >= {min_steps}."
        )

    grad_norm_finite = bool(grad_norms) and all(math.isfinite(val) for val in grad_norms)
    if not grad_norm_finite:
        blocking_reasons.append("Gradient norms are empty or contain non-finite values.")

    loss_finite = bool(losses) and all(math.isfinite(val) for val in losses)
    if not loss_finite:
        blocking_reasons.append("Training losses are empty or contain non-finite values.")

    if not math.isfinite(vram_utilization_pct) or not (0.0 <= vram_utilization_pct < max_vram_pct):
        blocking_reasons.append(
            f"Peak VRAM utilization {vram_utilization_pct}% must be in [0.0, {max_vram_pct})."
        )

    if not adapter_reload_ok:
        blocking_reasons.append("Adapter save/reload probe failed.")

    if stage == "dpo" and (
        dpo_margin_delta is None
        or not math.isfinite(dpo_margin_delta)
        or dpo_margin_delta <= 0.0
    ):
        blocking_reasons.append(
            f"DPO smoke requires positive finite margin delta, got {dpo_margin_delta!r}."
        )

    status: Literal["PASS", "FAIL"] = "PASS" if not blocking_reasons else "FAIL"
    return Gate1SmokeReport(
        stage=stage,
        contract_version=contract.contract_version,
        base_revision_sha=contract.base_model.revision_sha,
        steps_completed=steps_completed,
        grad_norm_finite=grad_norm_finite,
        loss_finite=loss_finite,
        vram_utilization_pct=round(vram_utilization_pct, 2),
        adapter_reload_ok=adapter_reload_ok,
        dpo_margin_delta=dpo_margin_delta,
        blocking_reasons=blocking_reasons,
        status=status,
    )


def evaluate_gate2_signal(
    *,
    stage: TrainingStage,
    contract: ComparatorContract,
    base_scorecard: LMEvalScorecard,
    candidate_scorecard: LMEvalScorecard,
    language_drift_rate: float,
    dpo_margin_mean: float | None = None,
) -> Gate2SignalReport:
    """Evaluate Gate 2 held-out signal deltas against frozen release thresholds."""
    blocking_reasons: list[str] = []

    try:
        verify_matched_comparator([base_scorecard, candidate_scorecard])
    except ValueError as exc:
        blocking_reasons.append(str(exc))

    expected_digest = build_comparator_digest(contract)
    for label, card in (("base", base_scorecard), ("candidate", candidate_scorecard)):
        if card.comparator != expected_digest:
            blocking_reasons.append(
                f"{label} scorecard comparator does not match active comparator_contract.yaml."
            )

    deltas: dict[str, float] = {}
    for lang, task_name in SIGNAL_TASK_BY_LANGUAGE.items():
        base_val = base_scorecard.tasks.get(task_name)
        cand_val = candidate_scorecard.tasks.get(task_name)
        if base_val is None or cand_val is None:
            blocking_reasons.append(
                f"Missing required Gate 2 task {task_name!r} for language {lang!r}."
            )
            deltas[lang] = 0.0
        else:
            deltas[lang] = round((cand_val - base_val) * 100.0, 4)

    thresholds = contract.release_thresholds
    if deltas["en"] < thresholds.max_english_regression_pp:
        blocking_reasons.append(
            f"English delta {deltas['en']} pp violates floor "
            f"{thresholds.max_english_regression_pp} pp."
        )
    for target_lang in ("fi", "bn"):
        if deltas[target_lang] < thresholds.min_target_lang_gain_pp:
            blocking_reasons.append(
                f"{target_lang} delta {deltas[target_lang]} pp below minimum gain "
                f"{thresholds.min_target_lang_gain_pp} pp."
            )

    if not math.isfinite(language_drift_rate) or not (
        0.0 <= language_drift_rate <= thresholds.max_language_drift_rate
    ):
        blocking_reasons.append(
            f"Language drift rate {language_drift_rate} exceeds threshold "
            f"{thresholds.max_language_drift_rate}."
        )

    if stage == "dpo" and (
        dpo_margin_mean is None
        or not math.isfinite(dpo_margin_mean)
        or dpo_margin_mean <= 0.0
    ):
        blocking_reasons.append(
            f"DPO signal gate requires positive finite margin mean, got {dpo_margin_mean!r}."
        )

    status: Literal["PASS", "FAIL"] = "PASS" if not blocking_reasons else "FAIL"
    return Gate2SignalReport(
        stage=stage,
        comparator_base=base_scorecard.comparator,
        comparator_candidate=candidate_scorecard.comparator,
        en_delta_pp=deltas["en"],
        fi_delta_pp=deltas["fi"],
        bn_delta_pp=deltas["bn"],
        language_drift_rate=round(language_drift_rate, 6),
        dpo_margin_mean=dpo_margin_mean,
        blocking_reasons=blocking_reasons,
        status=status,
    )


def load_gate_report[M: BaseModel](path: Path, model_cls: type[M]) -> M:
    """Load and validate a serialized Pydantic gate report from JSON."""
    return model_cls.model_validate_json(path.read_text(encoding="utf-8"))


def write_gate_report(report: BaseModel, output_path: Path) -> Path:
    """Write a Pydantic gate report as formatted JSON and return ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path
