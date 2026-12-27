"""Unit tests for Gate 1 (Smoke), Gate 2 (Signal), run_sft, and run_dpo."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from babelgate.data.gate0_preflight import Gate0Report, load_comparator_contract
from babelgate.eval.scorecard import LMEvalScorecard, build_comparator_digest
from babelgate.train.gates import (
    Gate1SmokeReport,
    Gate2SignalReport,
    evaluate_gate1_smoke,
    evaluate_gate2_signal,
    load_gate_report,
    write_gate_report,
)
from babelgate.train.run_dpo import (
    build_dpo_run_plan,
    load_dpo_config,
    validate_dpo_prerequisites,
)
from babelgate.train.run_sft import (
    build_sft_run_plan,
    load_sft_config,
    validate_sft_prerequisites,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_clean_gate0() -> Gate0Report:
    return load_gate_report(
        REPO_ROOT / "artifacts" / "gate_records" / "gate0_report.json",
        Gate0Report,
    )


def test_evaluate_gate1_smoke_sft_and_dpo(comparator_contract_path: Path) -> None:
    contract = load_comparator_contract(comparator_contract_path)

    sft_pass = evaluate_gate1_smoke(
        stage="sft",
        contract=contract,
        steps_completed=50,
        grad_norms=[0.5, 0.4, 0.3],
        losses=[2.1, 1.9, 1.7],
        vram_utilization_pct=72.5,
        adapter_reload_ok=True,
    )
    assert sft_pass.status == "PASS"
    assert sft_pass.grad_norm_finite is True
    assert sft_pass.loss_finite is True

    # Multiple failure conditions block promotion.
    sft_fail = evaluate_gate1_smoke(
        stage="sft",
        contract=contract,
        steps_completed=10,
        grad_norms=[0.5, math.nan],
        losses=[1.5, math.inf],
        vram_utilization_pct=90.0,
        adapter_reload_ok=False,
    )
    assert sft_fail.status == "FAIL"
    assert len(sft_fail.blocking_reasons) == 5

    # DPO requires positive finite margin delta.
    dpo_missing_margin = evaluate_gate1_smoke(
        stage="dpo",
        contract=contract,
        steps_completed=50,
        grad_norms=[0.3],
        losses=[0.69],
        vram_utilization_pct=65.0,
        adapter_reload_ok=True,
        dpo_margin_delta=0.0,
    )
    assert dpo_missing_margin.status == "FAIL"
    assert any("margin" in r.lower() for r in dpo_missing_margin.blocking_reasons)

    dpo_pass = evaluate_gate1_smoke(
        stage="dpo",
        contract=contract,
        steps_completed=50,
        grad_norms=[0.3],
        losses=[0.55],
        vram_utilization_pct=65.0,
        adapter_reload_ok=True,
        dpo_margin_delta=0.25,
    )
    assert dpo_pass.status == "PASS"


def test_evaluate_gate2_signal_pass_fail_and_persistence(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    contract = load_comparator_contract(comparator_contract_path)
    digest = build_comparator_digest(contract)

    base_card = LMEvalScorecard(
        evidence_type="offline_fixture",
        variant="base",
        model_name="qwen3-8b-base",
        comparator=digest,
        tasks={
            "belebele_eng_Latn": 0.80,
            "belebele_fin_Latn": 0.60,
            "belebele_ben_Beng": 0.50,
        },
        language_drift_rate=0.01,
        overall_status="PASS",
    )
    good_sft = base_card.model_copy(
        update={
            "variant": "sft",
            "model_name": "qwen3-8b-sft",
            "tasks": {
                "belebele_eng_Latn": 0.795,  # -0.5 pp (>= -1.0 pp)
                "belebele_fin_Latn": 0.63,  # +3.0 pp (>= +2.0 pp)
                "belebele_ben_Beng": 0.54,  # +4.0 pp (>= +2.0 pp)
            },
        }
    )

    sft_signal = evaluate_gate2_signal(
        stage="sft",
        contract=contract,
        base_scorecard=base_card,
        candidate_scorecard=good_sft,
        language_drift_rate=0.015,
    )
    assert sft_signal.status == "PASS"
    assert sft_signal.en_delta_pp == -0.5
    assert sft_signal.fi_delta_pp == 3.0
    assert sft_signal.bn_delta_pp == 4.0

    saved_path = write_gate_report(sft_signal, tmp_path / "gate2a.json")
    reloaded = load_gate_report(saved_path, Gate2SignalReport)
    assert reloaded == sft_signal

    # Regressions, drift, and mismatched comparator all fail.
    bad_cand = good_sft.model_copy(
        update={
            "evidence_type": "real_gpu",
            "tasks": {
                "belebele_eng_Latn": 0.75,  # -5.0 pp
                "belebele_fin_Latn": 0.605,  # +0.5 pp
                "belebele_ben_Beng": 0.51,  # +1.0 pp
            },
        }
    )
    fail_signal = evaluate_gate2_signal(
        stage="dpo",
        contract=contract,
        base_scorecard=base_card,
        candidate_scorecard=bad_cand,
        language_drift_rate=0.05,
        dpo_margin_mean=-0.1,
    )
    assert fail_signal.status == "FAIL"
    assert any("Evidence type" in r for r in fail_signal.blocking_reasons)
    assert any("English delta" in r for r in fail_signal.blocking_reasons)
    assert any("Language drift" in r for r in fail_signal.blocking_reasons)
    assert any("margin" in r.lower() for r in fail_signal.blocking_reasons)


def test_run_sft_validation_and_dry_run_cli(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    sft_cfg = load_sft_config(REPO_ROOT / "configs" / "sft_qwen3_8b.yaml")
    contract = load_comparator_contract(comparator_contract_path)
    gate0 = _make_clean_gate0()

    assert (
        validate_sft_prerequisites(
            mode="smoke",
            sft_config=sft_cfg,
            contract=contract,
            gate0_report=gate0,
        )
        == []
    )
    plan = build_sft_run_plan(
        mode="smoke",
        sft_config=sft_cfg,
        contract=contract,
        train_jsonl=tmp_path / "sft.jsonl",
        output_dir=tmp_path / "out",
    )
    assert plan["trust_remote_code"] is False
    assert plan["enable_thinking"] is False
    assert plan["max_steps"] == sft_cfg.training.smoke_max_steps

    # Full mode requires a passing Gate 1 SFT smoke report.
    full_missing = validate_sft_prerequisites(
        mode="full",
        sft_config=sft_cfg,
        contract=contract,
        gate0_report=gate0,
        gate1_report=None,
    )
    assert any("gate1" in err.lower() for err in full_missing)

    gate1_sft = evaluate_gate1_smoke(
        stage="sft",
        contract=contract,
        steps_completed=50,
        grad_norms=[0.4],
        losses=[1.8],
        vram_utilization_pct=70.0,
        adapter_reload_ok=True,
    )
    assert (
        validate_sft_prerequisites(
            mode="full",
            sft_config=sft_cfg,
            contract=contract,
            gate0_report=gate0,
            gate1_report=gate1_sft,
        )
        == []
    )

    # Wrong config invariants are rejected.
    bad_cfg = sft_cfg.model_copy(
        update={
            "model": sft_cfg.model.model_copy(update={"enable_thinking": True}),
            "loss_masking": sft_cfg.loss_masking.model_copy(
                update={"assistant_only": False, "ignore_index": 0}
            ),
        }
    )
    cfg_errors = validate_sft_prerequisites(
        mode="smoke",
        sft_config=bad_cfg,
        contract=contract,
        gate0_report=gate0,
    )
    assert len(cfg_errors) == 3

    # Stale cross-revision gate reports are rejected.
    stale_gate0 = gate0.model_copy(update={"base_model_repo_id": "other/model"})
    stale_gate1 = gate1_sft.model_copy(update={"base_revision_sha": "0" * 40})
    stale_errors = validate_sft_prerequisites(
        mode="full",
        sft_config=sft_cfg,
        contract=contract,
        gate0_report=stale_gate0,
        gate1_report=stale_gate1,
    )
    assert any("repo_id" in err for err in stale_errors)
    assert any("base_revision_sha" in err for err in stale_errors)

    # CLI smoke --dry-run succeeds; full --dry-run without Gate 1 exits 1.
    smoke_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.train.run_sft",
            "--mode",
            "smoke",
            "--gate0-report",
            str(REPO_ROOT / "artifacts" / "gate_records" / "gate0_report.json"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke_proc.returncode == 0, smoke_proc.stderr
    assert json.loads(smoke_proc.stdout)["status"] == "DRY_RUN_OK"

    blocked_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.train.run_sft",
            "--mode",
            "full",
            "--gate0-report",
            str(REPO_ROOT / "artifacts" / "gate_records" / "gate0_report.json"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert blocked_proc.returncode == 1
    assert json.loads(blocked_proc.stderr)["status"] == "BLOCKED"


def test_run_dpo_validation_and_dry_run_cli(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    dpo_cfg = load_dpo_config(REPO_ROOT / "configs" / "dpo_qwen3_8b.yaml")
    contract = load_comparator_contract(comparator_contract_path)
    digest = build_comparator_digest(contract)
    gate0 = _make_clean_gate0()

    gate2a = Gate2SignalReport(
        stage="sft",
        comparator_base=digest,
        comparator_candidate=digest,
        en_delta_pp=0.0,
        fi_delta_pp=3.0,
        bn_delta_pp=4.0,
        language_drift_rate=0.01,
        blocking_reasons=[],
        status="PASS",
    )
    gate2a_path = write_gate_report(gate2a, tmp_path / "gate2a.json")

    assert (
        validate_dpo_prerequisites(
            mode="smoke",
            dpo_config=dpo_cfg,
            contract=contract,
            gate0_report=gate0,
            gate2a_report=gate2a,
        )
        == []
    )
    plan = build_dpo_run_plan(
        mode="smoke",
        dpo_config=dpo_cfg,
        contract=contract,
        sft_adapter_dir=tmp_path / "sft",
        train_jsonl=tmp_path / "dpo.jsonl",
        output_dir=tmp_path / "dpo_out",
    )
    assert plan["truncation_policy"] == "response_preserving"
    assert plan["trust_remote_code"] is False

    # Wrong Gate 2A stage or collapsed Gate 0 blocks DPO.
    bad_gate2a = gate2a.model_copy(update={"stage": "dpo", "status": "FAIL"})
    bad_gate0 = gate0.model_copy(
        update={
            "dpo_preflight": gate0.dpo_preflight.model_copy(
                update={"collapsed_pair_fraction": 0.25}
            )
        }
    )
    errors = validate_dpo_prerequisites(
        mode="full",
        dpo_config=dpo_cfg,
        contract=contract,
        gate0_report=bad_gate0,
        gate2a_report=bad_gate2a,
        gate1_dpo_report=None,
    )
    assert any("collapsed_pair_fraction" in e for e in errors)
    assert any("Gate 2A" in e for e in errors)
    assert any("gate1-dpo-report" in e for e in errors)

    gate1_dpo = Gate1SmokeReport(
        stage="dpo",
        contract_version=contract.contract_version,
        base_revision_sha=contract.base_model.revision_sha,
        steps_completed=50,
        grad_norm_finite=True,
        loss_finite=True,
        vram_utilization_pct=70.0,
        adapter_reload_ok=True,
        dpo_margin_delta=0.2,
        blocking_reasons=[],
        status="PASS",
    )
    gate1_dpo_path = write_gate_report(gate1_dpo, tmp_path / "gate1_dpo.json")

    ok_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.train.run_dpo",
            "--mode",
            "full",
            "--gate0-report",
            str(REPO_ROOT / "artifacts" / "gate_records" / "gate0_report.json"),
            "--gate2a-report",
            str(gate2a_path),
            "--gate1-dpo-report",
            str(gate1_dpo_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert json.loads(ok_proc.stdout)["status"] == "DRY_RUN_OK"


def test_pretruncate_dpo_rows_uses_tokenizer_eos_token_id(tmp_path: Path) -> None:
    from babelgate.data.gate0_preflight import DPOPreferencePair
    from babelgate.train.run_dpo import _pretruncate_dpo_rows

    class _StubTok:
        def __init__(self, eos_token_id: object) -> None:
            self.name_or_path = "stub-tok"
            self.eos_token_id = eos_token_id
            self.decoded: list[list[int]] = []

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [10 + idx for idx, _ in enumerate(text.split())]

        def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
            self.decoded.append(list(ids))
            return " ".join(str(i) for i in ids)

    jsonl_path = tmp_path / "dpo.jsonl"
    jsonl_path.write_text(
        DPOPreferencePair(
            pair_id="eos-test",
            language="en",
            prompt="Question one",
            chosen="Good answer here",
            rejected="Bad reply",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    dpo_cfg = load_dpo_config(REPO_ROOT / "configs" / "dpo_qwen3_8b.yaml")

    qwen_tok = _StubTok(eos_token_id=151645)
    rows = _pretruncate_dpo_rows(jsonl_path, qwen_tok, dpo_cfg)
    assert len(rows) == 1
    assert rows[0]["chosen"].endswith("151645")
    assert rows[0]["rejected"].endswith("151645")

    # Missing/bool eos_token_id falls back to 2 safely.
    fallback_tok = _StubTok(eos_token_id=True)
    fb_rows = _pretruncate_dpo_rows(jsonl_path, fallback_tok, dpo_cfg)
    assert fb_rows[0]["chosen"].endswith("2")
