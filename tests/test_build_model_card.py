"""Unit tests for the artifact-driven Markdown model card builder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from babelgate.data.gate0_preflight import load_comparator_contract
from babelgate.eval.scorecard import (
    GuideLLMSweepPoint,
    GuideLLMSweepResult,
    LMEvalScorecard,
    build_comparator_digest,
)
from babelgate.reporting.build_model_card import (
    PENDING_GPU,
    check_model_card,
    render_model_card,
    write_model_card,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_repo_model_card_matches_committed_artifacts() -> None:
    model_card_path = REPO_ROOT / "docs" / "MODEL_CARD.md"
    assert model_card_path.is_file()
    assert check_model_card(model_card_path) is True

    rendered = render_model_card()
    assert "Qwen/Qwen3-8B" in rendered
    assert "5.9149" in rendered
    assert "1.4097" in rendered
    assert "real_hf_tokenizer" in rendered
    assert "real_hub" in rendered
    assert "real_gpu" in rendered
    assert "NVIDIA L4 (23034 MiB)" in rendered
    assert "407.6300" in rendered
    assert "0.9450" in rendered
    assert "0.8450" in rendered
    assert "0.6950" in rendered
    # Per-language fertility status flags only bn blowup on Qwen3-8B.
    assert (
        "| `Qwen/Qwen3-8B` | `b968826d9c46` | `aeb13307a71a` | `en` "
        "| 1.2309 | 1.0 | 100.0 | 175.15 | 201 | `PASS` |" in rendered
    )
    assert (
        "| `Qwen/Qwen3-8B` | `b968826d9c46` | `aeb13307a71a` | `fi` "
        "| 3.4567 | 2.8083 | 212.0 | 379.0 | 415 | `PASS` |" in rendered
    )
    assert (
        "| `Qwen/Qwen3-8B` | `b968826d9c46` | `aeb13307a71a` | `bn` "
        "| 7.2807 | 5.9149 | 475.0 | 749.1 | 968 | `WARN` |" in rendered
    )
    # Unrun full Global-MMLU suites remain honestly labeled Pending GPU execution.
    assert PENDING_GPU in rendered
    assert "deferred_benchmarks" not in rendered  # formatted as Deferred benchmarks
    assert "Deferred benchmarks" in rendered


def test_render_model_card_empty_dirs_never_fabricates_metrics(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    empty_gates = tmp_path / "gates"
    empty_bench = tmp_path / "bench"
    empty_gates.mkdir()
    empty_bench.mkdir()

    rendered = render_model_card(
        contract_path=comparator_contract_path,
        gate_records_dir=empty_gates,
        benchmarks_dir=empty_bench,
    )
    assert rendered.count(PENDING_GPU) >= 10
    assert "Gate 0 hub report not present." in rendered


def test_render_model_card_incorporates_optional_gpu_artifacts(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    contract = load_comparator_contract(comparator_contract_path)
    digest = build_comparator_digest(contract)
    gates_dir = tmp_path / "gates"
    bench_dir = tmp_path / "bench"
    gates_dir.mkdir()
    bench_dir.mkdir()

    (gates_dir / "gate1_sft_smoke.json").write_text(
        json.dumps(
            {
                "stage": "sft",
                "status": "PASS",
                "steps_completed": 50,
                "vram_utilization_pct": 71.2,
            }
        ),
        encoding="utf-8",
    )
    (gates_dir / "gate2a_sft_signal.json").write_text(
        json.dumps(
            {
                "stage": "sft",
                "status": "PASS",
                "en_delta_pp": -0.2,
                "fi_delta_pp": 3.5,
                "bn_delta_pp": 4.1,
            }
        ),
        encoding="utf-8",
    )
    (gates_dir / "checkpoint_release_test.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "hash_manifest": {"config.json": "a" * 64, "model.safetensors": "b" * 64},
                "clean_load_probe": {"tensor_count": 12},
                "rank_evidence_status": "verified",
            }
        ),
        encoding="utf-8",
    )
    scorecard = LMEvalScorecard(
        evidence_type="offline_fixture",
        variant="base",
        model_name="qwen3-8b-base",
        comparator=digest,
        tasks={
            "belebele_eng_Latn": 0.8123,
            "belebele_fin_Latn": 0.6234,
            "belebele_ben_Beng": 0.5345,
        },
        language_drift_rate=0.0125,
        overall_status="PASS",
    )
    (bench_dir / "base_scorecard.json").write_text(scorecard.model_dump_json(), encoding="utf-8")
    sweep = GuideLLMSweepResult(
        evidence_type="offline_fixture",
        serving_mode="bf16_merged",
        model_name="qwen3-8b-base",
        gpu_type="L4-24GB",
        hourly_gpu_cost_usd=1.8,
        points=[
            GuideLLMSweepPoint(
                concurrency=16,
                ttft_p50_ms=110.0,
                ttft_p95_ms=245.5,
                itl_p95_ms=22.25,
                throughput_tok_s=950.0,
                error_rate=0.0,
            )
        ],
        cost_per_1m_tokens_usd=0.5263,
    )
    (bench_dir / "serving_bf16.json").write_text(sweep.model_dump_json(), encoding="utf-8")

    rendered = render_model_card(
        contract_path=comparator_contract_path,
        gate_records_dir=gates_dir,
        benchmarks_dir=bench_dir,
    )
    assert "gate1_sft_smoke.json" in rendered
    assert "gate2a_sft_signal.json" in rendered
    assert "checkpoint_release_test.json" in rendered
    assert "0.8123" in rendered
    assert "245.5000" in rendered
    assert "0.5263" in rendered
    assert "offline_fixture" in rendered


def test_render_model_card_unset_cost_renders_em_dash(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    gates_dir = tmp_path / "gates"
    bench_dir = tmp_path / "bench"
    gates_dir.mkdir()
    bench_dir.mkdir()
    sweep = GuideLLMSweepResult(
        evidence_type="real_gpu",
        serving_mode="fp8",
        model_name="qwen3-8b",
        gpu_type="NVIDIA L4 (23034 MiB)",
        hourly_gpu_cost_usd=None,
        points=[
            GuideLLMSweepPoint(
                concurrency=16,
                ttft_p50_ms=109.61,
                ttft_p95_ms=129.63,
                itl_p95_ms=38.64,
                throughput_tok_s=407.63,
                error_rate=0.0,
            )
        ],
        cost_per_1m_tokens_usd=None,
    )
    (bench_dir / "serving_fp8.json").write_text(sweep.model_dump_json(), encoding="utf-8")

    rendered = render_model_card(
        contract_path=comparator_contract_path,
        gate_records_dir=gates_dir,
        benchmarks_dir=bench_dir,
    )
    assert (
        "| `fp8` | `NVIDIA L4 (23034 MiB)` | 16 | 129.6300 | 38.6400 | 407.6300 | — |"
        in rendered
    )


def test_model_card_cli_write_check_and_drift_detection(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    out_md = tmp_path / "MODEL_CARD.md"
    assert check_model_card(out_md, contract_path=comparator_contract_path) is False

    write_model_card(out_md, contract_path=comparator_contract_path)
    proc_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.reporting.build_model_card",
            "--contract",
            str(comparator_contract_path),
            "--output",
            str(out_md),
            "--check",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    # Manual edit triggers drift exit code 1.
    out_md.write_text(out_md.read_text(encoding="utf-8") + "\n<!-- drift -->\n", encoding="utf-8")
    proc_drift = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.reporting.build_model_card",
            "--contract",
            str(comparator_contract_path),
            "--output",
            str(out_md),
            "--check",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_drift.returncode == 1
    assert "drift" in proc_drift.stderr.lower()
