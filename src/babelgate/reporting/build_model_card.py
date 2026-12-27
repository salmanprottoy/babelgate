"""Artifact-driven Markdown model card builder for BabelGate.

Renders ``docs/MODEL_CARD.md`` strictly from verified configuration and artifact
JSON files on disk. Absent GPU accuracy, drift, or serving Pareto cells are
explicitly rendered as ``Pending GPU execution``; no metrics are fabricated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from babelgate.data.gate0_preflight import ComparatorContract, load_comparator_contract
from babelgate.eval.scorecard import GuideLLMSweepResult, LMEvalScorecard

PENDING_GPU = "Pending GPU execution"
_SERVING_HEADER = (
    "| Serving Mode | GPU | Max Concurrency | TTFT p95 (ms) | "
    "ITL p95 (ms) | Throughput (tok/s) | Cost ($/1M tok) |"
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in artifact: {path}")
    return loaded


def _format_cell(value: Any) -> str:
    if value is None:
        return PENDING_GPU
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _format_cost_cell(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.4f}"


def _render_contract_section(contract: ComparatorContract) -> list[str]:
    th = contract.release_thresholds
    sb = contract.sequence_budgets
    dc = contract.decoding
    active_bm = ", ".join(f"`{b}`" for b in contract.benchmarks)
    lines = [
        "## Frozen Comparator Contract",
        "",
        f"- **Contract version:** `{contract.contract_version}`",
        f"- **Base model:** `{contract.base_model.repo_id}`",
        f"- **Base revision SHA:** `{contract.base_model.revision_sha}`",
        f"- **Base tokenizer SHA:** `{contract.base_model.tokenizer_sha}`",
    ]
    if contract.base_model.tokenizer_json_sha256:
        lines.append(
            f"- **Base `tokenizer.json` SHA-256:** `{contract.base_model.tokenizer_json_sha256}`"
        )
    lines.append(f"- **Comparator tokenizer:** `{contract.comparator_tokenizer_repo_id}`")
    if contract.comparator_tokenizer_revision_sha:
        lines.append(
            f"- **Comparator revision SHA:** `{contract.comparator_tokenizer_revision_sha}`"
        )
    if contract.comparator_tokenizer_json_sha256:
        lines.append(
            "- **Comparator `tokenizer.json` SHA-256:** "
            f"`{contract.comparator_tokenizer_json_sha256}`"
        )
    lines.extend(
        [
            (
                f"- **Decoding:** `temperature={dc.temperature}`, `top_p={dc.top_p}`, "
                f"`max_tokens={dc.max_tokens}`, `seed={dc.seed}`"
            ),
            (
                f"- **Sequence budgets:** `max_seq_len={sb.max_seq_len}`, "
                f"`max_prompt_length={sb.max_prompt_length}`, "
                f"`max_completion_length={sb.max_completion_length}`"
            ),
            (
                "- **Release thresholds:** "
                f"`max_language_drift_rate={th.max_language_drift_rate}`, "
                f"`max_english_regression_pp={th.max_english_regression_pp}`, "
                f"`min_target_lang_gain_pp={th.min_target_lang_gain_pp}`"
            ),
            f"- **Active benchmarks (`lm-eval`):** {active_bm}",
        ]
    )
    if contract.deferred_benchmarks:
        deferred = ", ".join(f"`{b}`" for b in contract.deferred_benchmarks)
        lines.append(
            f"- **Deferred benchmarks:** {deferred} (awaiting custom `lm-eval` task YAMLs)"
        )
    lines.append("")
    return lines


def _render_fertility_section(benchmarks_dir: Path) -> list[str]:
    artifact = _load_json(benchmarks_dir / "tokenizer_fertility_real.json")
    lines = ["## Tokenizer Fertility Audit (`en` / `fi` / `bn`)", ""]
    if artifact is None:
        lines.extend([PENDING_GPU, ""])
        return lines

    evidence_type = artifact.get("evidence_type", "unknown")
    source_dataset = artifact.get("source_dataset", "unknown")
    samples = artifact.get("samples_per_language", {})
    revisions = artifact.get("tokenizer_revisions", {})
    reports = artifact.get("reports", {})

    lines.append(
        f"**Evidence type:** `{evidence_type}` | **Source dataset:** `{source_dataset}` | "
        f"**Samples/language:** `{json.dumps(samples, sort_keys=True)}`"
    )
    lines.append("")
    lines.append(
        "| Tokenizer | Revision | `tokenizer.json` SHA-256 | Lang | tok/word | Ratio vs EN | "
        "p50 | p95 | max | Status |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|")
    for model_name in sorted(reports):
        report = reports[model_name]
        rev_meta = revisions.get(model_name, {})
        rev = str(rev_meta.get("revision", ""))[:12]
        sha = str(rev_meta.get("tokenizer_json_sha256", ""))[:12]
        status = str(report.get("status", "UNKNOWN"))
        blowup_langs = report.get("blowup_languages")
        blowup_set = set(blowup_langs) if isinstance(blowup_langs, list) else None
        languages = report.get("languages", {})
        for lang in ("en", "fi", "bn"):
            stats = languages.get(lang)
            if not isinstance(stats, dict):
                continue
            lang_status = (
                ("WARN" if lang in blowup_set else "PASS") if blowup_set is not None else status
            )
            lines.append(
                f"| `{model_name}` | `{rev}` | `{sha}` | `{lang}` | "
                f"{stats.get('tokens_per_word')} | {stats.get('fertility_ratio_vs_en')} | "
                f"{stats.get('p50_tokens')} | {stats.get('p95_tokens')} | "
                f"{stats.get('max_tokens')} | `{lang_status}` |"
            )
    lines.append("")
    return lines


def _render_gate0_section(gate_records_dir: Path) -> list[str]:
    lines = ["## Gate 0 Preflight & Dataset Provenance", ""]
    gate0 = _load_json(gate_records_dir / "gate0_report.json")
    if gate0 is None:
        lines.extend(["Gate 0 hub report not present.", ""])
    else:
        evidence_type = gate0.get("evidence_type", "unknown")
        prov = gate0.get("curation_provenance", {})
        sft_mask = gate0.get("sft_label_mask_audit", {})
        dpo = gate0.get("dpo_preflight", {})
        decontam = gate0.get("decontamination", {})
        sft_langs = json.dumps(prov.get("sft_rows_by_language", {}), sort_keys=True)
        dpo_langs = json.dumps(prov.get("dpo_rows_by_language", {}), sort_keys=True)
        eval_json = json.dumps(decontam.get("eval_splits_indexed", {}), sort_keys=True)

        lines.extend(
            [
                f"**Evidence type:** `{evidence_type}` | **Status:** `{gate0.get('status')}` | "
                f"**Revisions pinned:** `{gate0.get('revisions_pinned')}`",
                "",
                "| Check | Measured Value |",
                "|---|---|",
                f"| SFT rows by language | `{sft_langs}` |",
                f"| DPO rows by language | `{dpo_langs}` |",
                f"| `prompt_mask_fraction` | `{sft_mask.get('prompt_mask_fraction')}` |",
                f"| `collapsed_pair_fraction` | `{dpo.get('collapsed_pair_fraction')}` |",
                f"| `duplicates_removed` | `{prov.get('duplicates_removed')}` |",
                f"| `contaminated_rows` | `{decontam.get('contaminated_rows')}` |",
                f"| Eval splits indexed (per-split sample) | `{eval_json}` |",
                "",
            ]
        )

        sources = prov.get("sources", [])
        if isinstance(sources, list) and sources:
            lines.extend(
                [
                    "### Dataset Sources",
                    "",
                    "| Repo ID | Revision SHA | Split | Rows Fetched | Notes |",
                    "|---|---|---|---|---|",
                ]
            )
            for src in sources:
                if not isinstance(src, dict):
                    continue
                rev = str(src.get("revision_sha", ""))[:12]
                rows = json.dumps(src.get("rows_fetched", {}), sort_keys=True)
                notes = str(src.get("notes") or "")
                lines.append(
                    f"| `{src.get('repo_id')}` | `{rev}` | `{src.get('split')}` | "
                    f"`{rows}` | {notes} |"
                )
            lines.append("")

        unavailable = prov.get("unavailable_sources", [])
        if isinstance(unavailable, list) and unavailable:
            lines.extend(["### Unavailable / Deferred Hub Sources", ""])
            for item in unavailable:
                if not isinstance(item, dict):
                    continue
                lines.append(f"- `{item.get('repo_id')}`: {item.get('reason')}")
            lines.append("")

    offline = _load_json(gate_records_dir / "m0_offline_preflight.json")
    if offline is not None:
        mask_frac = offline.get("sft_label_mask_audit", {}).get("prompt_mask_fraction")
        collapse_frac = offline.get("dpo_preflight", {}).get("collapsed_pair_fraction")
        contam_rows = offline.get("decontamination", {}).get("contaminated_rows")
        lines.extend(
            [
                "### Offline Smoke Preflight (`offline_fixture`)",
                "",
                (
                    f"- `m0_offline_preflight.json`: **status** `{offline.get('status')}`, "
                    f"`prompt_mask_fraction={mask_frac}`, "
                    f"`collapsed_pair_fraction={collapse_frac}`, "
                    f"`contaminated_rows={contam_rows}`, "
                    f"`revisions_pinned={offline.get('revisions_pinned')}`."
                ),
                "",
            ]
        )
    return lines


def _render_gate_records_status(gate_records_dir: Path) -> list[str]:
    lines = ["## Gates 1–3 Status (GPU Execution)", ""]
    gate1_files = sorted(gate_records_dir.glob("gate1_*.json"))
    gate2_files = sorted(gate_records_dir.glob("gate2*.json"))
    release_files = sorted(gate_records_dir.glob("checkpoint_release_*.json"))

    lines.append("| Gate | Artifact | Status | Details |")
    lines.append("|---|---|---|---|")

    if gate1_files:
        for path in gate1_files:
            data = _load_json(path) or {}
            lines.append(
                f"| Gate 1 (Smoke) | `{path.name}` | `{data.get('status')}` | "
                f"stage=`{data.get('stage')}`, steps=`{data.get('steps_completed')}`, "
                f"vram=`{data.get('vram_utilization_pct')}%` |"
            )
    else:
        lines.append(f"| Gate 1 (Smoke) | — | {PENDING_GPU} | {PENDING_GPU} |")

    if gate2_files:
        for path in gate2_files:
            data = _load_json(path) or {}
            lines.append(
                f"| Gate 2 (Signal) | `{path.name}` | `{data.get('status')}` | "
                f"stage=`{data.get('stage')}`, EN=`{data.get('en_delta_pp')} pp`, "
                f"FI=`{data.get('fi_delta_pp')} pp`, BN=`{data.get('bn_delta_pp')} pp` |"
            )
    else:
        lines.append(f"| Gate 2 (Signal) | — | {PENDING_GPU} | {PENDING_GPU} |")

    if release_files:
        for path in release_files:
            data = _load_json(path) or {}
            probe = data.get("clean_load_probe", {})
            lines.append(
                f"| Gate 3 (Release) | `{path.name}` | `{data.get('status')}` | "
                f"files=`{len(data.get('hash_manifest', {}))}`, "
                f"tensors=`{probe.get('tensor_count')}`, "
                f"rank_evidence=`{data.get('rank_evidence_status')}` |"
            )
    else:
        lines.append(f"| Gate 3 (Release) | — | {PENDING_GPU} | {PENDING_GPU} |")

    lines.append("")
    return lines


def _render_accuracy_section(
    contract: ComparatorContract,
    benchmarks_dir: Path,
) -> list[str]:
    lines = ["## Matched Accuracy & Language Drift (`Base` vs `SFT` vs `SFT+DPO`)", ""]
    variants = ("base", "sft", "dpo")
    loaded: dict[str, LMEvalScorecard] = {}
    for variant in variants:
        raw = _load_json(benchmarks_dir / f"{variant}_scorecard.json")
        if raw is not None:
            loaded[variant] = LMEvalScorecard.model_validate(raw)

    if loaded:
        evidence_labels = sorted({card.evidence_type for card in loaded.values()})
        lines.append(f"**Evidence type(s):** {', '.join(f'`{e}`' for e in evidence_labels)}")
    else:
        lines.append(f"**Evidence type:** {PENDING_GPU}")
    lines.append("")

    task_headers = " | ".join(f"`{t}`" for t in contract.benchmarks)
    header = f"| Variant | Evidence | {task_headers} | Drift Rate | Status |"
    sep = "|---|---|" + "|".join("---" for _ in contract.benchmarks) + "|---|---|"
    lines.extend([header, sep])

    for variant in variants:
        card = loaded.get(variant)
        if card is None:
            cells = " | ".join(PENDING_GPU for _ in contract.benchmarks)
            lines.append(
                f"| `{variant}` | {PENDING_GPU} | {cells} | {PENDING_GPU} | {PENDING_GPU} |"
            )
            continue
        task_cells = " | ".join(_format_cell(card.tasks.get(task)) for task in contract.benchmarks)
        lines.append(
            f"| `{variant}` | `{card.evidence_type}` | {task_cells} | "
            f"{_format_cell(card.language_drift_rate)} | `{card.overall_status}` |"
        )
    lines.append("")
    return lines


def _pending_serving_row(mode: str) -> str:
    cells = " | ".join(PENDING_GPU for _ in range(6))
    return f"| `{mode}` | {cells} |"


def _render_serving_section(benchmarks_dir: Path) -> list[str]:
    lines = ["## vLLM + GuideLLM Serving Pareto", ""]
    sweep_files = sorted(benchmarks_dir.glob("serving_*.json"))
    if not sweep_files:
        lines.extend(
            [
                f"**Evidence type:** {PENDING_GPU}",
                "",
                _SERVING_HEADER,
                "|---|---|---:|---:|---:|---:|---:|",
                _pending_serving_row("bf16_merged"),
                _pending_serving_row("awq"),
                _pending_serving_row("dynamic_lora"),
                "",
            ]
        )
        return lines

    parsed = []
    for path in sweep_files:
        raw = _load_json(path)
        if raw is not None:
            parsed.append(GuideLLMSweepResult.model_validate(raw))
    evidence_labels = sorted({item.evidence_type for item in parsed})
    lines.extend(
        [
            f"**Evidence type(s):** {', '.join(f'`{e}`' for e in evidence_labels)}",
            "",
            _SERVING_HEADER,
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in parsed:
        if not item.points:
            lines.append(
                f"| `{item.serving_mode}` | `{item.gpu_type}` | — | — | — | — | "
                f"{_format_cost_cell(item.cost_per_1m_tokens_usd)} |"
            )
            continue
        peak = max(item.points, key=lambda pt: pt.throughput_tok_s)
        lines.append(
            f"| `{item.serving_mode}` | `{item.gpu_type}` | {peak.concurrency} | "
            f"{_format_cell(peak.ttft_p95_ms)} | {_format_cell(peak.itl_p95_ms)} | "
            f"{_format_cell(peak.throughput_tok_s)} | "
            f"{_format_cost_cell(item.cost_per_1m_tokens_usd)} |"
        )
    lines.append("")
    return lines


def render_model_card(
    *,
    contract_path: Path = Path("configs/comparator_contract.yaml"),
    gate_records_dir: Path = Path("artifacts/gate_records"),
    benchmarks_dir: Path = Path("artifacts/benchmarks"),
) -> str:
    """Render the complete Markdown model card exclusively from verified repo artifacts."""
    contract = load_comparator_contract(contract_path)
    lines = [
        "# BabelGate Model Card (`Qwen/Qwen3-8B` — `en` / `fi` / `bn`)",
        "",
        (
            "> Generated deterministically by `python -m babelgate.reporting.build_model_card` "
            "from verified repository configuration and JSON artifacts. "
            "Do not hand-edit numeric cells."
        ),
        "",
    ]
    lines.extend(_render_contract_section(contract))
    lines.extend(_render_fertility_section(benchmarks_dir))
    lines.extend(_render_gate0_section(gate_records_dir))
    lines.extend(_render_gate_records_status(gate_records_dir))
    lines.extend(_render_accuracy_section(contract, benchmarks_dir))
    lines.extend(_render_serving_section(benchmarks_dir))
    lines.extend(
        [
            "## Governance & References",
            "",
            "- Domain glossary: [`CONTEXT.md`](../CONTEXT.md)",
            "- Security & supply-chain policy: [`SECURITY.md`](../SECURITY.md)",
            (
                "- [ADR-0001: Base Model Selection (`Qwen3-8B`)]"
                "(adr/0001-base-model-selection-qwen3-8b.md)"
            ),
            (
                "- [ADR-0002: Weakest-Sufficient Post-Training Progression]"
                "(adr/0002-weakest-sufficient-post-training-progression.md)"
            ),
            (
                "- [ADR-0003: vLLM Serving Mode Benchmark Matrix]"
                "(adr/0003-vllm-serving-mode-benchmark-matrix.md)"
            ),
            (
                "- [ADR-0004: Standardized `lm-eval` and `GuideLLM` Harness]"
                "(adr/0004-standardized-lm-eval-and-guidellm-harness.md)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_model_card(
    output_path: Path = Path("docs/MODEL_CARD.md"),
    *,
    contract_path: Path = Path("configs/comparator_contract.yaml"),
    gate_records_dir: Path = Path("artifacts/gate_records"),
    benchmarks_dir: Path = Path("artifacts/benchmarks"),
) -> Path:
    """Render and write the model card Markdown file, returning ``output_path``."""
    rendered = render_model_card(
        contract_path=contract_path,
        gate_records_dir=gate_records_dir,
        benchmarks_dir=benchmarks_dir,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


def check_model_card(
    output_path: Path = Path("docs/MODEL_CARD.md"),
    *,
    contract_path: Path = Path("configs/comparator_contract.yaml"),
    gate_records_dir: Path = Path("artifacts/gate_records"),
    benchmarks_dir: Path = Path("artifacts/benchmarks"),
) -> bool:
    """Return True iff ``output_path`` exists and matches rendered output verbatim."""
    if not output_path.is_file():
        return False
    expected = render_model_card(
        contract_path=contract_path,
        gate_records_dir=gate_records_dir,
        benchmarks_dir=benchmarks_dir,
    )
    actual = output_path.read_text(encoding="utf-8")
    return actual == expected


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render or verify docs/MODEL_CARD.md strictly from verified artifacts."
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/comparator_contract.yaml"),
        help="Path to comparator_contract.yaml.",
    )
    parser.add_argument(
        "--gate-records-dir",
        type=Path,
        default=Path("artifacts/gate_records"),
        help="Directory containing Gate 0-3 JSON artifacts.",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=Path("artifacts/benchmarks"),
        help="Directory containing fertility, lm-eval, and GuideLLM JSON artifacts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/MODEL_CARD.md"),
        help="Destination path for the rendered model card Markdown.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing output matches freshly rendered content verbatim.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.check:
        ok = check_model_card(
            args.output,
            contract_path=args.contract,
            gate_records_dir=args.gate_records_dir,
            benchmarks_dir=args.benchmarks_dir,
        )
        if not ok:
            sys.stderr.write(
                f"Model card drift detected: {args.output} is missing or out of date. "
                "Re-run: uv run python -m babelgate.reporting.build_model_card\n"
            )
            return 1
        sys.stdout.write(f"Model card verified up to date: {args.output}\n")
        return 0

    write_model_card(
        args.output,
        contract_path=args.contract,
        gate_records_dir=args.gate_records_dir,
        benchmarks_dir=args.benchmarks_dir,
    )
    sys.stdout.write(f"Wrote model card: {args.output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
