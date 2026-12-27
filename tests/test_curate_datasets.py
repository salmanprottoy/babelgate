"""Unit tests for dataset curation, deduplication, balancing, and Gate 0 integration."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from babelgate.data.curate_datasets import (
    HUB_DATASET_REVISIONS,
    UNAVAILABLE_HUB_SOURCES,
    SourceProvenance,
    _extract_chat_pair,
    balance_by_language,
    build_offline_fixture_inputs,
    curate_and_verify,
    deduplicate_dpo_pairs,
    deduplicate_sft_examples,
    write_curated_jsonl,
    write_gate0_curation_report,
)
from babelgate.data.gate0_preflight import (
    ChatMessage,
    DPOPreferencePair,
    SFTExample,
    load_comparator_contract,
)
from babelgate.data.tokenizer_fertility import OfflineMultilingualTokenizer

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def test_deduplicate_sft_examples_and_dpo_pairs() -> None:
    sft_rows = [
        SFTExample(
            example_id="a",
            language="en",
            messages=[
                ChatMessage(role="user", content="Hello!"),
                ChatMessage(role="assistant", content="Hi there."),
            ],
        ),
        SFTExample(
            example_id="a-dup",
            language="en",
            messages=[
                ChatMessage(role="user", content="  hello  "),
                ChatMessage(role="assistant", content="HI THERE!"),
            ],
        ),
        SFTExample(
            example_id="no-assistant",
            language="en",
            messages=[ChatMessage(role="user", content="Only user turn")],
        ),
        SFTExample(
            example_id="empty-reply",
            language="en",
            messages=[
                ChatMessage(role="user", content="Prompt"),
                ChatMessage(role="assistant", content="   "),
            ],
        ),
    ]
    kept_sft, dropped_sft = deduplicate_sft_examples(sft_rows)
    assert [row.example_id for row in kept_sft] == ["a"]
    assert dropped_sft == 3

    dpo_rows = [
        DPOPreferencePair(
            pair_id="p1",
            language="en",
            prompt="Question?",
            chosen="Better answer.",
            rejected="Worse answer.",
        ),
        DPOPreferencePair(
            pair_id="p1-dup",
            language="en",
            prompt="question",
            chosen="better answer",
            rejected="worse answer!",
        ),
        DPOPreferencePair(
            pair_id="p-identical",
            language="en",
            prompt="Q",
            chosen="Same reply",
            rejected=" Same reply ",
        ),
        DPOPreferencePair(
            pair_id="p-empty",
            language="fi",
            prompt="Kysymys",
            chosen="",
            rejected="Vastaus",
        ),
    ]
    kept_dpo, dropped_dpo = deduplicate_dpo_pairs(dpo_rows)
    assert [row.pair_id for row in kept_dpo] == ["p1"]
    assert dropped_dpo == 3


def test_balance_by_language_caps_and_validates() -> None:
    items = [("en", 1), ("en", 2), ("fi", 1), ("en", 3), ("bn", 1), ("fi", 2), ("fi", 3)]
    balanced = balance_by_language(items, language_fn=lambda pair: pair[0], max_per_language=2)
    assert balanced == [("en", 1), ("en", 2), ("fi", 1), ("bn", 1), ("fi", 2)]

    with pytest.raises(ValueError, match="max_per_language"):
        balance_by_language(items, language_fn=lambda pair: pair[0], max_per_language=0)


def test_curate_and_verify_filters_dups_contamination_and_truncation_collapse(
    comparator_contract_path: Path,
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    tmp_path: Path,
) -> None:
    contract = load_comparator_contract(comparator_contract_path)
    tight_contract = contract.model_copy(
        update={
            "sequence_budgets": contract.sequence_budgets.model_copy(
                update={
                    "max_seq_len": 16,
                    "max_prompt_length": 10,
                    "max_completion_length": 4,
                }
            )
        }
    )

    leaked_13gram = (
        "one two three four five six seven eight nine ten eleven twelve thirteen"
    )
    eval_splits = {
        "belebele_eng_Latn": [f"Header {leaked_13gram} footer."],
    }

    sft_examples = [
        SFTExample(
            example_id="clean-en",
            language="en",
            messages=[
                ChatMessage(role="user", content="Ask"),
                ChatMessage(role="assistant", content="Answer"),
            ],
        ),
        SFTExample(
            example_id="dup-en",
            language="en",
            messages=[
                ChatMessage(role="user", content="ask"),
                ChatMessage(role="assistant", content="answer"),
            ],
        ),
        SFTExample(
            example_id="leaked-en",
            language="en",
            messages=[
                ChatMessage(role="user", content=f"Prompt with {leaked_13gram} here."),
                ChatMessage(role="assistant", content="Clean answer"),
            ],
        ),
    ]
    dpo_pairs = [
        DPOPreferencePair(
            pair_id="clean-pair",
            language="en",
            prompt="Short prompt",
            chosen="Good distinct response",
            rejected="Bad different reply",
        ),
        DPOPreferencePair(
            pair_id="collapse-after-cap",
            language="en",
            prompt="Short prompt",
            # Differ only past completion_cap=4 tokens (first 3 + EOS match).
            chosen="alpha beta gamma delta one",
            rejected="alpha beta gamma delta two",
        ),
        DPOPreferencePair(
            pair_id="leaked-pair",
            language="en",
            prompt="Question",
            chosen=f"Includes {leaked_13gram} verbatim",
            rejected="Different response",
        ),
    ]
    sources = [
        SourceProvenance(
            repo_id="offline:test",
            revision_sha="deadbeef",
            split="train",
            languages_covered=["en"],
            rows_fetched={"en": 6},
        )
    ]

    bundle, report = curate_and_verify(
        contract=tight_contract,
        tokenizer=en_centric_tokenizer,
        sft_examples=sft_examples,
        dpo_pairs=dpo_pairs,
        eval_splits=eval_splits,
        sources=sources,
        evidence_type="offline_fixture",
        output_dir=tmp_path / "curated",
        require_pinned_revisions=True,
    )
    assert report.status == "PASS"
    assert report.revisions_pinned is True
    assert report.decontamination.contaminated_rows == 0
    assert report.dpo_preflight.collapsed_pair_fraction == 0.0
    assert bundle.summary.duplicates_removed == 1
    assert bundle.summary.contaminated_rows_removed == 2
    assert bundle.summary.collapsed_dpo_pairs_removed == 1
    assert [ex.example_id for ex in bundle.sft_examples] == ["clean-en"]
    assert [p.pair_id for p in bundle.dpo_pairs] == ["clean-pair"]

    write_curated_jsonl(bundle, tmp_path / "curated")
    report_path = write_gate0_curation_report(report, bundle.summary, tmp_path / "report.json")
    assert (tmp_path / "curated" / "sft_train.jsonl").exists()
    assert (tmp_path / "curated" / "dpo_train.jsonl").exists()
    assert (tmp_path / "curated" / "provenance.json").exists()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["evidence_type"] == "offline_fixture"
    assert saved["curation_provenance"]["collapsed_dpo_pairs_removed"] == 1


def test_curate_datasets_offline_cli(comparator_contract_path: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "curated_cli"
    out_report = tmp_path / "gate0_cli.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.data.curate_datasets",
            "--mode",
            "offline-fixture",
            "--contract",
            str(comparator_contract_path),
            "--output-dir",
            str(out_dir),
            "--output-report",
            str(out_report),
            "--require-pinned-revisions",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    stdout_summary = json.loads(proc.stdout)
    assert stdout_summary["status"] == "PASS"
    assert stdout_summary["evidence_type"] == "offline_fixture"
    assert stdout_summary["revisions_pinned"] is True
    assert stdout_summary["prompt_mask_fraction"] == 1.0
    assert stdout_summary["collapsed_pair_fraction"] == 0.0
    assert stdout_summary["contaminated_rows"] == 0

    sft_lines = (out_dir / "sft_train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    dpo_lines = (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == 3
    assert len(dpo_lines) == 3
    for line in sft_lines:
        SFTExample.model_validate_json(line)
    for line in dpo_lines:
        DPOPreferencePair.model_validate_json(line)


def test_extract_chat_pair_and_provenance_constants() -> None:
    chosen = [
        {"role": "user", "content": "Explain masking."},
        {"role": "assistant", "content": "Mask prompt tokens."},
    ]
    rejected = [
        {"role": "user", "content": "Explain masking."},
        {"role": "assistant", "content": "Do not mask anything."},
    ]
    assert _extract_chat_pair(chosen, rejected) == (
        "Explain masking.",
        "Mask prompt tokens.",
        "Do not mask anything.",
    )
    assert _extract_chat_pair(
        [{"role": "assistant", "content": "Good"}],
        [{"role": "assistant", "content": "Bad"}],
        fallback_prompt="Fallback Q",
    ) == ("Fallback Q", "Good", "Bad")
    assert _extract_chat_pair(chosen, [{"role": "user", "content": "No reply"}]) is None
    assert _extract_chat_pair("not-a-list", rejected) is None

    for repo_id, sha in HUB_DATASET_REVISIONS.items():
        assert "/" in repo_id
        assert _HEX40_RE.match(sha), f"Invalid SHA for {repo_id}: {sha}"
    assert UNAVAILABLE_HUB_SOURCES
    sft, dpo, evals, sources = build_offline_fixture_inputs()
    assert len(sft) == 3
    assert len(dpo) == 3
    assert set(evals.keys()) == {
        "belebele_eng_Latn",
        "belebele_fin_Latn",
        "belebele_ben_Beng",
    }
    assert len(sources) == 1
