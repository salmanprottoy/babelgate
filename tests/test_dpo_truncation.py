"""Unit tests for response-preserving DPO truncation and Gate 0 preflight."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from babelgate.data.gate0_preflight import (
    DPOPreferencePair,
    SFTExample,
    audit_dpo_pairs,
    load_comparator_contract,
    run_gate0_preflight,
    truncate_dpo_pair_response_preserving,
)
from babelgate.data.tokenizer_fertility import OfflineMultilingualTokenizer


def test_long_fi_and_bn_prompts_collapse_under_naive_right_truncation_but_survive_preserving(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
) -> None:
    max_length = 64
    eos_token_id = 2
    pairs = [
        DPOPreferencePair(
            pair_id="long-fi",
            language="fi",
            prompt=" ".join(["järjestelmällisyydestänsä"] * 18),
            chosen="Tarkka vastaus säilyttää merkityksen.",
            rejected="Puutteellinen vastaus unohtaa kontekstin.",
        ),
        DPOPreferencePair(
            pair_id="long-bn",
            language="bn",
            prompt=" ".join(["বাংলাদেশের"] * 14),
            chosen="সঠিক উত্তরটি স্পষ্ট এবং তথ্যবহুল।",
            rejected="ভুল উত্তরটি অস্পষ্ট এবং অসম্পূর্ণ।",
        ),
    ]

    for pair in pairs:
        prompt_ids = en_centric_tokenizer.encode(pair.prompt, add_special_tokens=False)
        chosen_body = en_centric_tokenizer.encode(pair.chosen, add_special_tokens=False) + [
            eos_token_id
        ]
        rejected_body = en_centric_tokenizer.encode(pair.rejected, add_special_tokens=False) + [
            eos_token_id
        ]
        # Naive right truncation clips away both completions completely, causing collapse.
        naive_chosen = (prompt_ids + chosen_body)[:max_length]
        naive_rejected = (prompt_ids + rejected_body)[:max_length]
        assert len(prompt_ids) >= max_length
        assert naive_chosen == naive_rejected

        preserved = truncate_dpo_pair_response_preserving(
            pair,
            en_centric_tokenizer,
            max_length=max_length,
            max_prompt_length=max_length,
            max_completion_length=max_length,
            eos_token_id=eos_token_id,
        )
        assert preserved.collapsed is False
        assert preserved.collapse_reason is None
        assert preserved.prompt_tokens_dropped > 0
        assert preserved.chosen_ids != preserved.rejected_ids
        assert len(preserved.chosen_ids) <= max_length
        assert len(preserved.rejected_ids) <= max_length

    _, result = audit_dpo_pairs(
        pairs,
        en_centric_tokenizer,
        max_length=max_length,
        max_prompt_length=max_length,
        max_completion_length=max_length,
        eos_token_id=eos_token_id,
    )
    assert result.status == "PASS"
    assert result.collapsed_pair_count == 0
    assert result.collapsed_pair_fraction == 0.0


def test_identical_and_empty_dpo_pairs_fail_audit(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
) -> None:
    identical = DPOPreferencePair(
        pair_id="dup-en",
        language="en",
        prompt="Define label masking.",
        chosen="Mask prompt tokens with minus one hundred.",
        rejected="Mask prompt tokens with minus one hundred.",
    )
    empty_resp = DPOPreferencePair(
        pair_id="empty-bn",
        language="bn",
        prompt="সংক্ষিপ্ত উত্তর দিন।",
        chosen="সঠিক উত্তর।",
        rejected="",
    )

    truncated, result = audit_dpo_pairs([identical, empty_resp], en_centric_tokenizer)
    assert truncated[0].collapsed is True
    assert truncated[0].collapse_reason == "identical_response_ids"
    assert truncated[1].collapsed is True
    assert truncated[1].collapse_reason == "empty_response"
    assert result.status == "FAIL"
    assert result.collapsed_pair_count == 2
    assert result.collapsed_pair_fraction == 1.0
    assert result.collapsed_pair_ids == ["dup-en", "empty-bn"]


def test_run_gate0_preflight_pass_and_failure_modes(
    comparator_contract_path: Path,
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    sample_sft_examples: list[SFTExample],
    sample_dpo_pairs: list[DPOPreferencePair],
    disjoint_eval_splits: dict[str, list[str]],
) -> None:
    contract = load_comparator_contract(comparator_contract_path)
    assert contract.has_pinned_revisions() is True
    assert contract.base_model.repo_id == "Qwen/Qwen3-8B"
    assert contract.comparator_tokenizer_repo_id == "unsloth/gemma-3-4b-it"
    assert contract.comparator_tokenizer_revision_sha
    assert contract.comparator_tokenizer_sha

    # Clean fixtures pass with pinned revisions required against the repo contract.
    clean_report = run_gate0_preflight(
        contract=contract,
        tokenizer=en_centric_tokenizer,
        sft_examples=sample_sft_examples,
        dpo_pairs=sample_dpo_pairs,
        eval_splits=disjoint_eval_splits,
        require_pinned_revisions=True,
    )
    assert clean_report.status == "PASS"
    assert clean_report.revisions_pinned is True
    assert clean_report.sft_label_mask_audit.prompt_mask_fraction == 1.0
    assert clean_report.dpo_preflight.collapsed_pair_fraction == 0.0
    assert clean_report.decontamination.contaminated_rows == 0
    assert clean_report.blocking_reasons == []

    # Requiring pinned revisions fails against placeholder <PIN_...> SHAs.
    unpinned_contract = contract.model_copy(
        update={
            "base_model": contract.base_model.model_copy(
                update={
                    "revision_sha": "<PIN_EXACT_HF_COMMIT_SHA>",
                    "tokenizer_sha": "<PIN_EXACT_TOKENIZER_SHA>",
                }
            )
        }
    )
    assert unpinned_contract.has_pinned_revisions() is False
    unpinned_report = run_gate0_preflight(
        contract=unpinned_contract,
        tokenizer=en_centric_tokenizer,
        sft_examples=sample_sft_examples,
        dpo_pairs=sample_dpo_pairs,
        eval_splits=disjoint_eval_splits,
        require_pinned_revisions=True,
    )
    assert unpinned_report.status == "FAIL"
    assert unpinned_report.revisions_pinned is False
    assert any("pinned" in reason.lower() for reason in unpinned_report.blocking_reasons)

    # Strict 40-hex validation rejects short/branch refs and unpinned comparator SHAs.
    for bad_ref in ("main", "abc123", "a" * 39, "g" * 40):
        bad_base = contract.model_copy(
            update={"base_model": contract.base_model.model_copy(update={"revision_sha": bad_ref})}
        )
        assert bad_base.has_pinned_revisions() is False
    bad_comp = contract.model_copy(update={"comparator_tokenizer_revision_sha": "main"})
    assert bad_comp.has_pinned_revisions() is False
    bad_comp_tok = contract.model_copy(update={"comparator_tokenizer_sha": "not-a-sha"})
    assert bad_comp_tok.has_pinned_revisions() is False

    # Leaked 13-gram fails Gate 0 with contaminated_rows > 0.
    leaked_13gram = (
        "one two three four five six seven eight nine ten eleven twelve thirteen"
    )
    leaked_pair = sample_dpo_pairs[0].model_copy(
        update={"chosen": f"Response containing {leaked_13gram} verbatim."}
    )
    leaked_eval = {
        **disjoint_eval_splits,
        "leaky_eval": [f"Benchmark passage with {leaked_13gram} embedded inside."],
    }
    leaked_report = run_gate0_preflight(
        contract=contract,
        tokenizer=en_centric_tokenizer,
        sft_examples=sample_sft_examples,
        dpo_pairs=[leaked_pair, *sample_dpo_pairs[1:]],
        eval_splits=leaked_eval,
    )
    assert leaked_report.status == "FAIL"
    assert leaked_report.decontamination.contaminated_rows == 1
    assert leaked_report.decontamination.status == "FAIL"

    # Collapsed DPO pair fails Gate 0 with collapsed_pair_fraction > 0.0.
    collapsed_pair = sample_dpo_pairs[0].model_copy(
        update={"rejected": sample_dpo_pairs[0].chosen}
    )
    collapsed_report = run_gate0_preflight(
        contract=contract,
        tokenizer=en_centric_tokenizer,
        sft_examples=sample_sft_examples,
        dpo_pairs=[collapsed_pair, *sample_dpo_pairs[1:]],
        eval_splits=disjoint_eval_splits,
    )
    assert collapsed_report.status == "FAIL"
    assert collapsed_report.dpo_preflight.collapsed_pair_fraction > 0.0
    assert collapsed_report.dpo_preflight.status == "FAIL"


def test_gate0_cli_offline_smoke_writes_valid_report(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "gate0_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.data.gate0_preflight",
            "--contract",
            str(comparator_contract_path),
            "--offline-smoke",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["gate"] == "preflight"
    assert payload["status"] == "PASS"
    assert payload["sft_label_mask_audit"]["prompt_mask_fraction"] == 1.0
    assert payload["dpo_preflight"]["collapsed_pair_fraction"] == 0.0
    assert payload["decontamination"]["contaminated_rows"] == 0
