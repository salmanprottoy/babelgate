"""Unit tests for SFT assistant-only -100 label masking audits."""

from __future__ import annotations

import pytest

from babelgate.data.gate0_preflight import (
    IGNORE_INDEX,
    ChatMessage,
    EncodedSFTExample,
    SFTExample,
    audit_sft_label_masking,
    encode_sft_example,
)
from babelgate.data.tokenizer_fertility import OfflineMultilingualTokenizer


def test_single_turn_sft_masks_100_percent_of_prompt_across_en_fi_bn(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    sample_sft_examples: list[SFTExample],
) -> None:
    encoded = [
        encode_sft_example(ex, en_centric_tokenizer, max_seq_len=2048, eos_token_id=2)
        for ex in sample_sft_examples
    ]
    for item in encoded:
        assert item.prompt_token_count > 0
        assert item.completion_token_count > 0
        assert item.truncated_prompt_tokens == 0
        assert item.labels[: item.prompt_token_count] == [IGNORE_INDEX] * item.prompt_token_count
        assert (
            item.labels[item.prompt_token_count :]
            == item.input_ids[item.prompt_token_count :]
        )
        assert item.input_ids[-1] == 2
        assert item.labels[-1] == 2

    audit = audit_sft_label_masking(encoded)
    assert audit.status == "PASS"
    assert audit.prompt_mask_fraction == 1.0
    assert audit.masked_prompt_tokens == audit.total_prompt_tokens
    assert audit.supervised_completion_tokens == audit.total_completion_tokens
    assert audit.violations == []


def test_multiturn_conversation_masks_all_prior_turns(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
) -> None:
    example = SFTExample(
        example_id="multiturn-fi-1",
        language="fi",
        messages=[
            ChatMessage(role="system", content="Olet avulias suomenkielinen avustaja."),
            ChatMessage(role="user", content="Mikä on Suomen pääkaupunki?"),
            ChatMessage(role="assistant", content="Suomen pääkaupunki on Helsinki."),
            ChatMessage(role="user", content="Kerro siitä yksi fakta."),
            ChatMessage(role="assistant", content="Helsinki sijaitsee Suomenlahden rannalla."),
        ],
    )
    encoded = encode_sft_example(example, en_centric_tokenizer, eos_token_id=2)
    final_completion = en_centric_tokenizer.encode(
        "Helsinki sijaitsee Suomenlahden rannalla.",
        add_special_tokens=False,
    ) + [2]

    assert encoded.completion_token_count == len(final_completion)
    assert encoded.labels[: encoded.prompt_token_count] == (
        [IGNORE_INDEX] * encoded.prompt_token_count
    )
    assert encoded.labels[encoded.prompt_token_count :] == final_completion

    audit = audit_sft_label_masking([encoded])
    assert audit.status == "PASS"
    assert audit.prompt_mask_fraction == 1.0


def test_long_prompt_trims_prompt_first_preserving_assistant_supervision(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
) -> None:
    long_user = " ".join(["pitkäyhdyssana"] * 40)
    target = "Lyhyt ja tarkka vastaus."
    example = SFTExample(
        example_id="long-prompt-fi",
        language="fi",
        messages=[
            ChatMessage(role="system", content="Olet tiivis avustaja."),
            ChatMessage(role="user", content=long_user),
            ChatMessage(role="assistant", content=target),
        ],
    )
    expected_completion = en_centric_tokenizer.encode(target, add_special_tokens=False) + [2]
    max_seq_len = len(expected_completion) + 12

    encoded = encode_sft_example(
        example,
        en_centric_tokenizer,
        max_seq_len=max_seq_len,
        eos_token_id=2,
    )
    assert len(encoded.input_ids) == max_seq_len
    assert encoded.truncated_prompt_tokens > 0
    assert encoded.completion_token_count == len(expected_completion)
    assert encoded.labels[encoded.prompt_token_count :] == expected_completion
    assert encoded.labels[: encoded.prompt_token_count] == (
        [IGNORE_INDEX] * encoded.prompt_token_count
    )

    audit = audit_sft_label_masking([encoded])
    assert audit.status == "PASS"
    assert audit.prompt_mask_fraction == 1.0


def test_leaked_prompt_token_fails_audit(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    sample_sft_examples: list[SFTExample],
) -> None:
    encoded = encode_sft_example(sample_sft_examples[0], en_centric_tokenizer)
    leaked_labels = list(encoded.labels)
    leaked_labels[0] = encoded.input_ids[0]
    corrupted = encoded.model_copy(update={"labels": leaked_labels})

    audit = audit_sft_label_masking([corrupted])
    assert audit.status == "FAIL"
    assert audit.prompt_mask_fraction < 1.0
    assert any("leaked" in msg.lower() for msg in audit.violations)


def test_zero_supervision_and_length_mismatch_fail_audit() -> None:
    all_masked = EncodedSFTExample(
        example_id="zero-sup",
        language="en",
        input_ids=[101, 102, 103, 2],
        labels=[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
        prompt_token_count=4,
        completion_token_count=0,
        truncated_prompt_tokens=0,
    )
    zero_audit = audit_sft_label_masking([all_masked])
    assert zero_audit.status == "FAIL"
    assert any("zero assistant completion" in msg.lower() for msg in zero_audit.violations)

    mismatched = EncodedSFTExample(
        example_id="len-mismatch",
        language="en",
        input_ids=[101, 102, 103, 2],
        labels=[IGNORE_INDEX, IGNORE_INDEX, 103],
        prompt_token_count=2,
        completion_token_count=2,
        truncated_prompt_tokens=0,
    )
    mismatch_audit = audit_sft_label_masking([mismatched])
    assert mismatch_audit.status == "FAIL"
    assert any("length mismatch" in msg.lower() for msg in mismatch_audit.violations)

    empty_audit = audit_sft_label_masking([])
    assert empty_audit.status == "FAIL"


def test_encode_sft_example_requires_assistant_final_message(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
) -> None:
    bad_example = SFTExample(
        example_id="bad-final-role",
        language="en",
        messages=[ChatMessage(role="user", content="No assistant reply here.")],
    )
    with pytest.raises(ValueError, match="assistant"):
        encode_sft_example(bad_example, en_centric_tokenizer)
