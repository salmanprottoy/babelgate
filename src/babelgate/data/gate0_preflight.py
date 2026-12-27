"""Gate 0 preflight checks: comparator contract, SFT label masking, and DPO pair integrity."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from babelgate.data.decontamination import DecontaminationReport, decontaminate_records
from babelgate.data.tokenizer_fertility import (
    DEFAULT_OFFLINE_SAMPLES,
    FertilityAuditReport,
    OfflineMultilingualTokenizer,
    TokenizerLike,
    audit_tokenizer_fertility,
)

IGNORE_INDEX: int = -100
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")

LanguageCode = Literal["en", "fi", "bn"]


class ChatMessage(BaseModel):
    """Single message in an SFT conversation."""

    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class SFTExample(BaseModel):
    """Supervised fine-tuning conversation example."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    language: LanguageCode
    messages: list[ChatMessage]


class EncodedSFTExample(BaseModel):
    """Tokenized SFT example with prompt/completion boundaries and loss labels."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    language: str
    input_ids: list[int]
    labels: list[int]
    prompt_token_count: int
    completion_token_count: int
    truncated_prompt_tokens: int


class LabelMaskAuditResult(BaseModel):
    """Audit result verifying 100% prompt masking and strict assistant supervision."""

    model_config = ConfigDict(frozen=True)

    example_count: int
    total_prompt_tokens: int
    masked_prompt_tokens: int
    prompt_mask_fraction: float
    total_completion_tokens: int
    supervised_completion_tokens: int
    violations: list[str]
    status: Literal["PASS", "FAIL"]


class DPOPreferencePair(BaseModel):
    """Preference optimization pair sharing a single prompt."""

    model_config = ConfigDict(frozen=True)

    pair_id: str
    language: LanguageCode
    prompt: str
    chosen: str
    rejected: str


class TruncatedDPOPair(BaseModel):
    """Tokenized DPO pair after response-preserving truncation."""

    model_config = ConfigDict(frozen=True)

    pair_id: str
    language: str
    prompt_ids: list[int]
    chosen_response_ids: list[int]
    rejected_response_ids: list[int]
    chosen_ids: list[int]
    rejected_ids: list[int]
    prompt_tokens_dropped: int
    chosen_tokens_dropped: int
    rejected_tokens_dropped: int
    collapsed: bool
    collapse_reason: str | None = None


class DPOPreflightResult(BaseModel):
    """Summary of DPO preference-pair integrity after truncation."""

    model_config = ConfigDict(frozen=True)

    pair_count: int
    collapsed_pair_count: int
    collapsed_pair_fraction: float
    collapsed_pair_ids: list[str]
    max_length: int
    max_prompt_length: int
    max_completion_length: int
    status: Literal["PASS", "FAIL"]


class BaseModelContract(BaseModel):
    """Pinned base model and tokenizer identity."""

    model_config = ConfigDict(frozen=True)

    repo_id: str
    revision_sha: str
    tokenizer_sha: str
    tokenizer_json_sha256: str | None = None


class DecodingContract(BaseModel):
    """Frozen decoding parameters shared across evaluated checkpoints."""

    model_config = ConfigDict(frozen=True)

    temperature: float
    top_p: float
    max_tokens: int
    seed: int


class SequenceBudgets(BaseModel):
    """Maximum token budgets for SFT and DPO preprocessing."""

    model_config = ConfigDict(frozen=True)

    max_seq_len: int
    max_prompt_length: int
    max_completion_length: int


class ReleaseThresholds(BaseModel):
    """Quantitative promotion thresholds across target and English slices."""

    model_config = ConfigDict(frozen=True)

    max_language_drift_rate: float
    max_english_regression_pp: float
    min_target_lang_gain_pp: float


class ComparatorContract(BaseModel):
    """Frozen comparator contract parsed from ``configs/comparator_contract.yaml``."""

    model_config = ConfigDict(frozen=True)

    contract_version: str
    base_model: BaseModelContract
    comparator_tokenizer_repo_id: str
    comparator_tokenizer_revision_sha: str | None = None
    comparator_tokenizer_sha: str | None = None
    comparator_tokenizer_json_sha256: str | None = None
    decoding: DecodingContract
    languages: list[str]
    benchmarks: list[str]
    deferred_benchmarks: list[str] = Field(default_factory=list)
    sequence_budgets: SequenceBudgets
    release_thresholds: ReleaseThresholds

    def has_pinned_revisions(self) -> bool:
        """Return True when base (and optional comparator) revisions are strict 40-hex SHAs."""
        required_shas = [self.base_model.revision_sha, self.base_model.tokenizer_sha]
        for optional_sha in (
            self.comparator_tokenizer_revision_sha,
            self.comparator_tokenizer_sha,
        ):
            if optional_sha is not None:
                required_shas.append(optional_sha)
        return all(_HEX40_RE.match(value.strip()) for value in required_shas)


class Gate0Report(BaseModel):
    """Aggregate Gate 0 preflight evidence artifact."""

    model_config = ConfigDict(frozen=True)

    gate: Literal["preflight"] = "preflight"
    contract_version: str
    base_model_repo_id: str
    revisions_pinned: bool
    tokenizer_name: str
    sft_label_mask_audit: LabelMaskAuditResult
    dpo_preflight: DPOPreflightResult
    decontamination: DecontaminationReport
    fertility: FertilityAuditReport
    blocking_reasons: list[str]
    status: Literal["PASS", "FAIL"]


def load_comparator_contract(path: Path) -> ComparatorContract:
    """Load and validate a comparator contract YAML using ``yaml.safe_load`` only."""
    raw_text = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in comparator contract: {path}")
    return ComparatorContract.model_validate(loaded)


def _render_prompt_prefix(messages: Sequence[ChatMessage]) -> str:
    parts = [f"<|im_start|>{message.role}\n{message.content}<|im_end|>\n" for message in messages]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def encode_sft_example(
    example: SFTExample,
    tokenizer: TokenizerLike,
    *,
    max_seq_len: int = 2048,
    eos_token_id: int = 2,
    ignore_index: int = IGNORE_INDEX,
) -> EncodedSFTExample:
    """Encode an SFT conversation while masking all prompt/header tokens with ``ignore_index``.

    If ``len(prompt_ids) + len(completion_ids) > max_seq_len``, prompt tokens are trimmed
    from the left before any assistant completion token is touched.
    """
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    if not example.messages or example.messages[-1].role != "assistant":
        raise ValueError(
            f"SFTExample {example.example_id!r} must end with an 'assistant' message."
        )

    prompt_text = _render_prompt_prefix(example.messages[:-1])
    target_content = example.messages[-1].content

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    completion_ids = tokenizer.encode(target_content, add_special_tokens=False) + [eos_token_id]

    if len(completion_ids) > max_seq_len:
        completion_ids = completion_ids[: max_seq_len - 1] + [eos_token_id]

    truncated_prompt_tokens = 0
    if len(prompt_ids) + len(completion_ids) > max_seq_len:
        prompt_budget = max(0, max_seq_len - len(completion_ids))
        truncated_prompt_tokens = len(prompt_ids) - prompt_budget
        prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []

    input_ids = prompt_ids + completion_ids
    labels = [ignore_index] * len(prompt_ids) + list(completion_ids)

    return EncodedSFTExample(
        example_id=example.example_id,
        language=example.language,
        input_ids=input_ids,
        labels=labels,
        prompt_token_count=len(prompt_ids),
        completion_token_count=len(completion_ids),
        truncated_prompt_tokens=truncated_prompt_tokens,
    )


def audit_sft_label_masking(
    encoded_batch: Sequence[EncodedSFTExample],
    *,
    ignore_index: int = IGNORE_INDEX,
) -> LabelMaskAuditResult:
    """Verify every encoded SFT example masks 100% of prompt tokens and supervises completion."""
    violations: list[str] = []
    total_prompt_tokens = 0
    masked_prompt_tokens = 0
    total_completion_tokens = 0
    supervised_completion_tokens = 0

    if not encoded_batch:
        violations.append("SFT batch is empty; label masking cannot be verified.")

    for example in encoded_batch:
        if len(example.input_ids) != len(example.labels):
            violations.append(
                f"{example.example_id}: length mismatch "
                f"(input_ids={len(example.input_ids)}, labels={len(example.labels)})."
            )
            continue

        if example.prompt_token_count < 0 or example.prompt_token_count > len(example.labels):
            violations.append(
                f"{example.example_id}: invalid prompt_token_count={example.prompt_token_count} "
                f"for sequence length {len(example.labels)}."
            )
            continue

        prompt_labels = example.labels[: example.prompt_token_count]
        completion_labels = example.labels[example.prompt_token_count :]
        completion_inputs = example.input_ids[example.prompt_token_count :]

        total_prompt_tokens += len(prompt_labels)
        masked_in_prompt = sum(1 for label in prompt_labels if label == ignore_index)
        masked_prompt_tokens += masked_in_prompt

        if masked_in_prompt != len(prompt_labels):
            leaked_count = len(prompt_labels) - masked_in_prompt
            violations.append(
                f"{example.example_id}: {leaked_count} prompt token(s) leaked into loss "
                f"(expected {ignore_index})."
            )

        if example.completion_token_count <= 0 or not completion_labels:
            violations.append(
                f"{example.example_id}: zero assistant completion tokens supervised."
            )
            continue

        if example.completion_token_count != len(completion_labels):
            violations.append(
                f"{example.example_id}: completion_token_count={example.completion_token_count} "
                f"does not match span length {len(completion_labels)}."
            )

        total_completion_tokens += len(completion_labels)
        matched_completion = sum(
            1
            for label, input_id in zip(completion_labels, completion_inputs, strict=True)
            if label == input_id and label != ignore_index
        )
        supervised_completion_tokens += matched_completion

        if matched_completion != len(completion_labels):
            violations.append(
                f"{example.example_id}: assistant completion labels do not match input_ids "
                f"({matched_completion}/{len(completion_labels)} exact supervised tokens)."
            )

    prompt_mask_fraction = (
        round(masked_prompt_tokens / total_prompt_tokens, 6)
        if total_prompt_tokens > 0
        else 1.0
    )
    status: Literal["PASS", "FAIL"] = "PASS" if not violations else "FAIL"
    return LabelMaskAuditResult(
        example_count=len(encoded_batch),
        total_prompt_tokens=total_prompt_tokens,
        masked_prompt_tokens=masked_prompt_tokens,
        prompt_mask_fraction=prompt_mask_fraction,
        total_completion_tokens=total_completion_tokens,
        supervised_completion_tokens=supervised_completion_tokens,
        violations=violations,
        status=status,
    )


def _cap_response(
    response_ids: list[int],
    cap: int,
    eos_token_id: int,
) -> tuple[list[int], int]:
    if len(response_ids) <= cap:
        return response_ids, 0
    dropped = len(response_ids) - cap
    if cap == 1:
        return [eos_token_id], dropped
    return response_ids[: cap - 1] + [eos_token_id], dropped


def truncate_dpo_pair_response_preserving(
    pair: DPOPreferencePair,
    tokenizer: TokenizerLike,
    *,
    max_length: int = 2048,
    max_prompt_length: int = 1024,
    max_completion_length: int = 1024,
    eos_token_id: int = 2,
    prompt_trim_side: Literal["left", "right"] = "left",
) -> TruncatedDPOPair:
    """Truncate a DPO pair by trimming prompt context before response tokens."""
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}")
    if max_prompt_length < 0:
        raise ValueError(f"max_prompt_length must be >= 0, got {max_prompt_length}")
    if max_completion_length < 1:
        raise ValueError(f"max_completion_length must be >= 1, got {max_completion_length}")

    raw_prompt_ids = tokenizer.encode(pair.prompt, add_special_tokens=False)
    raw_chosen_body = tokenizer.encode(pair.chosen, add_special_tokens=False)
    raw_rejected_body = tokenizer.encode(pair.rejected, add_special_tokens=False)

    raw_chosen_ids = raw_chosen_body + [eos_token_id] if raw_chosen_body else []
    raw_rejected_ids = raw_rejected_body + [eos_token_id] if raw_rejected_body else []

    completion_cap = min(max_completion_length, max_length - 1)
    chosen_resp, chosen_dropped = _cap_response(raw_chosen_ids, completion_cap, eos_token_id)
    rejected_resp, rejected_dropped = _cap_response(
        raw_rejected_ids, completion_cap, eos_token_id
    )

    max_resp_len = max(len(chosen_resp), len(rejected_resp))
    prompt_budget = min(max_prompt_length, max(0, max_length - max_resp_len))

    prompt_tokens_dropped = max(0, len(raw_prompt_ids) - prompt_budget)
    if prompt_budget == 0:
        prompt_ids: list[int] = []
    elif len(raw_prompt_ids) > prompt_budget:
        if prompt_trim_side == "left":
            prompt_ids = raw_prompt_ids[-prompt_budget:]
        else:
            prompt_ids = raw_prompt_ids[:prompt_budget]
    else:
        prompt_ids = raw_prompt_ids

    chosen_ids = prompt_ids + chosen_resp
    rejected_ids = prompt_ids + rejected_resp

    if not chosen_resp or not rejected_resp:
        collapsed = True
        collapse_reason: str | None = "empty_response"
    elif chosen_resp == rejected_resp:
        collapsed = True
        collapse_reason = "identical_response_ids"
    elif chosen_ids == rejected_ids:
        collapsed = True
        collapse_reason = "identical_sequence_ids"
    else:
        collapsed = False
        collapse_reason = None

    return TruncatedDPOPair(
        pair_id=pair.pair_id,
        language=pair.language,
        prompt_ids=prompt_ids,
        chosen_response_ids=chosen_resp,
        rejected_response_ids=rejected_resp,
        chosen_ids=chosen_ids,
        rejected_ids=rejected_ids,
        prompt_tokens_dropped=prompt_tokens_dropped,
        chosen_tokens_dropped=chosen_dropped,
        rejected_tokens_dropped=rejected_dropped,
        collapsed=collapsed,
        collapse_reason=collapse_reason,
    )


def audit_dpo_pairs(
    pairs: Sequence[DPOPreferencePair],
    tokenizer: TokenizerLike,
    *,
    max_length: int = 2048,
    max_prompt_length: int = 1024,
    max_completion_length: int = 1024,
    eos_token_id: int = 2,
    prompt_trim_side: Literal["left", "right"] = "left",
) -> tuple[list[TruncatedDPOPair], DPOPreflightResult]:
    """Truncate and audit DPO pairs, failing if any pair collapses."""
    truncated = [
        truncate_dpo_pair_response_preserving(
            pair,
            tokenizer,
            max_length=max_length,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            eos_token_id=eos_token_id,
            prompt_trim_side=prompt_trim_side,
        )
        for pair in pairs
    ]
    collapsed_ids = [pair.pair_id for pair in truncated if pair.collapsed]
    pair_count = len(truncated)
    collapsed_count = len(collapsed_ids)
    collapsed_fraction = (
        round(collapsed_count / pair_count, 6) if pair_count > 0 else 0.0
    )
    status: Literal["PASS", "FAIL"] = "PASS" if collapsed_count == 0 else "FAIL"
    result = DPOPreflightResult(
        pair_count=pair_count,
        collapsed_pair_count=collapsed_count,
        collapsed_pair_fraction=collapsed_fraction,
        collapsed_pair_ids=collapsed_ids,
        max_length=max_length,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        status=status,
    )
    return truncated, result


def _collect_decontam_items(
    sft_examples: Sequence[SFTExample],
    dpo_pairs: Sequence[DPOPreferencePair],
) -> list[tuple[str, list[str]]]:
    items: list[tuple[str, list[str]]] = []
    for example in sft_examples:
        items.append((f"sft:{example.example_id}", [msg.content for msg in example.messages]))
    for pair in dpo_pairs:
        items.append((f"dpo:{pair.pair_id}", [pair.prompt, pair.chosen, pair.rejected]))
    return items


def _collect_fertility_samples(
    sft_examples: Sequence[SFTExample],
    dpo_pairs: Sequence[DPOPreferencePair],
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for example in sft_examples:
        bucket = grouped.setdefault(example.language, [])
        bucket.extend(msg.content for msg in example.messages if msg.content.strip())
    for pair in dpo_pairs:
        bucket = grouped.setdefault(pair.language, [])
        bucket.extend(text for text in (pair.prompt, pair.chosen, pair.rejected) if text.strip())
    return grouped


def run_gate0_preflight(
    *,
    contract: ComparatorContract,
    tokenizer: TokenizerLike,
    sft_examples: Sequence[SFTExample],
    dpo_pairs: Sequence[DPOPreferencePair],
    eval_splits: Mapping[str, Sequence[str]],
    fertility_samples: Mapping[str, Sequence[str]] | None = None,
    ngram_size: int = 13,
    blowup_threshold_ratio: float = 3.0,
    eos_token_id: int = 2,
    require_pinned_revisions: bool = False,
) -> Gate0Report:
    """Execute all Gate 0 preflight audits and produce a structured report."""
    budgets = contract.sequence_budgets
    encoded_sft = [
        encode_sft_example(
            example,
            tokenizer,
            max_seq_len=budgets.max_seq_len,
            eos_token_id=eos_token_id,
        )
        for example in sft_examples
    ]
    sft_audit = audit_sft_label_masking(encoded_sft)

    _, dpo_audit = audit_dpo_pairs(
        dpo_pairs,
        tokenizer,
        max_length=budgets.max_seq_len,
        max_prompt_length=budgets.max_prompt_length,
        max_completion_length=budgets.max_completion_length,
        eos_token_id=eos_token_id,
    )

    decontam_items = _collect_decontam_items(sft_examples, dpo_pairs)
    _, decontam_report = decontaminate_records(
        decontam_items,
        eval_splits,
        text_extractor=lambda item: item[1],
        id_extractor=lambda item: item[0],
        ngram_size=ngram_size,
    )

    samples_for_fertility: Mapping[str, Sequence[str]] = (
        fertility_samples
        if fertility_samples is not None
        else _collect_fertility_samples(sft_examples, dpo_pairs)
    )
    fertility_report = audit_tokenizer_fertility(
        tokenizer,
        samples_for_fertility,
        max_seq_len=budgets.max_seq_len,
        blowup_threshold_ratio=blowup_threshold_ratio,
    )

    revisions_pinned = contract.has_pinned_revisions()
    blocking_reasons: list[str] = []
    if require_pinned_revisions and not revisions_pinned:
        blocking_reasons.append(
            "Comparator contract base_model revision_sha and tokenizer_sha must be pinned."
        )
    if sft_audit.status != "PASS":
        blocking_reasons.append("SFT label-mask audit failed.")
    if dpo_audit.status != "PASS":
        blocking_reasons.append("DPO preference pair collapse detected.")
    if decontam_report.status != "PASS":
        blocking_reasons.append("Train/eval decontamination leakage detected.")

    status: Literal["PASS", "FAIL"] = "PASS" if not blocking_reasons else "FAIL"
    return Gate0Report(
        contract_version=contract.contract_version,
        base_model_repo_id=contract.base_model.repo_id,
        revisions_pinned=revisions_pinned,
        tokenizer_name=tokenizer.name_or_path,
        sft_label_mask_audit=sft_audit,
        dpo_preflight=dpo_audit,
        decontamination=decontam_report,
        fertility=fertility_report,
        blocking_reasons=blocking_reasons,
        status=status,
    )


def write_gate0_report(report: Gate0Report, output_path: Path) -> Path:
    """Write ``report`` as deterministic formatted JSON and return ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path


def _offline_smoke_fixtures() -> (
    tuple[list[SFTExample], list[DPOPreferencePair], dict[str, list[str]]]
):
    sft_examples = [
        SFTExample(
            example_id="sft-en-001",
            language="en",
            messages=[
                ChatMessage(role="system", content="You are a concise multilingual assistant."),
                ChatMessage(role="user", content="Why do we mask prompt tokens during SFT?"),
                ChatMessage(
                    role="assistant",
                    content=(
                        "Masking prompt tokens ensures loss updates only assistant completions."
                    ),
                ),
            ],
        ),
        SFTExample(
            example_id="sft-fi-001",
            language="fi",
            messages=[
                ChatMessage(role="system", content="Olet tarkka monikielinen avustaja."),
                ChatMessage(role="user", content="Miksi kehote merkitään pois häviöstä?"),
                ChatMessage(
                    role="assistant",
                    content="Kehotteen peittäminen keskittää koulutuksen pelkästään vastaukseen.",
                ),
            ],
        ),
        SFTExample(
            example_id="sft-bn-001",
            language="bn",
            messages=[
                ChatMessage(role="system", content="আপনি একজন নির্ভুল বহুভাষী সহকারী।"),
                ChatMessage(role="user", content="প্রশিক্ষণের সময় প্রম্পট টোকেন বাদ দেওয়া হয় কেন?"),
                ChatMessage(
                    role="assistant",
                    content="এতে মডেল কেবল সহকারীর উত্তর থেকেই শেখে এবং অতিরিক্ত ত্রুটি কমে।",
                ),
            ],
        ),
    ]

    dpo_pairs = [
        DPOPreferencePair(
            pair_id="dpo-en-001",
            language="en",
            prompt="Explain response-preserving truncation in one sentence.",
            chosen=(
                "Trim older prompt tokens first so chosen and rejected responses stay intact."
            ),
            rejected="Just cut off the end of both sequences regardless of response length.",
        ),
        DPOPreferencePair(
            pair_id="dpo-fi-001",
            language="fi",
            prompt="Miten pitkät suomenkieliset kehotteet tulisi katkaista DPO-koulutuksessa?",
            chosen=(
                "Lyhennä ensin kehotteen alkua, jotta molemmat vastaukset säilyvät kokonaisina."
            ),
            rejected="Katkaise vastaus lopusta ja toivo että parit pysyvät erilaisina.",
        ),
        DPOPreferencePair(
            pair_id="dpo-bn-001",
            language="bn",
            prompt="বাংলা দীর্ঘ প্রম্পটের ক্ষেত্রে ডিপিও পেয়ার কীভাবে ছাঁটাই করা উচিত?",
            chosen="প্রথমে প্রম্পটের শুরুর অংশ ছাঁটাই করুন যাতে পছন্দের ও বর্জিত উত্তর অক্ষুণ্ণ থাকে।",
            rejected="সব সময় উত্তরের শেষ অংশ কেটে ফেলুন যদিও এতে দুটি উত্তর একই হয়ে যায়।",
        ),
    ]

    eval_splits: dict[str, list[str]] = {
        "belebele_eng_Latn": [
            (
                "Regional rail timetables are updated every autumn to coordinate freight "
                "corridors with commuter departures across northern terminals."
            )
        ],
        "belebele_fin_Latn": [
            (
                "Pohjoisen kirjaston digitaalinen arkisto avataan tutkijoille syksyllä "
                "uusien hakutyökalujen ja avoimien aineistojen valmistuttua."
            )
        ],
        "belebele_ben_Beng": [
            (
                "আগামী বর্ষা মৌসুমে নদীর তীরবর্তী জেলাগুলোতে আগাম সতর্কতা ব্যবস্থা আরও "
                "জোরদার করতে নতুন পর্যবেক্ষণ কেন্দ্র স্থাপন করা হবে।"
            )
        ],
    }

    return sft_examples, dpo_pairs, eval_splits


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Gate 0 preflight checks (label masking, DPO collapse, decontamination)."
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/comparator_contract.yaml"),
        help="Path to comparator_contract.yaml.",
    )
    parser.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Run Gate 0 on clean deterministic en/fi/bn offline fixtures.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/gate_records/m0_offline_preflight.json"),
        help="Path to write the Gate 0 JSON report.",
    )
    parser.add_argument(
        "--require-pinned-revisions",
        action="store_true",
        help="Fail Gate 0 if base_model revision_sha or tokenizer_sha are placeholders.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.offline_smoke:
        parser.error("Specify --offline-smoke for CPU-only M0 execution.")

    contract = load_comparator_contract(args.contract)
    tokenizer = OfflineMultilingualTokenizer(vocab_profile="english_centric")
    sft_examples, dpo_pairs, eval_splits = _offline_smoke_fixtures()

    report = run_gate0_preflight(
        contract=contract,
        tokenizer=tokenizer,
        sft_examples=sft_examples,
        dpo_pairs=dpo_pairs,
        eval_splits=eval_splits,
        fertility_samples=DEFAULT_OFFLINE_SAMPLES,
        require_pinned_revisions=args.require_pinned_revisions,
    )
    write_gate0_report(report, args.output)
    summary: dict[str, Any] = {
        "status": report.status,
        "output": str(args.output),
        "prompt_mask_fraction": report.sft_label_mask_audit.prompt_mask_fraction,
        "collapsed_pair_fraction": report.dpo_preflight.collapsed_pair_fraction,
        "contaminated_rows": report.decontamination.contaminated_rows,
        "fertility_status": report.fertility.status,
        "blowup_languages": report.fertility.blowup_languages,
        "revisions_pinned": report.revisions_pinned,
    }
    sys.stdout.write(f"{summary}\n")
    return 0 if report.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
