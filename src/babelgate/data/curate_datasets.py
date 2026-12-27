"""Dataset curation, deduplication, balancing, and Gate 0 verification (en, fi, bn)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from babelgate._http import safe_urlopen
from babelgate.data.decontamination import decontaminate_records, exact_text_hash
from babelgate.data.gate0_preflight import (
    ChatMessage,
    ComparatorContract,
    DPOPreferencePair,
    Gate0Report,
    LanguageCode,
    SFTExample,
    load_comparator_contract,
    run_gate0_preflight,
    truncate_dpo_pair_response_preserving,
)
from babelgate.data.tokenizer_fertility import (
    BELEBELE_CONFIGS,
    DEFAULT_OFFLINE_SAMPLES,
    OfflineMultilingualTokenizer,
    TokenizerLike,
    load_hf_tokenizer_from_json,
)

# Pinned ungated Hugging Face Hub dataset revisions verified during M1.
HUB_DATASET_REVISIONS: dict[str, str] = {
    "CohereLabs/aya_dataset": "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
    "trl-lib/ultrafeedback_binarized": "47124cb5778f5d50de1c7676a412828f3ea7c555",
    "Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered": (
        "78ab7005e6731281bf662c7f0cfd99ad54ad4f1d"
    ),
    "nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1": (
        "c79b929d504f6c2d003d2c7fe00aa5ae37a001b7"
    ),
    "facebook/belebele": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
    "CohereLabs/Global-MMLU": "0e619dbeb34206cd48705a1a0ea7fb21cae09993",
}

AYA_LANGUAGE_CODES: dict[LanguageCode, str] = {
    "en": "eng",
    "fi": "fin",
    "bn": "ben",
}

UNAVAILABLE_HUB_SOURCES: list[dict[str, str]] = [
    {
        "repo_id": "gsarti/flores_101",
        "reason": "HF Datasets Server returned HTTP 501 (not indexed for REST pagination).",
    },
    {
        "repo_id": "facebook/flores",
        "reason": "Gated repository (HTTP 401 without accepted terms / HF_TOKEN).",
    },
    {
        "repo_id": "openlanguagedata/flores_plus",
        "reason": "Gated repository (HTTP 401 without accepted terms / HF_TOKEN).",
    },
    {
        "repo_id": "CohereLabs/Global-MMLU (fi)",
        "reason": "No Finnish ('fi') config available in Global-MMLU; only 'en' and 'bn' indexed.",
    },
]


class SourceProvenance(BaseModel):
    """Provenance metadata for a single dataset source used during curation."""

    model_config = ConfigDict(frozen=True)

    repo_id: str
    revision_sha: str
    split: str
    languages_covered: list[str]
    rows_fetched: dict[str, int]
    notes: str | None = None


class CurationSummary(BaseModel):
    """Aggregate summary of dataset normalization, filtering, and provenance."""

    model_config = ConfigDict(frozen=True)

    evidence_type: Literal["offline_fixture", "real_hub"]
    output_dir: str
    sft_total_rows: int
    sft_rows_by_language: dict[str, int]
    dpo_total_rows: int
    dpo_rows_by_language: dict[str, int]
    duplicates_removed: int
    contaminated_rows_removed: int
    collapsed_dpo_pairs_removed: int
    eval_splits_indexed: dict[str, int]
    sources: list[SourceProvenance]
    unavailable_sources: list[dict[str, str]]


class CuratedBundle(BaseModel):
    """Normalized SFT, DPO, and held-out eval bundle alongside curation provenance."""

    model_config = ConfigDict(frozen=True)

    sft_examples: list[SFTExample]
    dpo_pairs: list[DPOPreferencePair]
    eval_splits: dict[str, list[str]]
    summary: CurationSummary


def deduplicate_sft_examples(examples: Sequence[SFTExample]) -> tuple[list[SFTExample], int]:
    """Remove duplicate SFT examples based on normalized message-content hashes."""
    seen: set[str] = set()
    kept: list[SFTExample] = []
    dropped = 0
    for example in examples:
        if not example.messages or example.messages[-1].role != "assistant":
            dropped += 1
            continue
        if not example.messages[-1].content.strip():
            dropped += 1
            continue
        digest = exact_text_hash("\n".join(msg.content for msg in example.messages))
        if digest in seen:
            dropped += 1
            continue
        seen.add(digest)
        kept.append(example)
    return kept, dropped


def deduplicate_dpo_pairs(
    pairs: Sequence[DPOPreferencePair],
) -> tuple[list[DPOPreferencePair], int]:
    """Remove duplicate or degenerate (empty / raw-identical) DPO preference pairs."""
    seen: set[str] = set()
    kept: list[DPOPreferencePair] = []
    dropped = 0
    for pair in pairs:
        if not pair.prompt.strip() or not pair.chosen.strip() or not pair.rejected.strip():
            dropped += 1
            continue
        if pair.chosen.strip() == pair.rejected.strip():
            dropped += 1
            continue
        digest = exact_text_hash(f"{pair.prompt}\n{pair.chosen}\n{pair.rejected}")
        if digest in seen:
            dropped += 1
            continue
        seen.add(digest)
        kept.append(pair)
    return kept, dropped


def balance_by_language[T](
    items: Sequence[T],
    *,
    language_fn: Callable[[T], str],
    max_per_language: int,
) -> list[T]:
    """Cap items per language deterministically in input order."""
    if max_per_language < 1:
        raise ValueError(f"max_per_language must be >= 1, got {max_per_language}")
    counts: dict[str, int] = {}
    balanced: list[T] = []
    for item in items:
        lang = language_fn(item)
        current = counts.get(lang, 0)
        if current >= max_per_language:
            continue
        counts[lang] = current + 1
        balanced.append(item)
    return balanced


def _count_by_language[T](items: Sequence[T], language_fn: Callable[[T], str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        lang = language_fn(item)
        counts[lang] = counts.get(lang, 0) + 1
    return dict(sorted(counts.items()))


def curate_and_verify(
    *,
    contract: ComparatorContract,
    tokenizer: TokenizerLike,
    sft_examples: Sequence[SFTExample],
    dpo_pairs: Sequence[DPOPreferencePair],
    eval_splits: Mapping[str, Sequence[str]],
    sources: Sequence[SourceProvenance],
    evidence_type: Literal["offline_fixture", "real_hub"],
    output_dir: Path,
    max_sft_per_language: int = 150,
    max_dpo_per_language: int = 150,
    ngram_size: int = 13,
    require_pinned_revisions: bool = False,
    unavailable_sources: Sequence[dict[str, str]] = (),
    fertility_samples: Mapping[str, Sequence[str]] | None = None,
) -> tuple[CuratedBundle, Gate0Report]:
    """Deduplicate, decontaminate, filter collapsed DPO pairs, balance, and run Gate 0."""
    dedup_sft, sft_dups = deduplicate_sft_examples(sft_examples)
    dedup_dpo, dpo_dups = deduplicate_dpo_pairs(dpo_pairs)
    duplicates_removed = sft_dups + dpo_dups

    clean_sft, sft_decontam = decontaminate_records(
        dedup_sft,
        eval_splits,
        text_extractor=lambda ex: [msg.content for msg in ex.messages],
        id_extractor=lambda ex: ex.example_id,
        ngram_size=ngram_size,
    )
    clean_dpo, dpo_decontam = decontaminate_records(
        dedup_dpo,
        eval_splits,
        text_extractor=lambda pair: [pair.prompt, pair.chosen, pair.rejected],
        id_extractor=lambda pair: pair.pair_id,
        ngram_size=ngram_size,
    )
    contaminated_removed = sft_decontam.contaminated_rows + dpo_decontam.contaminated_rows

    budgets = contract.sequence_budgets
    non_collapsed_dpo: list[DPOPreferencePair] = []
    collapsed_removed = 0
    for pair in clean_dpo:
        truncated = truncate_dpo_pair_response_preserving(
            pair,
            tokenizer,
            max_length=budgets.max_seq_len,
            max_prompt_length=budgets.max_prompt_length,
            max_completion_length=budgets.max_completion_length,
        )
        if truncated.collapsed:
            collapsed_removed += 1
        else:
            non_collapsed_dpo.append(pair)

    balanced_sft = balance_by_language(
        clean_sft,
        language_fn=lambda ex: ex.language,
        max_per_language=max_sft_per_language,
    )
    balanced_dpo = balance_by_language(
        non_collapsed_dpo,
        language_fn=lambda pair: pair.language,
        max_per_language=max_dpo_per_language,
    )

    gate0_report = run_gate0_preflight(
        contract=contract,
        tokenizer=tokenizer,
        sft_examples=balanced_sft,
        dpo_pairs=balanced_dpo,
        eval_splits=eval_splits,
        fertility_samples=fertility_samples,
        ngram_size=ngram_size,
        require_pinned_revisions=require_pinned_revisions,
    )

    summary = CurationSummary(
        evidence_type=evidence_type,
        output_dir=str(output_dir),
        sft_total_rows=len(balanced_sft),
        sft_rows_by_language=_count_by_language(balanced_sft, lambda ex: ex.language),
        dpo_total_rows=len(balanced_dpo),
        dpo_rows_by_language=_count_by_language(balanced_dpo, lambda pair: pair.language),
        duplicates_removed=duplicates_removed,
        contaminated_rows_removed=contaminated_removed,
        collapsed_dpo_pairs_removed=collapsed_removed,
        eval_splits_indexed={name: len(rows) for name, rows in eval_splits.items()},
        sources=list(sources),
        unavailable_sources=list(unavailable_sources),
    )
    bundle = CuratedBundle(
        sft_examples=balanced_sft,
        dpo_pairs=balanced_dpo,
        eval_splits={name: list(rows) for name, rows in eval_splits.items()},
        summary=summary,
    )
    return bundle, gate0_report


def write_curated_jsonl(bundle: CuratedBundle, output_dir: Path) -> None:
    """Write curated SFT/DPO JSONL splits and provenance metadata under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft_train.jsonl"
    dpo_path = output_dir / "dpo_train.jsonl"
    prov_path = output_dir / "provenance.json"

    sft_lines = [example.model_dump_json() for example in bundle.sft_examples]
    dpo_lines = [pair.model_dump_json() for pair in bundle.dpo_pairs]

    sft_path.write_text("\n".join(sft_lines) + ("\n" if sft_lines else ""), encoding="utf-8")
    dpo_path.write_text("\n".join(dpo_lines) + ("\n" if dpo_lines else ""), encoding="utf-8")
    prov_path.write_text(bundle.summary.model_dump_json(indent=2) + "\n", encoding="utf-8")


def write_gate0_curation_report(
    report: Gate0Report,
    summary: CurationSummary,
    output_path: Path,
) -> Path:
    """Write Gate 0 report combined with curation provenance metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = report.model_dump()
    payload["evidence_type"] = summary.evidence_type
    payload["curation_provenance"] = summary.model_dump()
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def _hub_headers() -> dict[str, str]:
    headers = {"User-Agent": "babelgate/0.1.0"}
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    return headers


def _fetch_datasets_server(
    endpoint: Literal["rows", "filter"],
    *,
    dataset: str,
    config: str,
    split: str,
    limit: int,
    where: str | None = None,
    timeout: int = 45,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    offset = 0
    headers = _hub_headers()
    while len(collected) < limit:
        batch_len = min(100, limit - len(collected))
        params: dict[str, str | int] = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": batch_len,
        }
        if where is not None:
            params["where"] = where
        url = f"https://datasets-server.huggingface.co/{endpoint}?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(url, headers=headers)
        with safe_urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item.get("row")
            if isinstance(row, dict):
                collected.append(row)
        offset += len(rows)
        if len(rows) < batch_len:
            break
    return collected[:limit]


def _extract_chat_pair(
    chosen_msgs: Any,
    rejected_msgs: Any,
    *,
    fallback_prompt: str = "",
) -> tuple[str, str, str] | None:
    if not isinstance(chosen_msgs, list) or not isinstance(rejected_msgs, list):
        return None
    prompt_text = fallback_prompt.strip()
    chosen_reply = ""
    rejected_reply = ""

    for msg in chosen_msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", ""))
        content = str(msg.get("content", "")).strip()
        if role == "user" and not prompt_text and content:
            prompt_text = content
        elif role == "assistant" and content:
            chosen_reply = content

    for msg in rejected_msgs:
        if not isinstance(msg, dict):
            continue
        if str(msg.get("role", "")) == "assistant":
            content = str(msg.get("content", "")).strip()
            if content:
                rejected_reply = content

    if not prompt_text or not chosen_reply or not rejected_reply:
        return None
    return prompt_text, chosen_reply, rejected_reply


def fetch_hub_datasets(
    *,
    max_sft_per_language: int = 150,
    max_dpo_per_language: int = 150,
    eval_samples_per_split: int = 200,
) -> tuple[
    list[SFTExample],
    list[DPOPreferencePair],
    dict[str, list[str]],
    list[SourceProvenance],
]:
    """Fetch real ungated SFT, DPO, and eval splits via HF Datasets Server REST API."""
    # Fetch slightly more than target so dedup / decontam / collapse filtering keep balanced sets.
    sft_fetch_cap = max(max_sft_per_language + 50, int(max_sft_per_language * 1.3))
    dpo_fetch_cap = max(max_dpo_per_language + 50, int(max_dpo_per_language * 1.3))

    sft_examples: list[SFTExample] = []
    aya_counts: dict[str, int] = {}
    for lang, aya_code in AYA_LANGUAGE_CODES.items():
        rows = _fetch_datasets_server(
            "filter",
            dataset="CohereLabs/aya_dataset",
            config="default",
            split="train",
            where=f'"language_code"=\'{aya_code}\'',
            limit=sft_fetch_cap,
        )
        added = 0
        for idx, row in enumerate(rows):
            prompt = str(row.get("inputs", "")).strip()
            target = str(row.get("targets", "")).strip()
            if not prompt or not target:
                continue
            sft_examples.append(
                SFTExample(
                    example_id=f"aya-{lang}-{idx:04d}",
                    language=lang,
                    messages=[
                        ChatMessage(role="user", content=prompt),
                        ChatMessage(role="assistant", content=target),
                    ],
                )
            )
            added += 1
        aya_counts[lang] = added

    sources: list[SourceProvenance] = [
        SourceProvenance(
            repo_id="CohereLabs/aya_dataset",
            revision_sha=HUB_DATASET_REVISIONS["CohereLabs/aya_dataset"],
            split="train",
            languages_covered=list(aya_counts.keys()),
            rows_fetched=aya_counts,
            notes="Human-annotated multilingual instruction dataset (eng/fin/ben).",
        )
    ]

    dpo_pairs: list[DPOPreferencePair] = []

    # English DPO pairs from trl-lib/ultrafeedback_binarized.
    uf_rows = _fetch_datasets_server(
        "rows",
        dataset="trl-lib/ultrafeedback_binarized",
        config="default",
        split="train",
        limit=dpo_fetch_cap,
    )
    en_dpo_added = 0
    for idx, row in enumerate(uf_rows):
        parsed = _extract_chat_pair(row.get("chosen"), row.get("rejected"))
        if parsed is None:
            continue
        prompt, chosen, rejected = parsed
        dpo_pairs.append(
            DPOPreferencePair(
                pair_id=f"uf-en-{idx:04d}",
                language="en",
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
            )
        )
        en_dpo_added += 1
    sources.append(
        SourceProvenance(
            repo_id="trl-lib/ultrafeedback_binarized",
            revision_sha=HUB_DATASET_REVISIONS["trl-lib/ultrafeedback_binarized"],
            split="train",
            languages_covered=["en"],
            rows_fetched={"en": en_dpo_added},
            notes="English preference pairs.",
        )
    )

    # Finnish DPO pairs from Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered.
    fi_rows = _fetch_datasets_server(
        "rows",
        dataset="Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered",
        config="default",
        split="train",
        limit=dpo_fetch_cap,
    )
    fi_dpo_added = 0
    for idx, row in enumerate(fi_rows):
        prompt = str(row.get("instruction", "")).strip()
        chosen = str(row.get("response_accepted", "")).strip()
        rejected = str(row.get("response_rejected", "")).strip()
        if not prompt or not chosen or not rejected:
            continue
        dpo_pairs.append(
            DPOPreferencePair(
                pair_id=f"fi-uf-{idx:04d}",
                language="fi",
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
            )
        )
        fi_dpo_added += 1
    sources.append(
        SourceProvenance(
            repo_id="Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered",
            revision_sha=HUB_DATASET_REVISIONS[
                "Finnish-NLP/ultrafeedback_deepl_sft_dpo_filtered"
            ],
            split="train",
            languages_covered=["fi"],
            rows_fetched={"fi": fi_dpo_added},
            notes="Public DeepL-translated Finnish UltraFeedback preference pairs.",
        )
    )

    # Bangla DPO pairs from nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1.
    bn_rows = _fetch_datasets_server(
        "filter",
        dataset="nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1",
        config="default",
        split="train",
        where='"language"=\'bn\'',
        limit=dpo_fetch_cap,
    )
    bn_dpo_added = 0
    for idx, row in enumerate(bn_rows):
        parsed = _extract_chat_pair(
            row.get("chosen"),
            row.get("rejected"),
            fallback_prompt=str(row.get("input", "")),
        )
        if parsed is None:
            continue
        prompt, chosen, rejected = parsed
        dpo_pairs.append(
            DPOPreferencePair(
                pair_id=f"muf-bn-{idx:04d}",
                language="bn",
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
            )
        )
        bn_dpo_added += 1
    sources.append(
        SourceProvenance(
            repo_id="nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1",
            revision_sha=HUB_DATASET_REVISIONS[
                "nthakur/multilingual-ultrafeedback-binarized-dpo-v0.1"
            ],
            split="train",
            languages_covered=["bn"],
            rows_fetched={"bn": bn_dpo_added},
            notes="Public translated Bangla UltraFeedback preference pairs.",
        )
    )

    # Held-out evaluation splits for decontamination indexing.
    eval_splits: dict[str, list[str]] = {}
    belebele_counts: dict[str, int] = {}
    for belebele_lang, config in BELEBELE_CONFIGS.items():
        rows = _fetch_datasets_server(
            "rows",
            dataset="facebook/belebele",
            config=config,
            split="test",
            limit=eval_samples_per_split,
        )
        texts = [
            " ".join(
                part
                for part in (
                    str(row.get("flores_passage", "")).strip(),
                    str(row.get("question", "")).strip(),
                )
                if part
            )
            for row in rows
        ]
        filtered = [text for text in texts if text]
        eval_splits[f"belebele_{config}"] = filtered
        belebele_counts[belebele_lang] = len(filtered)
    sources.append(
        SourceProvenance(
            repo_id="facebook/belebele",
            revision_sha=HUB_DATASET_REVISIONS["facebook/belebele"],
            split="test",
            languages_covered=list(belebele_counts.keys()),
            rows_fetched=belebele_counts,
            notes="Held-out reading comprehension split indexed for decontamination.",
        )
    )

    mmlu_counts: dict[str, int] = {}
    for mmlu_lang in ("en", "bn"):
        rows = _fetch_datasets_server(
            "rows",
            dataset="CohereLabs/Global-MMLU",
            config=mmlu_lang,
            split="test",
            limit=eval_samples_per_split,
        )
        texts = [str(row.get("question", "")).strip() for row in rows]
        filtered = [text for text in texts if text]
        eval_splits[f"global_mmlu_full_{mmlu_lang}"] = filtered
        mmlu_counts[mmlu_lang] = len(filtered)
    sources.append(
        SourceProvenance(
            repo_id="CohereLabs/Global-MMLU",
            revision_sha=HUB_DATASET_REVISIONS["CohereLabs/Global-MMLU"],
            split="test",
            languages_covered=list(mmlu_counts.keys()),
            rows_fetched=mmlu_counts,
            notes="Held-out MMLU split indexed for decontamination (no 'fi' config exists).",
        )
    )

    return sft_examples, dpo_pairs, eval_splits, sources


def build_offline_fixture_inputs() -> (
    tuple[
        list[SFTExample],
        list[DPOPreferencePair],
        dict[str, list[str]],
        list[SourceProvenance],
    ]
):
    """Build deterministic zero-network en/fi/bn curation fixtures for CPU CI tests."""
    sft_examples = [
        SFTExample(
            example_id="off-sft-en-1",
            language="en",
            messages=[
                ChatMessage(role="system", content="You are a concise multilingual assistant."),
                ChatMessage(role="user", content="Explain why label masking matters in SFT."),
                ChatMessage(
                    role="assistant",
                    content="Masking prompt tokens keeps gradients focused on assistant responses.",
                ),
            ],
        ),
        SFTExample(
            example_id="off-sft-fi-1",
            language="fi",
            messages=[
                ChatMessage(role="system", content="Olet tarkka monikielinen avustaja."),
                ChatMessage(role="user", content="Miksi kehotteen peittäminen on tärkeää?"),
                ChatMessage(
                    role="assistant",
                    content="Se ohjaa häviön vain mallin tuottamaan vastaukseen.",
                ),
            ],
        ),
        SFTExample(
            example_id="off-sft-bn-1",
            language="bn",
            messages=[
                ChatMessage(role="system", content="আপনি একজন নির্ভুল বহুভাষী সহকারী।"),
                ChatMessage(role="user", content="এসএফটিতে প্রম্পট মাস্কিং কেন প্রয়োজন?"),
                ChatMessage(
                    role="assistant",
                    content="এটি নিশ্চিত করে যে মডেল কেবল সহকারীর উত্তর থেকেই শেখে।",
                ),
            ],
        ),
    ]
    dpo_pairs = [
        DPOPreferencePair(
            pair_id="off-dpo-en-1",
            language="en",
            prompt="How should long prompts be truncated for DPO?",
            chosen="Trim the oldest prompt context before touching either response.",
            rejected="Truncate from the end of both responses equally.",
        ),
        DPOPreferencePair(
            pair_id="off-dpo-fi-1",
            language="fi",
            prompt="Miten pitkät kehotteet katkaistaan DPO-parissa?",
            chosen="Poista ensin kehotteen alkua, jotta molemmat vastaukset säilyvät.",
            rejected="Katkaise vastaukset lopusta ilman tarkistusta.",
        ),
        DPOPreferencePair(
            pair_id="off-dpo-bn-1",
            language="bn",
            prompt="ডিপিও পেয়ারে দীর্ঘ প্রম্পট কীভাবে ছাঁটাই করতে হয়?",
            chosen="উত্তর অক্ষুণ্ণ রেখে প্রথমে প্রম্পটের শুরুর অংশ ছাঁটাই করুন।",
            rejected="উত্তরের শেষ অংশ কেটে ফেলুন যা পেয়ার ভেঙে দেয়।",
        ),
    ]
    eval_splits: dict[str, list[str]] = {
        "belebele_eng_Latn": [
            (
                "Coastal ferry operators revised winter schedules to accommodate stronger "
                "winds along the outer archipelago routes."
            )
        ],
        "belebele_fin_Latn": [
            (
                "Merentutkimuslaitos julkaisi uuden raportin Itämeren pintaveden "
                "lämpötilojen pitkäaikaisista muutoksista."
            )
        ],
        "belebele_ben_Beng": [
            (
                "আবহাওয়া অধিদপ্তর জানিয়েছে যে উপকূলীয় অঞ্চলে আগামী সপ্তাহে হালকা "
                "বৃষ্টিপাতের সম্ভাবনা রয়েছে।"
            )
        ],
    }
    sources = [
        SourceProvenance(
            repo_id="offline:babelgate-fixture",
            revision_sha="offline-deterministic",
            split="fixture",
            languages_covered=["en", "fi", "bn"],
            rows_fetched={"en": 2, "fi": 2, "bn": 2},
            notes="Deterministic offline fixture for CI only; not real training data.",
        )
    ]
    return sft_examples, dpo_pairs, eval_splits, sources


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Curate en/fi/bn SFT & DPO datasets and execute Gate 0 preflight."
    )
    parser.add_argument(
        "--mode",
        choices=("offline-fixture", "hub"),
        default="offline-fixture",
        help="Use deterministic offline fixtures or fetch real ungated HF Hub datasets.",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/comparator_contract.yaml"),
        help="Path to comparator_contract.yaml.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/local/curated"),
        help="Directory for gitignored curated JSONL splits.",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("artifacts/gate_records/gate0_report.json"),
        help="Path for Gate 0 report + curation provenance JSON.",
    )
    parser.add_argument(
        "--max-sft-per-language",
        type=int,
        default=150,
        help="Maximum curated SFT examples per language.",
    )
    parser.add_argument(
        "--max-dpo-per-language",
        type=int,
        default=150,
        help="Maximum curated DPO preference pairs per language.",
    )
    parser.add_argument(
        "--eval-samples-per-split",
        type=int,
        default=200,
        help="Rows fetched per held-out evaluation split for decontamination indexing.",
    )
    parser.add_argument(
        "--require-pinned-revisions",
        action="store_true",
        help="Require pinned HF SHAs in comparator_contract.yaml (always on in hub mode).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    contract = load_comparator_contract(args.contract)

    if args.mode == "offline-fixture":
        tokenizer: TokenizerLike = OfflineMultilingualTokenizer(vocab_profile="english_centric")
        sft_examples, dpo_pairs, eval_splits, sources = build_offline_fixture_inputs()
        evidence_type: Literal["offline_fixture", "real_hub"] = "offline_fixture"
        unavailable: list[dict[str, str]] = []
        fertility_samples: Mapping[str, Sequence[str]] | None = DEFAULT_OFFLINE_SAMPLES
        require_pinned = args.require_pinned_revisions
    else:
        tokenizer = load_hf_tokenizer_from_json(
            contract.base_model.repo_id,
            contract.base_model.revision_sha,
            expected_sha256=contract.base_model.tokenizer_json_sha256,
        )
        sft_examples, dpo_pairs, eval_splits, sources = fetch_hub_datasets(
            max_sft_per_language=args.max_sft_per_language,
            max_dpo_per_language=args.max_dpo_per_language,
            eval_samples_per_split=args.eval_samples_per_split,
        )
        evidence_type = "real_hub"
        unavailable = UNAVAILABLE_HUB_SOURCES
        fertility_samples = None
        require_pinned = True

    bundle, report = curate_and_verify(
        contract=contract,
        tokenizer=tokenizer,
        sft_examples=sft_examples,
        dpo_pairs=dpo_pairs,
        eval_splits=eval_splits,
        sources=sources,
        evidence_type=evidence_type,
        output_dir=args.output_dir,
        max_sft_per_language=args.max_sft_per_language,
        max_dpo_per_language=args.max_dpo_per_language,
        require_pinned_revisions=require_pinned,
        unavailable_sources=unavailable,
        fertility_samples=fertility_samples,
    )
    write_curated_jsonl(bundle, args.output_dir)
    write_gate0_curation_report(report, bundle.summary, args.output_report)

    output_summary = {
        "status": report.status,
        "evidence_type": evidence_type,
        "revisions_pinned": report.revisions_pinned,
        "sft_rows_by_language": bundle.summary.sft_rows_by_language,
        "dpo_rows_by_language": bundle.summary.dpo_rows_by_language,
        "duplicates_removed": bundle.summary.duplicates_removed,
        "contaminated_rows_removed": bundle.summary.contaminated_rows_removed,
        "collapsed_dpo_pairs_removed": bundle.summary.collapsed_dpo_pairs_removed,
        "prompt_mask_fraction": report.sft_label_mask_audit.prompt_mask_fraction,
        "collapsed_pair_fraction": report.dpo_preflight.collapsed_pair_fraction,
        "contaminated_rows": report.decontamination.contaminated_rows,
        "fertility_status": report.fertility.status,
        "blowup_languages": report.fertility.blowup_languages,
        "output_report": str(args.output_report),
    }
    sys.stdout.write(f"{json.dumps(output_summary, indent=2)}\n")
    return 0 if report.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
