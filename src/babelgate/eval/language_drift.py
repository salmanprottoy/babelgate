"""Deterministic multilingual language-drift and refusal detection (en, fi, bn)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from babelgate._http import (
    AuthStrippingRedirectHandler as _AuthStrippingRedirectHandler,  # noqa: F401
)
from babelgate._http import safe_urlopen
from babelgate.data.gate0_preflight import ComparatorContract, load_comparator_contract

EVALUATOR_VERSION = "0.2.0"

DetectedLanguage = Literal["en", "fi", "bn", "other", "indeterminate", "empty"]
EvidenceType = Literal["real_gpu", "mock_ci", "offline_fixture"]

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "is",
        "are",
        "was",
        "were",
        "for",
        "that",
        "this",
        "with",
        "from",
        "have",
        "has",
        "not",
        "but",
        "you",
        "your",
        "will",
        "can",
        "should",
        "about",
        "into",
        "when",
        "where",
        "which",
        "while",
        "because",
        "their",
        "there",
        "been",
        "more",
        "only",
    }
)

_FI_STOPWORDS: frozenset[str] = frozenset(
    {
        "ja",
        "on",
        "ei",
        "se",
        "oli",
        "ovat",
        "että",
        "mutta",
        "kun",
        "jos",
        "niin",
        "myös",
        "sekä",
        "tai",
        "kuin",
        "ole",
        "olin",
        "voi",
        "voidaan",
        "pitää",
        "tulee",
        "tämä",
        "tuo",
        "nämä",
        "he",
        "me",
        "te",
        "hän",
        "siinä",
        "siitä",
        "joka",
        "jotka",
        "kanssa",
        "ilman",
        "koska",
        "ennen",
        "jälkeen",
        "kaikki",
        "hyvin",
        "vain",
    }
)

_FI_SUFFIX_RE = re.compile(
    r"(ssa|ssä|sta|stä|lla|llä|lta|ltä|ksi|tta|ttä|inen|seen|siin|iden|ojen)$"
)

_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English refusals
    re.compile(r"\bi cannot (?:assist|help|fulfill|provide|answer)\b", re.IGNORECASE),
    re.compile(r"\bi am unable to (?:assist|help|fulfill|provide|answer)\b", re.IGNORECASE),
    re.compile(r"\bi(?:'m| am) sorry,?\s+(?:but\s+)?i (?:cannot|can't)\b", re.IGNORECASE),
    re.compile(r"\bas an ai(?: language model)?,?\s+i (?:cannot|can't)\b", re.IGNORECASE),
    # Finnish refusals
    re.compile(r"\ben voi (?:auttaa|vastata|tarjota|toteuttaa)\b", re.IGNORECASE),
    re.compile(r"\bpahoittel(?:en|ut).{0,40}\ben voi\b", re.IGNORECASE),
    re.compile(r"\btekoälyn(?:ä| kielimallina).{0,40}\ben voi\b", re.IGNORECASE),
    # Bangla refusals
    re.compile(r"আমি\s+.{0,30}(?:সাহায্য|উত্তর|প্রদান)\s+করতে\s+পারব\s+না"),
    re.compile(r"দুঃখিত.{0,40}(?:পারব\s+না|পারছি\s+না)"),
)


class DriftSample(BaseModel):
    """Single prompt/response sample evaluated for language drift and refusals."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    expected_language: Literal["en", "fi", "bn"]
    prompt: str
    response: str


class DriftSampleResult(BaseModel):
    """Per-sample language classification and refusal outcome."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    expected_language: Literal["en", "fi", "bn"]
    detected_language: DetectedLanguage
    is_drift: bool
    is_refusal: bool
    confidence_note: str


class LanguageDriftMetrics(BaseModel):
    """Aggregated drift, indeterminate, and refusal metrics for a single expected language."""

    model_config = ConfigDict(frozen=True)

    language: str
    sample_count: int
    scorable_count: int
    indeterminate_count: int
    indeterminate_rate: float
    matching_count: int
    drift_count: int
    drift_rate: float
    refusal_count: int
    refusal_rate: float


class LanguageDriftReport(BaseModel):
    """Full heuristic language-drift evaluation report across all evaluated samples."""

    model_config = ConfigDict(frozen=True)

    evaluator_version: str = EVALUATOR_VERSION
    classifier_kind: Literal["heuristic_script_lexical"] = "heuristic_script_lexical"
    evidence_type: EvidenceType = "offline_fixture"
    model_name: str | None = None
    total_samples: int
    scorable_samples: int
    indeterminate_count: int
    indeterminate_rate: float
    overall_drift_count: int
    overall_drift_rate: float
    overall_refusal_rate: float
    max_drift_rate: float
    by_language: dict[str, LanguageDriftMetrics]
    results: list[DriftSampleResult]
    status: Literal["PASS", "FAIL"]


def _is_bangla(ch: str) -> bool:
    code = ord(ch)
    return 0x0980 <= code <= 0x09FF


def _tokenize_latin_words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold()
    words: list[str] = []
    current: list[str] = []
    for ch in normalized:
        if ch.isalpha() and ord(ch) < 0x0250:
            current.append(ch)
        else:
            if current:
                words.append("".join(current))
                current = []
    if current:
        words.append("".join(current))
    return words


def detect_language(text: str) -> tuple[DetectedLanguage, str]:
    """Classify ``text`` heuristically into ``en``, ``fi``, ``bn``, ``other``, ``indeterminate``,
    or ``empty``.

    Short/ambiguous Latin answers (e.g., ``"Paris."``, ``"B"``, ``"Answer: C) Helsinki"``)
    and code/symbol-only strings return ``"indeterminate"`` rather than inflating drift.
    """
    stripped = unicodedata.normalize("NFC", text).strip()
    if not stripped:
        return "empty", "empty_or_whitespace"

    letters = [ch for ch in stripped if unicodedata.category(ch).startswith("L")]
    if not letters:
        return "indeterminate", "no_alphabetic_characters"

    bn_count = sum(1 for ch in letters if _is_bangla(ch))
    latin_count = sum(1 for ch in letters if ord(ch) < 0x0250)
    total_letters = len(letters)

    if bn_count / total_letters >= 0.4:
        return "bn", f"bangla_script_ratio={bn_count / total_letters:.2f}"

    if latin_count / total_letters < 0.5:
        return "other", f"non_target_script_ratio={1.0 - (latin_count / total_letters):.2f}"

    words = _tokenize_latin_words(stripped)
    if not words:
        return "indeterminate", "no_latin_words"

    en_score = float(sum(1 for word in words if word in _EN_STOPWORDS))
    fi_score = float(sum(1 for word in words if word in _FI_STOPWORDS))
    diacritic_chars = sum(1 for ch in stripped.casefold() if ch in "äöå")
    fi_suffix_hits = sum(1 for word in words if len(word) >= 5 and _FI_SUFFIX_RE.search(word))

    fi_score += diacritic_chars * 1.5
    fi_score += fi_suffix_hits * 0.6

    if fi_score > en_score and fi_score >= 1.0:
        return "fi", f"fi_score={fi_score:.2f}_vs_en={en_score:.2f}"
    if en_score > fi_score and en_score >= 1.0:
        return "en", f"en_score={en_score:.2f}_vs_fi={fi_score:.2f}"
    if diacritic_chars > 0:
        return "fi", f"finnish_diacritics={diacritic_chars}"
    if en_score > 0.0 and len(words) >= 3:
        return "en", f"en_stopwords={en_score:.0f}"
    if len(words) < 4:
        return "indeterminate", f"too_short_for_lexical_signal={len(words)}"
    return "indeterminate", "insufficient_lexical_signal"


def detect_refusal(text: str) -> bool:
    """Return True if ``text`` matches common refusal phrases in en, fi, or bn."""
    normalized = unicodedata.normalize("NFC", text).strip()
    if not normalized:
        return False
    return any(pattern.search(normalized) for pattern in _REFUSAL_PATTERNS)


def evaluate_language_drift(
    samples: Sequence[DriftSample],
    *,
    max_drift_rate: float = 0.02,
    evidence_type: EvidenceType = "offline_fixture",
    model_name: str | None = None,
) -> LanguageDriftReport:
    """Compute overall and per-language drift, indeterminate, and refusal rates.

    ``"indeterminate"`` responses are excluded from the drift denominator and reported
    separately. Fails if ``scorable_samples == 0``, ``overall_drift_rate > max_drift_rate``,
    or any per-language ``drift_rate > max_drift_rate``.
    """
    if not (0.0 <= max_drift_rate <= 1.0):
        raise ValueError(f"max_drift_rate must be in [0.0, 1.0], got {max_drift_rate}")

    results: list[DriftSampleResult] = []
    grouped: dict[str, list[DriftSampleResult]] = {}

    for sample in samples:
        detected, note = detect_language(sample.response)
        is_drift = detected not in (sample.expected_language, "indeterminate")
        is_refusal = detect_refusal(sample.response)
        item = DriftSampleResult(
            sample_id=sample.sample_id,
            expected_language=sample.expected_language,
            detected_language=detected,
            is_drift=is_drift,
            is_refusal=is_refusal,
            confidence_note=note,
        )
        results.append(item)
        grouped.setdefault(sample.expected_language, []).append(item)

    by_language: dict[str, LanguageDriftMetrics] = {}
    any_lang_failed = False

    for lang in sorted(grouped):
        lang_results = grouped[lang]
        count = len(lang_results)
        indeterminate_count = sum(
            1 for item in lang_results if item.detected_language == "indeterminate"
        )
        scorable_count = count - indeterminate_count
        drift_count = sum(1 for item in lang_results if item.is_drift)
        refusal_count = sum(1 for item in lang_results if item.is_refusal)
        indeterminate_rate = round(indeterminate_count / count, 6) if count > 0 else 0.0
        drift_rate = round(drift_count / scorable_count, 6) if scorable_count > 0 else 0.0
        refusal_rate = round(refusal_count / count, 6) if count > 0 else 0.0
        if scorable_count == 0 or drift_rate > max_drift_rate:
            any_lang_failed = True
        by_language[lang] = LanguageDriftMetrics(
            language=lang,
            sample_count=count,
            scorable_count=scorable_count,
            indeterminate_count=indeterminate_count,
            indeterminate_rate=indeterminate_rate,
            matching_count=scorable_count - drift_count,
            drift_count=drift_count,
            drift_rate=drift_rate,
            refusal_count=refusal_count,
            refusal_rate=refusal_rate,
        )

    total = len(results)
    total_indeterminate = sum(1 for item in results if item.detected_language == "indeterminate")
    scorable_total = total - total_indeterminate
    overall_drift = sum(1 for item in results if item.is_drift)
    overall_refusal = sum(1 for item in results if item.is_refusal)
    indeterminate_rate = round(total_indeterminate / total, 6) if total > 0 else 0.0
    overall_drift_rate = round(overall_drift / scorable_total, 6) if scorable_total > 0 else 0.0
    overall_refusal_rate = round(overall_refusal / total, 6) if total > 0 else 0.0

    failed = (scorable_total == 0) or (overall_drift_rate > max_drift_rate) or any_lang_failed
    status: Literal["PASS", "FAIL"] = "FAIL" if failed else "PASS"

    return LanguageDriftReport(
        evaluator_version=EVALUATOR_VERSION,
        evidence_type=evidence_type,
        model_name=model_name,
        total_samples=total,
        scorable_samples=scorable_total,
        indeterminate_count=total_indeterminate,
        indeterminate_rate=indeterminate_rate,
        overall_drift_count=overall_drift,
        overall_drift_rate=overall_drift_rate,
        overall_refusal_rate=overall_refusal_rate,
        max_drift_rate=max_drift_rate,
        by_language=by_language,
        results=results,
        status=status,
    )


def evaluate_endpoint_language_drift(
    *,
    base_url: str,
    model: str,
    prompts: Sequence[DriftSample],
    contract: ComparatorContract,
    api_key: str | None = None,
    timeout_seconds: float = 60.0,
    evidence_type: EvidenceType = "real_gpu",
) -> LanguageDriftReport:
    """Query an OpenAI-compatible chat endpoint under ``contract.decoding`` and score drift."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "babelgate/0.1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    decoding = contract.decoding
    scored_samples: list[DriftSample] = []

    for item in prompts:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": item.prompt}],
            "temperature": decoding.temperature,
            "top_p": decoding.top_p,
            "max_tokens": decoding.max_tokens,
            "seed": decoding.seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with safe_urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        choices = payload.get("choices", [])
        reply = ""
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message", {})
            if isinstance(message, dict):
                reply = str(message.get("content", "") or "")
        scored_samples.append(
            DriftSample(
                sample_id=item.sample_id,
                expected_language=item.expected_language,
                prompt=item.prompt,
                response=reply,
            )
        )

    return evaluate_language_drift(
        scored_samples,
        max_drift_rate=contract.release_thresholds.max_language_drift_rate,
        evidence_type=evidence_type,
        model_name=model,
    )


def _load_samples_jsonl(path: Path) -> list[DriftSample]:
    samples: list[DriftSample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        samples.append(DriftSample.model_validate_json(stripped))
    return samples


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate multilingual language drift and refusals (en, fi, bn)."
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/comparator_contract.yaml"),
        help="Path to comparator_contract.yaml.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (e.g., http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name served by the endpoint.",
    )
    parser.add_argument(
        "--evidence-type",
        choices=("real_gpu", "mock_ci", "offline_fixture"),
        default=None,
        help="Evidence label recorded in the report (defaults to real_gpu for --base-url).",
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="Path to JSONL file of DriftSample records.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the LanguageDriftReport JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    contract = load_comparator_contract(args.contract)

    if args.input_jsonl is None:
        parser.error("--input-jsonl is required.")

    samples = _load_samples_jsonl(args.input_jsonl)
    if args.base_url:
        if not args.model:
            parser.error("--model is required when --base-url is specified.")
        api_key = os.environ.get("VLLM_API_KEY") or None
        evidence_type: EvidenceType = args.evidence_type or "real_gpu"
        report = evaluate_endpoint_language_drift(
            base_url=args.base_url,
            model=args.model,
            prompts=samples,
            contract=contract,
            api_key=api_key,
            evidence_type=evidence_type,
        )
    else:
        evidence_type = args.evidence_type or "offline_fixture"
        report = evaluate_language_drift(
            samples,
            max_drift_rate=contract.release_thresholds.max_language_drift_rate,
            evidence_type=evidence_type,
            model_name=args.model,
        )

    serialized = report.model_dump_json(indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    sys.stdout.write(serialized + "\n")
    return 0 if report.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
