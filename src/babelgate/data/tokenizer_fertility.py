"""Tokenizer fertility auditing for multilingual post-training (en, fi, bn)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from babelgate._http import (
    AuthStrippingRedirectHandler as _AuthStrippingRedirectHandler,  # noqa: F401
)
from babelgate._http import safe_urlopen

BELEBELE_CONFIGS: dict[str, str] = {
    "en": "eng_Latn",
    "fi": "fin_Latn",
    "bn": "ben_Beng",
}
_SAFE_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_SAFE_REV_RE = re.compile(r"^[A-Za-z0-9._-]+$")

VocabProfile = Literal["english_centric", "multilingual_balanced"]

DEFAULT_OFFLINE_SAMPLES: dict[str, list[str]] = {
    "en": [
        "Language models should follow instructions accurately across every target script.",
        "Always mask system and user prompt tokens before computing assistant cross-entropy loss.",
        "Preserve full assistant responses when truncating long preference pairs in DPO pipelines.",
        "Release checkpoints only after verifying shard hashes and running a clean load probe.",
    ],
    "fi": [
        (
            "Kielimallien tulisi noudattaa ohjeita tarkasti kaikilla kohdekielillä "
            "ilman kieliajelehtimista."
        ),
        (
            "Järjestelmällisyydestänsä huolimatta pitkät yhdyssanat hajottavat "
            "englanninkeskeisiä sanastoja."
        ),
        "Preferenssiparien typistäminen ei saa poistaa vastausehdotusten välistä merkityseroa.",
        "Tarkista aina mallin tiedostotiivisteet ennen julkaisemista tuotantoympäristöön.",
    ],
    "bn": [
        "ভাষা মডেলগুলোকে প্রতিটি লক্ষ্য ভাষায় সঠিকভাবে নির্দেশনা অনুসরণ করতে হবে।",
        "দীর্ঘ প্রশ্ন ছোট করার সময় সহকারীর সম্পূর্ণ উত্তর অক্ষুণ্ণ রাখা অত্যন্ত জরুরি।",
        "বাংলাদেশের প্রাকৃতিক সৌন্দর্য এবং সমৃদ্ধ সংস্কৃতি সারা বিশ্বে পরিচিত।",
        "চূড়ান্ত মডেল প্রকাশের আগে প্রতিটি ফাইল যাচাই করে নিশ্চিত করা উচিত।",
    ],
}


class TokenizerLike(Protocol):
    """Minimal tokenizer interface used by Gate 0 preflight and fertility audits."""

    @property
    def name_or_path(self) -> str: ...

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


class _HFTokenizerAdapter:
    """Thin adapter exposing a Hugging Face tokenizer as ``TokenizerLike``."""

    def __init__(self, backend: Any, fallback_name: str) -> None:
        self._backend = backend
        raw_name = getattr(backend, "name_or_path", None)
        self._name_or_path = str(raw_name) if raw_name else fallback_name

    @property
    def name_or_path(self) -> str:
        return self._name_or_path

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        encoded = self._backend.encode(text, add_special_tokens=add_special_tokens)
        return [int(token_id) for token_id in encoded]


def load_hf_tokenizer(
    repo_id: str,
    revision: str | None = None,
    *,
    trust_remote_code: bool = False,
) -> TokenizerLike:
    """Load a Hugging Face tokenizer lazily with ``trust_remote_code=False`` by default."""
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face 'transformers' is required for load_hf_tokenizer(). "
            "Install the optional extra with: uv sync --extra hf"
        ) from exc

    backend = AutoTokenizer.from_pretrained(
        repo_id,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    return _HFTokenizerAdapter(backend=backend, fallback_name=repo_id)


def _is_bangla_char(ch: str) -> bool:
    code = ord(ch)
    return 0x0980 <= code <= 0x09FF


def _is_bangla_combining_mark(ch: str) -> bool:
    code = ord(ch)
    return 0x09BE <= code <= 0x09CD or unicodedata.category(ch) in ("Mn", "Mc")


def _is_finnish_marker(ch: str) -> bool:
    return ch in "äöåÄÖÅ"


def _stable_token_id(piece: str, *, profile: VocabProfile) -> int:
    digest = hashlib.sha256(f"{profile}:{piece}".encode()).digest()
    return 100 + (int.from_bytes(digest[:4], "big") % 100_000)


class OfflineMultilingualTokenizer:
    """Deterministic offline tokenizer fixture modeling en/fi/bn fertility behavior.

    This fixture is strictly for CPU unit tests and CI preflight checks; it is NOT
    a substitute for real ``Qwen/Qwen3-8B`` or ``google/gemma-3-4b-it`` tokenizers.
    """

    def __init__(
        self,
        *,
        vocab_profile: VocabProfile = "english_centric",
        eos_token_id: int = 2,
        name_or_path: str | None = None,
    ) -> None:
        if vocab_profile not in ("english_centric", "multilingual_balanced"):
            raise ValueError(f"Unsupported vocab_profile: {vocab_profile!r}")
        self.vocab_profile: VocabProfile = vocab_profile
        self.eos_token_id = eos_token_id
        self._name_or_path = name_or_path or f"offline:{vocab_profile}"

    @property
    def name_or_path(self) -> str:
        return self._name_or_path

    def _split_piece(self, piece: str) -> list[str]:
        if not piece:
            return []

        if any(_is_bangla_char(ch) for ch in piece):
            if self.vocab_profile == "english_centric":
                # Simulate byte/code-point fragmentation of Indic scripts.
                return list(piece)
            # Simulate a larger multilingual vocabulary grouping base chars + vowel signs.
            clusters: list[str] = []
            current = ""
            for ch in piece:
                if current and _is_bangla_combining_mark(ch):
                    current += ch
                elif current:
                    clusters.append(current)
                    current = ch
                else:
                    current = ch
            if current:
                clusters.append(current)
            # Pair adjacent clusters to reflect subword merges in balanced vocabs.
            merged: list[str] = []
            for idx in range(0, len(clusters), 2):
                merged.append("".join(clusters[idx : idx + 2]))
            return merged

        has_finnish = any(_is_finnish_marker(ch) for ch in piece)
        if has_finnish or len(piece) >= 10:
            chunk_size = 4 if self.vocab_profile == "english_centric" else 6
            return [piece[i : i + chunk_size] for i in range(0, len(piece), chunk_size)]

        return [piece]

    def _tokenize_to_pieces(self, text: str) -> list[str]:
        normalized = unicodedata.normalize("NFC", text)
        pieces: list[str] = []
        for raw_word in normalized.split():
            buffer = ""
            for ch in raw_word:
                cat = unicodedata.category(ch)
                if cat.startswith(("P", "S")):
                    if buffer:
                        pieces.extend(self._split_piece(buffer))
                        buffer = ""
                    pieces.append(ch)
                else:
                    buffer += ch
            if buffer:
                pieces.extend(self._split_piece(buffer))
        return pieces

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        """Encode ``text`` into deterministic token IDs >= 100 (plus EOS if requested)."""
        pieces = self._tokenize_to_pieces(text)
        token_ids = [_stable_token_id(piece, profile=self.vocab_profile) for piece in pieces]
        if add_special_tokens:
            token_ids.append(self.eos_token_id)
        return token_ids


def count_words(text: str) -> int:
    """Count whitespace-delimited words while keeping Bangla combining marks intact."""
    normalized = unicodedata.normalize("NFC", text)
    word_count = 0
    for token in normalized.split():
        start = 0
        end = len(token)
        while start < end and unicodedata.category(token[start]).startswith(("P", "S")):
            start += 1
        while end > start and unicodedata.category(token[end - 1]).startswith(("P", "S")):
            end -= 1
        if end > start:
            word_count += 1
    return word_count


def _percentile(values: Sequence[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


class LanguageFertilityStats(BaseModel):
    """Per-language tokenizer fertility and truncation risk statistics."""

    model_config = ConfigDict(frozen=True)

    language: str
    sample_count: int
    total_words: int
    total_tokens: int
    tokens_per_word: float
    p50_tokens: float
    p95_tokens: float
    max_tokens: int
    truncation_risk_count: int
    truncation_risk_rate: float
    fertility_ratio_vs_en: float | None = None


class FertilityAuditReport(BaseModel):
    """Cross-language tokenizer fertility audit report."""

    model_config = ConfigDict(frozen=True)

    tokenizer_name: str
    max_seq_len: int
    blowup_threshold_ratio: float
    languages: dict[str, LanguageFertilityStats]
    blowup_languages: list[str]
    status: Literal["PASS", "WARN"]


def audit_tokenizer_fertility(
    tokenizer: TokenizerLike,
    samples_by_language: Mapping[str, Sequence[str]],
    *,
    max_seq_len: int = 2048,
    blowup_threshold_ratio: float = 3.0,
) -> FertilityAuditReport:
    """Measure tokens-per-word, sequence-length percentiles, and truncation risk."""
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    if blowup_threshold_ratio <= 0.0:
        raise ValueError(
            f"blowup_threshold_ratio must be > 0, got {blowup_threshold_ratio}"
        )

    raw_tpw: dict[str, float] = {}
    prelim: dict[str, LanguageFertilityStats] = {}

    for lang, samples in samples_by_language.items():
        token_lengths: list[int] = []
        total_words = 0
        total_tokens = 0
        truncation_risk_count = 0

        for sample in samples:
            token_ids = tokenizer.encode(sample, add_special_tokens=False)
            length = len(token_ids)
            token_lengths.append(length)
            total_tokens += length
            total_words += count_words(sample)
            if length > max_seq_len:
                truncation_risk_count += 1

        sample_count = len(samples)
        exact_tpw = (total_tokens / total_words) if total_words > 0 else 0.0
        raw_tpw[lang] = exact_tpw
        truncation_rate = (truncation_risk_count / sample_count) if sample_count > 0 else 0.0

        prelim[lang] = LanguageFertilityStats(
            language=lang,
            sample_count=sample_count,
            total_words=total_words,
            total_tokens=total_tokens,
            tokens_per_word=round(exact_tpw, 4),
            p50_tokens=round(_percentile(token_lengths, 50.0), 4),
            p95_tokens=round(_percentile(token_lengths, 95.0), 4),
            max_tokens=max(token_lengths, default=0),
            truncation_risk_count=truncation_risk_count,
            truncation_risk_rate=round(truncation_rate, 4),
        )

    en_tpw = raw_tpw.get("en", 0.0)
    languages: dict[str, LanguageFertilityStats] = {}
    blowup_languages: list[str] = []

    for lang, stats in prelim.items():
        if en_tpw > 0.0:
            exact_ratio = raw_tpw[lang] / en_tpw
            ratio: float | None = round(exact_ratio, 4)
            if lang != "en" and exact_ratio > blowup_threshold_ratio:
                blowup_languages.append(lang)
        else:
            ratio = None
        languages[lang] = stats.model_copy(update={"fertility_ratio_vs_en": ratio})

    blowup_languages.sort()
    status: Literal["PASS", "WARN"] = "WARN" if blowup_languages else "PASS"
    return FertilityAuditReport(
        tokenizer_name=tokenizer.name_or_path,
        max_seq_len=max_seq_len,
        blowup_threshold_ratio=blowup_threshold_ratio,
        languages=languages,
        blowup_languages=blowup_languages,
        status=status,
    )


def compare_tokenizers(
    tokenizers: Sequence[TokenizerLike],
    samples_by_language: Mapping[str, Sequence[str]],
    *,
    max_seq_len: int = 2048,
    blowup_threshold_ratio: float = 3.0,
) -> dict[str, FertilityAuditReport]:
    """Run fertility audits across multiple tokenizers on identical language slices."""
    return {
        tokenizer.name_or_path: audit_tokenizer_fertility(
            tokenizer,
            samples_by_language,
            max_seq_len=max_seq_len,
            blowup_threshold_ratio=blowup_threshold_ratio,
        )
        for tokenizer in tokenizers
    }


class _TokenizersJsonAdapter:
    """Thin adapter exposing a ``tokenizers.Tokenizer`` loaded from ``tokenizer.json``."""

    def __init__(
        self,
        backend: Any,
        *,
        name_or_path: str,
        revision: str,
        tokenizer_json_sha256: str,
    ) -> None:
        self._backend = backend
        self._name_or_path = name_or_path
        self.revision = revision
        self.tokenizer_json_sha256 = tokenizer_json_sha256

    @property
    def name_or_path(self) -> str:
        return self._name_or_path

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        encoding = self._backend.encode(text, add_special_tokens=add_special_tokens)
        return [int(token_id) for token_id in encoding.ids]


def _validate_hf_ref(repo_id: str, revision: str) -> None:
    if not _SAFE_REPO_RE.match(repo_id) or ".." in repo_id:
        raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r}")
    if not _SAFE_REV_RE.match(revision) or ".." in revision:
        raise ValueError(f"Invalid Hugging Face revision: {revision!r}")


def _verify_sha256(payload: bytes, expected_sha256: str, *, source: str) -> str:
    actual = hashlib.sha256(payload).hexdigest()
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {source}: expected {expected}, got {actual}."
        )
    return actual


def load_hf_tokenizer_from_json(
    repo_id: str,
    revision: str,
    *,
    cache_dir: Path | None = None,
    expected_sha256: str | None = None,
) -> TokenizerLike:
    """Download ``tokenizer.json`` at a pinned revision and load via ``tokenizers``.

    Avoids ``pickle`` and ``trust_remote_code`` entirely. Respects optional ``HF_TOKEN``
    and strips ``Authorization`` on cross-host redirects. When ``expected_sha256`` is
    provided, both cached and freshly downloaded bytes are verified before loading.
    """
    _validate_hf_ref(repo_id, revision)
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The 'tokenizers' package is required for load_hf_tokenizer_from_json(). "
            "Install with: uv sync --extra hf (or run via uv run --with tokenizers)."
        ) from exc

    base_cache = cache_dir if cache_dir is not None else Path(".cache/babelgate/tokenizers")
    safe_dir = base_cache / f"{repo_id.replace('/', '__')}__{revision[:12]}"
    local_path = safe_dir / "tokenizer.json"

    if local_path.exists():
        payload = local_path.read_bytes()
        if expected_sha256 is not None:
            digest = _verify_sha256(payload, expected_sha256, source=str(local_path))
        else:
            digest = hashlib.sha256(payload).hexdigest()
    else:
        url = f"https://huggingface.co/{repo_id}/resolve/{revision}/tokenizer.json"
        headers = {"User-Agent": "babelgate/0.1.0"}
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        request = urllib.request.Request(url, headers=headers)
        with safe_urlopen(request, timeout=60) as response:
            payload = response.read()
        if expected_sha256 is not None:
            digest = _verify_sha256(payload, expected_sha256, source=url)
        else:
            digest = hashlib.sha256(payload).hexdigest()
        safe_dir.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(payload)

    backend = Tokenizer.from_file(str(local_path))
    return _TokenizersJsonAdapter(
        backend,
        name_or_path=repo_id,
        revision=revision,
        tokenizer_json_sha256=digest,
    )


def fetch_belebele_samples(
    languages: Sequence[str] = ("en", "fi", "bn"),
    *,
    samples_per_language: int = 200,
) -> dict[str, list[str]]:
    """Fetch held-out passages from ``facebook/belebele`` via HF Datasets Server REST API."""
    if samples_per_language < 1:
        raise ValueError(f"samples_per_language must be >= 1, got {samples_per_language}")

    samples_by_language: dict[str, list[str]] = {}
    headers = {"User-Agent": "babelgate/0.1.0"}
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    for lang in languages:
        config = BELEBELE_CONFIGS.get(lang)
        if config is None:
            raise ValueError(f"Unsupported Belebele language code: {lang!r}")
        collected: list[str] = []
        offset = 0
        while len(collected) < samples_per_language:
            batch_len = min(100, samples_per_language - len(collected))
            params = urllib.parse.urlencode(
                {
                    "dataset": "facebook/belebele",
                    "config": config,
                    "split": "test",
                    "offset": offset,
                    "length": batch_len,
                }
            )
            url = f"https://datasets-server.huggingface.co/rows?{params}"
            request = urllib.request.Request(url, headers=headers)
            with safe_urlopen(request, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
            rows = data.get("rows", [])
            if not rows:
                break
            for item in rows:
                passage = str(item.get("row", {}).get("flores_passage", "")).strip()
                if passage:
                    collected.append(passage)
            offset += len(rows)
            if len(rows) < batch_len:
                break
        samples_by_language[lang] = collected[:samples_per_language]

    return samples_by_language


def _parse_model_spec(spec: str) -> tuple[str, str, str | None]:
    expected_sha256: str | None = None
    core = spec
    if "#" in spec:
        core, expected_sha256 = spec.split("#", 1)
        expected_sha256 = expected_sha256.strip() or None
    if "@" not in core:
        raise ValueError(
            "Expected pinned model spec '<repo_id>@<revision_sha>[#<tokenizer_json_sha256>]', "
            f"got {spec!r}"
        )
    repo_id, revision = core.split("@", 1)
    _validate_hf_ref(repo_id, revision)
    return repo_id, revision, expected_sha256


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit multilingual tokenizer fertility across en, fi, and bn."
    )
    parser.add_argument(
        "--offline-fixture",
        action="store_true",
        help="Compare deterministic offline english_centric vs multilingual_balanced fixtures.",
    )
    parser.add_argument(
        "--hf-models",
        nargs="+",
        default=None,
        help="Pinned Hugging Face specs '<repo_id>@<revision_sha>' for real tokenizer audits.",
    )
    parser.add_argument(
        "--belebele-samples",
        type=int,
        default=200,
        help="Number of facebook/belebele passages per language (used with --hf-models).",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="Maximum sequence length threshold for truncation risk reporting.",
    )
    parser.add_argument(
        "--blowup-threshold",
        type=float,
        default=3.0,
        help="Fertility ratio vs English above which a language triggers WARN.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON comparison report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.offline_fixture:
        tokenizers: list[TokenizerLike] = [
            OfflineMultilingualTokenizer(vocab_profile="english_centric"),
            OfflineMultilingualTokenizer(vocab_profile="multilingual_balanced"),
        ]
        reports = compare_tokenizers(
            tokenizers,
            DEFAULT_OFFLINE_SAMPLES,
            max_seq_len=args.max_seq_len,
            blowup_threshold_ratio=args.blowup_threshold,
        )
        payload: dict[str, Any] = {name: report.model_dump() for name, report in reports.items()}
    elif args.hf_models:
        specs = [_parse_model_spec(raw) for raw in args.hf_models]
        loaded_tokenizers: list[TokenizerLike] = []
        tokenizer_revisions: dict[str, dict[str, str]] = {}
        for repo_id, revision, expected_sha256 in specs:
            tok = load_hf_tokenizer_from_json(
                repo_id,
                revision,
                expected_sha256=expected_sha256,
            )
            loaded_tokenizers.append(tok)
            sha256 = str(getattr(tok, "tokenizer_json_sha256", ""))
            tokenizer_revisions[repo_id] = {
                "revision": revision,
                "tokenizer_json_sha256": sha256,
            }
        samples = fetch_belebele_samples(
            ("en", "fi", "bn"),
            samples_per_language=args.belebele_samples,
        )
        reports = compare_tokenizers(
            loaded_tokenizers,
            samples,
            max_seq_len=args.max_seq_len,
            blowup_threshold_ratio=args.blowup_threshold,
        )
        payload = {
            "evidence_type": "real_hf_tokenizer",
            "source_dataset": "facebook/belebele",
            "samples_per_language": {lang: len(rows) for lang, rows in samples.items()},
            "tokenizer_revisions": tokenizer_revisions,
            "reports": {name: report.model_dump() for name, report in reports.items()},
        }
    else:
        parser.error("Specify either --offline-fixture or --hf-models.")

    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    sys.stdout.write(serialized + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
