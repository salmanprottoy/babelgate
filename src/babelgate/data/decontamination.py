"""Exact-hash and n-gram train/eval decontamination for multilingual corpora."""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict


def normalize_text(text: str) -> str:
    """Normalize text for leakage matching across Latin and Bangla scripts.

    Applies NFC normalization and case folding, replaces punctuation and symbol
    characters with spaces while preserving letters, numbers, and combining marks
    (``Mn``/``Mc``), and collapses consecutive whitespace.
    """
    folded = unicodedata.normalize("NFC", text).casefold()
    chars: list[str] = []
    for ch in folded:
        cat = unicodedata.category(ch)
        if cat.startswith(("L", "N", "M")):
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def exact_text_hash(text: str) -> str:
    """Return the SHA-256 hex digest of normalized ``text``."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Extract normalized word ``n``-grams; returns an empty set if shorter than ``n``."""
    if n < 1:
        raise ValueError(f"ngram_size must be >= 1, got {n}")
    tokens = normalize_text(text).split()
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


class DecontaminationMatch(BaseModel):
    """Single detected overlap between a training record and an evaluation split."""

    model_config = ConfigDict(frozen=True)

    record_id: str
    eval_split: str
    match_type: Literal["exact", "ngram"]
    detail: str


class DecontaminationReport(BaseModel):
    """Summary of exact-hash and n-gram decontamination against evaluation splits."""

    model_config = ConfigDict(frozen=True)

    ngram_size: int
    total_train_rows: int
    retained_rows: int
    contaminated_rows: int
    exact_match_count: int
    ngram_match_count: int
    eval_splits_indexed: dict[str, int]
    matches: list[DecontaminationMatch]
    status: Literal["PASS", "FAIL"]


class EvalLeakageIndex:
    """In-memory exact-hash and word n-gram index over held-out evaluation splits."""

    def __init__(
        self,
        eval_splits: Mapping[str, Sequence[str]],
        *,
        ngram_size: int = 13,
    ) -> None:
        if ngram_size < 1:
            raise ValueError(f"ngram_size must be >= 1, got {ngram_size}")
        self._ngram_size = ngram_size
        self._exact_hashes: dict[str, str] = {}
        self._ngrams: dict[tuple[str, ...], str] = {}
        self.eval_split_counts: dict[str, int] = {}

        for split_name, texts in eval_splits.items():
            self.eval_split_counts[split_name] = len(texts)
            for text in texts:
                normalized = normalize_text(text)
                if not normalized:
                    continue
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                self._exact_hashes.setdefault(digest, split_name)
                tokens = normalized.split()
                if len(tokens) >= ngram_size:
                    for i in range(len(tokens) - ngram_size + 1):
                        self._ngrams.setdefault(tuple(tokens[i : i + ngram_size]), split_name)

    @property
    def ngram_size(self) -> int:
        return self._ngram_size

    def check_text(self, text: str, *, record_id: str = "") -> DecontaminationMatch | None:
        """Return a ``DecontaminationMatch`` if ``text`` overlaps any indexed eval split."""
        normalized = normalize_text(text)
        if not normalized:
            return None

        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        exact_split = self._exact_hashes.get(digest)
        if exact_split is not None:
            return DecontaminationMatch(
                record_id=record_id,
                eval_split=exact_split,
                match_type="exact",
                detail=f"exact_hash:{digest[:16]}",
            )

        tokens = normalized.split()
        if len(tokens) >= self._ngram_size:
            for i in range(len(tokens) - self._ngram_size + 1):
                gram = tuple(tokens[i : i + self._ngram_size])
                gram_split = self._ngrams.get(gram)
                if gram_split is not None:
                    gram_digest = hashlib.sha256(" ".join(gram).encode("utf-8")).hexdigest()
                    return DecontaminationMatch(
                        record_id=record_id,
                        eval_split=gram_split,
                        match_type="ngram",
                        detail=f"ngram:{self._ngram_size}:{gram_digest[:16]}",
                    )

        return None


def decontaminate_records[T](
    train_records: Sequence[T],
    eval_splits: Mapping[str, Sequence[str]],
    *,
    text_extractor: Callable[[T], str | Sequence[str]],
    id_extractor: Callable[[T], str] | None = None,
    ngram_size: int = 13,
) -> tuple[list[T], DecontaminationReport]:
    """Filter out training records sharing exact hashes or n-grams with eval splits.

    When ``text_extractor`` returns multiple fields for a record, every field is checked
    and the record is counted at most once if any field leaks.
    """
    index = EvalLeakageIndex(eval_splits, ngram_size=ngram_size)
    clean_records: list[T] = []
    matches: list[DecontaminationMatch] = []
    exact_match_count = 0
    ngram_match_count = 0

    for idx, record in enumerate(train_records):
        record_id = id_extractor(record) if id_extractor is not None else str(idx)
        extracted = text_extractor(record)
        fields = [extracted] if isinstance(extracted, str) else list(extracted)

        row_match: DecontaminationMatch | None = None
        for field in fields:
            found = index.check_text(field, record_id=record_id)
            if found is None:
                continue
            if found.match_type == "exact":
                row_match = found
                break
            if row_match is None:
                row_match = found

        if row_match is None:
            clean_records.append(record)
        else:
            matches.append(row_match)
            if row_match.match_type == "exact":
                exact_match_count += 1
            else:
                ngram_match_count += 1

    contaminated_rows = len(matches)
    status: Literal["PASS", "FAIL"] = "PASS" if contaminated_rows == 0 else "FAIL"
    report = DecontaminationReport(
        ngram_size=ngram_size,
        total_train_rows=len(train_records),
        retained_rows=len(clean_records),
        contaminated_rows=contaminated_rows,
        exact_match_count=exact_match_count,
        ngram_match_count=ngram_match_count,
        eval_splits_indexed=dict(index.eval_split_counts),
        matches=matches,
        status=status,
    )
    return clean_records, report


def decontaminate_texts(
    train_texts: Sequence[str],
    eval_splits: Mapping[str, Sequence[str]],
    *,
    ngram_size: int = 13,
) -> tuple[list[str], DecontaminationReport]:
    """Filter out training strings sharing exact hashes or n-grams with eval splits."""
    return decontaminate_records(
        train_texts,
        eval_splits,
        text_extractor=lambda text: text,
        ngram_size=ngram_size,
    )
