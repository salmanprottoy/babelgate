"""Unit tests for multilingual tokenizer fertility auditing."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from babelgate.data.tokenizer_fertility import (
    OfflineMultilingualTokenizer,
    audit_tokenizer_fertility,
    compare_tokenizers,
    count_words,
    load_hf_tokenizer,
)


def test_count_words_preserves_bangla_combining_marks() -> None:
    assert count_words("বাংলাদেশ") == 1
    assert count_words("বাংলাদেশের প্রাকৃতিক সৌন্দর্য।") == 3
    assert count_words("“সহকারীর উত্তর” — অক্ষুণ্ণ!") == 3


def test_count_words_finnish_diacritics_and_english_punctuation() -> None:
    assert count_words("äiti syö jäätelöä.") == 3
    assert count_words("Järjestelmällisyydestänsä huolimatta, kyllä!") == 3
    assert count_words("Hello, world! (2026) — ready?") == 4
    assert count_words("   ... --- !!!  ") == 0
    assert count_words("") == 0


def test_fertility_higher_for_fi_and_bn_and_lower_bn_for_balanced(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    balanced_tokenizer: OfflineMultilingualTokenizer,
    multilingual_samples: dict[str, list[str]],
) -> None:
    en_report = audit_tokenizer_fertility(en_centric_tokenizer, multilingual_samples)
    bal_report = audit_tokenizer_fertility(balanced_tokenizer, multilingual_samples)

    assert en_report.languages["fi"].tokens_per_word > en_report.languages["en"].tokens_per_word
    assert en_report.languages["bn"].tokens_per_word > en_report.languages["en"].tokens_per_word
    assert bal_report.languages["bn"].tokens_per_word < en_report.languages["bn"].tokens_per_word
    assert en_report.languages["en"].fertility_ratio_vs_en == 1.0


def test_truncation_risk_and_blowup_warn_detection(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    balanced_tokenizer: OfflineMultilingualTokenizer,
    multilingual_samples: dict[str, list[str]],
) -> None:
    en_report = audit_tokenizer_fertility(
        en_centric_tokenizer,
        multilingual_samples,
        max_seq_len=30,
        blowup_threshold_ratio=3.0,
    )
    assert en_report.status == "WARN"
    assert "bn" in en_report.blowup_languages
    bn_stats = en_report.languages["bn"]
    assert bn_stats.fertility_ratio_vs_en is not None
    assert bn_stats.fertility_ratio_vs_en > 3.0
    assert bn_stats.truncation_risk_count > 0
    assert 0.0 < bn_stats.truncation_risk_rate <= 1.0

    # At a generous sequence length with balanced vocab, no blowup or truncation risk.
    bal_report = audit_tokenizer_fertility(
        balanced_tokenizer,
        multilingual_samples,
        max_seq_len=2048,
        blowup_threshold_ratio=3.0,
    )
    assert bal_report.status == "PASS"
    assert bal_report.blowup_languages == []
    for stats in bal_report.languages.values():
        assert stats.truncation_risk_count == 0
        assert stats.truncation_risk_rate == 0.0


def test_audit_tokenizer_fertility_validates_thresholds(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    multilingual_samples: dict[str, list[str]],
) -> None:
    with pytest.raises(ValueError, match="max_seq_len"):
        audit_tokenizer_fertility(en_centric_tokenizer, multilingual_samples, max_seq_len=0)
    with pytest.raises(ValueError, match="blowup_threshold_ratio"):
        audit_tokenizer_fertility(
            en_centric_tokenizer,
            multilingual_samples,
            blowup_threshold_ratio=0.0,
        )


def test_load_hf_tokenizer_stub_and_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _StubBackend:
        name_or_path = "stub/qwen-tokenizer"

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            ids = [10 + idx for idx, _ in enumerate(text.split())]
            if add_special_tokens:
                ids.append(2)
            return ids

    class _StubAutoTokenizer:
        @staticmethod
        def from_pretrained(
            repo_id: str,
            revision: str | None = None,
            trust_remote_code: bool = False,
        ) -> _StubBackend:
            captured["repo_id"] = repo_id
            captured["revision"] = revision
            captured["trust_remote_code"] = trust_remote_code
            return _StubBackend()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _StubAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    tok = load_hf_tokenizer("Qwen/Qwen3-8B", revision="abc123")
    assert tok.name_or_path == "stub/qwen-tokenizer"
    assert tok.encode("hello world") == [10, 11]
    assert tok.encode("hello world", add_special_tokens=True) == [10, 11, 2]
    assert captured == {
        "repo_id": "Qwen/Qwen3-8B",
        "revision": "abc123",
        "trust_remote_code": False,
    }

    # Simulate missing optional transformers dependency.
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="uv sync --extra hf"):
        load_hf_tokenizer("Qwen/Qwen3-8B")


def test_compare_tokenizers_and_offline_cli(
    en_centric_tokenizer: OfflineMultilingualTokenizer,
    balanced_tokenizer: OfflineMultilingualTokenizer,
    multilingual_samples: dict[str, list[str]],
    tmp_path: Path,
) -> None:
    comparison = compare_tokenizers(
        [en_centric_tokenizer, balanced_tokenizer],
        multilingual_samples,
    )
    assert set(comparison.keys()) == {
        "offline:english_centric",
        "offline:multilingual_balanced",
    }
    assert (
        comparison["offline:multilingual_balanced"].languages["bn"].tokens_per_word
        < comparison["offline:english_centric"].languages["bn"].tokens_per_word
    )

    out_file = tmp_path / "fertility.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.data.tokenizer_fertility",
            "--offline-fixture",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    stdout_payload = json.loads(proc.stdout)
    file_payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert set(stdout_payload.keys()) == {
        "offline:english_centric",
        "offline:multilingual_balanced",
    }
    assert stdout_payload["offline:english_centric"]["status"] == "WARN"
    assert "bn" in stdout_payload["offline:english_centric"]["blowup_languages"]
    assert stdout_payload["offline:multilingual_balanced"]["status"] == "PASS"
