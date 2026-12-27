"""Unit tests for multilingual tokenizer fertility auditing."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import types
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from babelgate.data.tokenizer_fertility import (
    OfflineMultilingualTokenizer,
    audit_tokenizer_fertility,
    compare_tokenizers,
    count_words,
    fetch_belebele_samples,
    load_hf_tokenizer,
    load_hf_tokenizer_from_json,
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


def test_load_hf_tokenizer_from_json_validation_and_stub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    valid_rev = "b968826d9c46dd6066d109eabc6255188de91218"
    with pytest.raises(ValueError, match="repo_id"):
        load_hf_tokenizer_from_json("../evil/repo", valid_rev, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="repo_id"):
        load_hf_tokenizer_from_json("no-slash", valid_rev, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="revision"):
        load_hf_tokenizer_from_json("Qwen/Qwen3-8B", "main/../../x", cache_dir=tmp_path)

    # Pre-populate cache so zero network calls occur.
    cached_dir = tmp_path / f"Qwen__Qwen3-8B__{valid_rev[:12]}"
    cached_dir.mkdir(parents=True)
    raw_bytes = b'{"model": {"type": "BPE"}}'
    (cached_dir / "tokenizer.json").write_bytes(raw_bytes)
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()

    class _StubEncoding:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    class _StubFastTokenizer:
        @staticmethod
        def from_file(path: str) -> _StubFastTokenizer:
            assert Path(path) == cached_dir / "tokenizer.json"
            return _StubFastTokenizer()

        def encode(self, text: str, *, add_special_tokens: bool = False) -> _StubEncoding:
            ids = [100 + i for i, _ in enumerate(text.split())]
            if add_special_tokens:
                ids.append(2)
            return _StubEncoding(ids)

    fake_tokenizers = types.ModuleType("tokenizers")
    fake_tokenizers.Tokenizer = _StubFastTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)

    tok = load_hf_tokenizer_from_json(
        "Qwen/Qwen3-8B",
        valid_rev,
        cache_dir=tmp_path,
        expected_sha256=expected_sha,
    )
    assert tok.name_or_path == "Qwen/Qwen3-8B"
    assert tok.encode("hello world") == [100, 101]
    assert tok.encode("hello world", add_special_tokens=True) == [100, 101, 2]
    assert tok.revision == valid_rev
    assert tok.tokenizer_json_sha256 == expected_sha

    # Cached file fails loudly when expected_sha256 does not match.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_hf_tokenizer_from_json(
            "Qwen/Qwen3-8B",
            valid_rev,
            cache_dir=tmp_path,
            expected_sha256="0" * 64,
        )

    # Fresh download fails loudly and never writes mismatched bytes to cache.
    dl_dir = tmp_path / "fresh_dl"

    class _MockBytesResp(io.BytesIO):
        def __enter__(self) -> _MockBytesResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(
        "babelgate.data.tokenizer_fertility.safe_urlopen",
        lambda request, timeout=60: _MockBytesResp(b'{"tampered": true}'),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_hf_tokenizer_from_json(
            "Qwen/Qwen3-8B",
            valid_rev,
            cache_dir=dl_dir,
            expected_sha256=expected_sha,
        )
    assert not (dl_dir / f"Qwen__Qwen3-8B__{valid_rev[:12]}" / "tokenizer.json").exists()

    # Redirect handler strips Authorization cross-host, keeps it same-host.
    from babelgate.data.tokenizer_fertility import _AuthStrippingRedirectHandler

    handler = _AuthStrippingRedirectHandler()
    req = urllib.request.Request(
        "https://huggingface.co/Qwen/Qwen3-8B/resolve/main/tokenizer.json",
        headers={"Authorization": "Bearer hf_secret"},
    )
    cross = handler.redirect_request(
        req, None, 302, "Found", {}, "https://cas-bridge.xethub.hf.co/obj"
    )
    assert cross is not None
    assert cross.get_header("Authorization") is None
    same = handler.redirect_request(
        req, None, 302, "Found", {}, "https://huggingface.co/other/path"
    )
    assert same is not None
    assert same.get_header("Authorization") == "Bearer hf_secret"

    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(RuntimeError, match="uv sync --extra hf"):
        load_hf_tokenizer_from_json("Qwen/Qwen3-8B", valid_rev, cache_dir=tmp_path)


def test_fetch_belebele_samples_validation_and_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="samples_per_language"):
        fetch_belebele_samples(("en",), samples_per_language=0)
    with pytest.raises(ValueError, match="Unsupported Belebele"):
        fetch_belebele_samples(("de",), samples_per_language=2)

    class _MockResponse(io.BytesIO):
        def __enter__(self) -> _MockResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_urlopen(request: urllib.request.Request, timeout: int = 30) -> _MockResponse:
        assert "facebook%2Fbelebele" in request.full_url
        payload = {
            "rows": [
                {"row": {"flores_passage": "First sample passage."}},
                {"row": {"flores_passage": "Second sample passage."}},
            ]
        }
        return _MockResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr("babelgate.data.tokenizer_fertility.safe_urlopen", _fake_urlopen)
    samples = fetch_belebele_samples(("en", "fi"), samples_per_language=2)
    assert samples == {
        "en": ["First sample passage.", "Second sample passage."],
        "fi": ["First sample passage.", "Second sample passage."],
    }
