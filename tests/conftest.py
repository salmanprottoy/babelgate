"""Shared deterministic CPU fixtures for BabelGate unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from babelgate.data.gate0_preflight import (
    ChatMessage,
    DPOPreferencePair,
    SFTExample,
)
from babelgate.data.tokenizer_fertility import (
    DEFAULT_OFFLINE_SAMPLES,
    OfflineMultilingualTokenizer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def en_centric_tokenizer() -> OfflineMultilingualTokenizer:
    """Deterministic English-centric offline tokenizer fixture."""
    return OfflineMultilingualTokenizer(vocab_profile="english_centric")


@pytest.fixture
def balanced_tokenizer() -> OfflineMultilingualTokenizer:
    """Deterministic multilingual-balanced offline tokenizer fixture."""
    return OfflineMultilingualTokenizer(vocab_profile="multilingual_balanced")


@pytest.fixture
def multilingual_samples() -> dict[str, list[str]]:
    """Sample en, fi, and bn sentences for fertility and truncation tests."""
    return {lang: list(samples) for lang, samples in DEFAULT_OFFLINE_SAMPLES.items()}


@pytest.fixture
def sample_sft_examples() -> list[SFTExample]:
    """Clean single-turn SFT examples across English, Finnish, and Bangla."""
    return [
        SFTExample(
            example_id="sft-en-1",
            language="en",
            messages=[
                ChatMessage(role="system", content="You are a concise multilingual assistant."),
                ChatMessage(role="user", content="Explain why prompt masking matters."),
                ChatMessage(
                    role="assistant",
                    content="Masking prompt tokens keeps loss strictly on assistant completions.",
                ),
            ],
        ),
        SFTExample(
            example_id="sft-fi-1",
            language="fi",
            messages=[
                ChatMessage(role="system", content="Olet tarkka monikielinen avustaja."),
                ChatMessage(role="user", content="Miksi kehote peitetään häviölaskennassa?"),
                ChatMessage(
                    role="assistant",
                    content="Näin malli oppii tuottamaan vain avustajan vastauksia.",
                ),
            ],
        ),
        SFTExample(
            example_id="sft-bn-1",
            language="bn",
            messages=[
                ChatMessage(role="system", content="আপনি একজন নির্ভুল বহুভাষী সহকারী।"),
                ChatMessage(role="user", content="প্রম্পট মাস্কিং কেন গুরুত্বপূর্ণ?"),
                ChatMessage(
                    role="assistant",
                    content="এতে ক্ষতি কেবল সহকারীর উত্তরের ওপর গণনা করা হয়।",
                ),
            ],
        ),
    ]


@pytest.fixture
def sample_dpo_pairs() -> list[DPOPreferencePair]:
    """Clean DPO preference pairs across English, Finnish, and Bangla."""
    return [
        DPOPreferencePair(
            pair_id="dpo-en-1",
            language="en",
            prompt="How should long prompts be truncated before DPO training?",
            chosen="Trim prompt tokens first so both assistant responses stay intact.",
            rejected="Drop tokens from the right end even if completions disappear.",
        ),
        DPOPreferencePair(
            pair_id="dpo-fi-1",
            language="fi",
            prompt="Miten pitkät suomenkieliset kehotteet katkaistaan DPO-pareissa?",
            chosen="Poista ensin kehotteen alkua, jotta molemmat vastaukset säilyvät.",
            rejected="Katkaise sekvenssin loppuosa vaikka parit muuttuvat samoiksi.",
        ),
        DPOPreferencePair(
            pair_id="dpo-bn-1",
            language="bn",
            prompt="বাংলা দীর্ঘ প্রম্পটের ক্ষেত্রে ডিপিও ছাঁটাইয়ের সঠিক নিয়ম কী?",
            chosen="প্রথমে প্রম্পটের অংশ ছাঁটাই করুন যাতে দুটি উত্তর অক্ষুণ্ণ থাকে।",
            rejected="উত্তরের শেষ অংশ কেটে ফেলুন যাতে পছন্দের ও বর্জিত উত্তর এক হয়।",
        ),
    ]


@pytest.fixture
def disjoint_eval_splits() -> dict[str, list[str]]:
    """Held-out evaluation sentences strictly disjoint from sample train fixtures."""
    return {
        "belebele_eng_Latn": [
            (
                "Coastal ferry schedules adjust each winter to accommodate icebreakers "
                "and harbor maintenance across northern archipelago ports."
            )
        ],
        "belebele_fin_Latn": [
            (
                "Kaupungin uusi raitiovaunulinja aloittaa liikennöinnin keväällä "
                "liittäen itäisen sataman keskustan päärautatieasemaan."
            )
        ],
        "belebele_ben_Beng": [
            (
                "শীতকালে উত্তরাঞ্চলের রেলপথগুলোতে কুয়াশা মোকাবিলায় আধুনিক সংকেত "
                "ব্যবস্থা চালু করার পরিকল্পনা গ্রহণ করা হয়েছে।"
            )
        ],
    }


@pytest.fixture
def comparator_contract_path() -> Path:
    """Path to the repository comparator contract YAML."""
    return REPO_ROOT / "configs" / "comparator_contract.yaml"
