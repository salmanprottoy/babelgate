"""Unit tests for exact-hash and 13-gram train/eval decontamination."""

from __future__ import annotations

import unicodedata

import pytest

from babelgate.data.decontamination import (
    EvalLeakageIndex,
    decontaminate_records,
    decontaminate_texts,
    exact_text_hash,
    extract_ngrams,
    normalize_text,
)


def test_exact_match_removal_across_case_punctuation_and_unicode_forms() -> None:
    en_eval = "The Northern Rail Timetable Changes Every Autumn!"
    fi_eval = "Järjestelmällinen tarkistus säilyttää ääkköset oikein."
    bn_eval = "বাংলাদেশের নদীর তীরবর্তী জেলাগুলোতে আগাম সতর্কতা ব্যবস্থা চালু হবে।"

    eval_splits = {
        "en_eval": [en_eval],
        "fi_eval": [fi_eval],
        "bn_eval": [bn_eval],
    }
    train_texts = [
        "  the   northern rail, timetable changes — every autumn?! ",
        unicodedata.normalize("NFD", fi_eval).upper(),
        unicodedata.normalize("NFD", bn_eval).replace("।", "   !"),
        "A completely disjoint training example about coastal weather stations.",
    ]

    clean, report = decontaminate_texts(train_texts, eval_splits)
    assert clean == ["A completely disjoint training example about coastal weather stations."]
    assert report.status == "FAIL"
    assert report.total_train_rows == 4
    assert report.retained_rows == 1
    assert report.contaminated_rows == 3
    assert report.exact_match_count == 3
    assert report.ngram_match_count == 0
    assert exact_text_hash(unicodedata.normalize("NFC", fi_eval)) == exact_text_hash(
        unicodedata.normalize("NFD", fi_eval)
    )
    assert normalize_text(unicodedata.normalize("NFC", bn_eval)) == normalize_text(
        unicodedata.normalize("NFD", bn_eval)
    )


def test_exact_13gram_overlap_removed_standalone_and_embedded() -> None:
    shared_13gram = (
        "one two three four five six seven eight nine ten eleven twelve thirteen"
    )
    eval_splits = {"belebele_eng_Latn": [f"Prefix words before {shared_13gram} suffix tail."]}
    train_texts = [
        shared_13gram,
        f"Unrelated introduction sentence leading into {shared_13gram} and trailing text.",
        "Clean unrelated sentence with completely different vocabulary items.",
    ]

    clean, report = decontaminate_texts(train_texts, eval_splits, ngram_size=13)
    assert clean == ["Clean unrelated sentence with completely different vocabulary items."]
    assert report.status == "FAIL"
    assert report.contaminated_rows == 2
    assert report.ngram_match_count == 2
    assert report.exact_match_count == 0
    assert all(match.match_type == "ngram" for match in report.matches)


def test_12gram_overlap_is_not_flagged_as_contaminated() -> None:
    shared_12gram = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    )
    eval_splits = {
        "belebele_eng_Latn": [f"Start {shared_12gram} evalending word here."]
    }
    train_texts = [f"Intro {shared_12gram} trainending different tail."]

    clean, report = decontaminate_texts(train_texts, eval_splits, ngram_size=13)
    assert clean == train_texts
    assert report.status == "PASS"
    assert report.contaminated_rows == 0
    assert report.ngram_match_count == 0


def test_multifield_record_decontamination_counts_unique_rows_once() -> None:
    eval_splits = {
        "eval_en": ["Held out benchmark prompt about volcanic ash dispersion."],
        "eval_fi": ["Yksi kaksi kolme neljä viisi kuusi seitsemän kahdeksan yhdeksän kymmenen "
                    "yksitoista kaksitoista kolmetoista"],
    }
    records = [
        {
            "id": "leak-prompt-and-completion",
            "prompt": "Held out benchmark prompt about volcanic ash dispersion.",
            "completion": (
                "Prefix yksi kaksi kolme neljä viisi kuusi seitsemän kahdeksan yhdeksän "
                "kymmenen yksitoista kaksitoista kolmetoista suffix."
            ),
        },
        {
            "id": "leak-completion-only",
            "prompt": "Answer the following question carefully.",
            "completion": (
                "Extra yksi kaksi kolme neljä viisi kuusi seitsemän kahdeksan yhdeksän "
                "kymmenen yksitoista kaksitoista kolmetoista tail."
            ),
        },
        {
            "id": "clean-row",
            "prompt": "Summarize the benefits of modular unit testing.",
            "completion": "Modular tests isolate regressions early and document contracts.",
        },
    ]

    clean, report = decontaminate_records(
        records,
        eval_splits,
        text_extractor=lambda row: [row["prompt"], row["completion"]],
        id_extractor=lambda row: row["id"],
        ngram_size=13,
    )
    assert [row["id"] for row in clean] == ["clean-row"]
    assert report.total_train_rows == 3
    assert report.retained_rows == 1
    assert report.contaminated_rows == 2
    assert report.exact_match_count == 1
    assert report.ngram_match_count == 1
    assert {m.record_id for m in report.matches} == {
        "leak-prompt-and-completion",
        "leak-completion-only",
    }


def test_disjoint_multilingual_splits_pass_with_zero_leakage(
    disjoint_eval_splits: dict[str, list[str]],
) -> None:
    train_texts = [
        "Unit tests should verify tokenization and masking without network calls.",
        "Yksikkötestit varmistavat kehotteen peittämisen ennen mallin koulutusta.",
        "মডেল প্রশিক্ষণের আগে প্রতিটি ডেটা সারির শুদ্ধতা যাচাই করা আবশ্যক।",
    ]

    clean, report = decontaminate_texts(train_texts, disjoint_eval_splits)
    assert clean == train_texts
    assert report.status == "PASS"
    assert report.contaminated_rows == 0
    assert report.retained_rows == 3


def test_decontamination_edge_cases() -> None:
    with pytest.raises(ValueError, match="ngram_size"):
        extract_ngrams("one two three", n=0)
    with pytest.raises(ValueError, match="ngram_size"):
        EvalLeakageIndex({"s": ["sample text"]}, ngram_size=0)
    with pytest.raises(ValueError, match="ngram_size"):
        decontaminate_texts(["a"], {"s": ["b"]}, ngram_size=-1)

    assert extract_ngrams("only four words here", n=13) == set()

    # Empty train and eval splits pass cleanly.
    clean_empty_train, report_empty_train = decontaminate_texts([], {"s": ["some eval"]})
    assert clean_empty_train == []
    assert report_empty_train.status == "PASS"
    assert report_empty_train.contaminated_rows == 0

    clean_empty_eval, report_empty_eval = decontaminate_texts(["train row"], {})
    assert clean_empty_eval == ["train row"]
    assert report_empty_eval.status == "PASS"
    assert report_empty_eval.contaminated_rows == 0

    # Empty / whitespace-only strings do not spuriously collide with empty eval strings.
    clean_ws, report_ws = decontaminate_texts(["   "], {"s": ["\t\n"]})
    assert clean_ws == ["   "]
    assert report_ws.status == "PASS"
