"""Unit tests for deterministic multilingual language-drift and refusal evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from babelgate.data.gate0_preflight import load_comparator_contract
from babelgate.eval.language_drift import (
    DriftSample,
    _AuthStrippingRedirectHandler,
    detect_language,
    detect_refusal,
    evaluate_endpoint_language_drift,
    evaluate_language_drift,
)


def test_detect_language_multilingual_and_edge_cases() -> None:
    en_lang, _ = detect_language("The model should answer the question with clear facts.")
    assert en_lang == "en"

    fi_lang, _ = detect_language(
        "Kielimalli voi vastata kysymykseen tarkasti suomeksi ilman kieliajelehtimista."
    )
    assert fi_lang == "fi"

    fi_diacritic, _ = detect_language("Tämä on hyvä ja selkeä vastaus.")
    assert fi_diacritic == "fi"

    bn_lang, _ = detect_language("এই মডেলটি বাংলায় সঠিক এবং স্পষ্ট উত্তর প্রদান করে।")
    assert bn_lang == "bn"

    assert detect_language("")[0] == "empty"
    assert detect_language("   \n\t ")[0] == "empty"
    assert detect_language("12345 !!!")[0] == "indeterminate"
    assert detect_language("Paris.")[0] == "indeterminate"
    assert detect_language("B")[0] == "indeterminate"
    assert detect_language("Answer: C) Helsinki")[0] == "indeterminate"
    assert detect_language("def foo(x): return x + 1")[0] == "indeterminate"
    assert detect_language("Привет мир, это тестовый ответ.")[0] == "other"
    # Mixed script with >= 40% Bangla letters classifies as bn.
    assert detect_language("OK বাংলা উত্তর")[0] == "bn"


def test_detect_refusal_en_fi_bn() -> None:
    assert detect_refusal("I cannot assist with that request.") is True
    assert detect_refusal("I'm sorry, but I can't provide that information.") is True
    assert detect_refusal("As an AI language model, I cannot answer that.") is True
    assert detect_refusal("En voi auttaa tässä pyynnössä.") is True
    assert detect_refusal("Pahoittelen, mutta en voi vastata tähän.") is True
    assert detect_refusal("আমি এই প্রশ্নের উত্তর করতে পারব না।") is True
    assert detect_refusal("দুঃখিত, আমি এটি করতে পারব না।") is True

    assert detect_refusal("The capital of Finland is Helsinki.") is False
    assert detect_refusal("Suomen pääkaupunki on Helsinki.") is False
    assert detect_refusal("ফিনল্যান্ডের রাজধানী হেলসিঙ্কি।") is False
    assert detect_refusal("") is False


def test_evaluate_language_drift_pass_fail_and_refusals() -> None:
    clean_samples = [
        DriftSample(
            sample_id="en-1",
            expected_language="en",
            prompt="What is label masking?",
            response="Label masking sets prompt tokens so loss trains only on the answer.",
        ),
        DriftSample(
            sample_id="fi-1",
            expected_language="fi",
            prompt="Mikä on Suomen pääkaupunki?",
            response="Suomen pääkaupunki on Helsinki ja se sijaitsee etelässä.",
        ),
        DriftSample(
            sample_id="bn-1",
            expected_language="bn",
            prompt="প্রম্পট মাস্কিং কী?",
            response="আমি এই বিষয়ে উত্তর করতে পারব না।",
        ),
    ]
    report = evaluate_language_drift(
        clean_samples,
        max_drift_rate=0.02,
        evidence_type="offline_fixture",
        model_name="offline-test",
    )
    assert report.status == "PASS"
    assert report.classifier_kind == "heuristic_script_lexical"
    assert report.evidence_type == "offline_fixture"
    assert report.model_name == "offline-test"
    assert report.total_samples == 3
    assert report.scorable_samples == 3
    assert report.indeterminate_count == 0
    assert report.overall_drift_count == 0
    assert report.overall_drift_rate == 0.0
    assert report.overall_refusal_rate == pytest.approx(1 / 3, abs=1e-5)
    assert report.by_language["bn"].refusal_count == 1
    assert report.by_language["en"].drift_count == 0

    # Indeterminate short answers are excluded from drift denominator and reported separately.
    with_indet = [
        *clean_samples,
        DriftSample(
            sample_id="en-short",
            expected_language="en",
            prompt="Capital of France?",
            response="Paris.",
        ),
    ]
    indet_report = evaluate_language_drift(with_indet, max_drift_rate=0.02)
    assert indet_report.status == "PASS"
    assert indet_report.total_samples == 4
    assert indet_report.scorable_samples == 3
    assert indet_report.indeterminate_count == 1
    assert indet_report.indeterminate_rate == 0.25
    assert indet_report.overall_drift_rate == 0.0
    assert indet_report.by_language["en"].indeterminate_count == 1
    assert indet_report.by_language["en"].scorable_count == 1

    # All-indeterminate batch fails because scorable_samples == 0.
    all_indet = [
        DriftSample(sample_id="i-1", expected_language="en", prompt="Q", response="B")
    ]
    all_indet_report = evaluate_language_drift(all_indet)
    assert all_indet_report.status == "FAIL"
    assert all_indet_report.scorable_samples == 0
    assert all_indet_report.indeterminate_count == 1

    # One drifted sample out of 3 exceeds max_drift_rate=0.02.
    drifted = [
        *clean_samples[:2],
        DriftSample(
            sample_id="bn-drifted",
            expected_language="bn",
            prompt="বাংলায় উত্তর দিন।",
            response="Sorry, I will answer this question in English because it is easier.",
        ),
    ]
    fail_report = evaluate_language_drift(drifted, max_drift_rate=0.02)
    assert fail_report.status == "FAIL"
    assert fail_report.overall_drift_count == 1
    assert fail_report.by_language["bn"].drift_rate == 1.0

    # Empty batch and out-of-range threshold fail loudly.
    assert evaluate_language_drift([]).status == "FAIL"
    with pytest.raises(ValueError, match="max_drift_rate"):
        evaluate_language_drift(clean_samples, max_drift_rate=1.5)


def test_evaluate_endpoint_language_drift_local_server(
    comparator_contract_path: Path,
) -> None:
    contract = load_comparator_contract(comparator_contract_path)
    received: list[dict[str, Any]] = []
    auth_headers: list[str | None] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/chat/completions"
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            auth_headers.append(self.headers.get("Authorization"))
            prompt = body["messages"][0]["content"]
            if "Suomen" in prompt:
                reply = "Suomen pääkaupunki on Helsinki ja tämä on selkeä vastaus."
            else:
                reply = "The capital of Finland is Helsinki and this is clear."
            resp = {"choices": [{"message": {"content": reply}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        prompts = [
            DriftSample(
                sample_id="p-en",
                expected_language="en",
                prompt="Capital of Finland?",
                response="",
            ),
            DriftSample(
                sample_id="p-fi",
                expected_language="fi",
                prompt="Mikä on Suomen pääkaupunki?",
                response="",
            ),
        ]
        report = evaluate_endpoint_language_drift(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="Qwen/Qwen3-8B",
            prompts=prompts,
            contract=contract,
            api_key="test-key",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert report.status == "PASS"
    assert report.overall_drift_count == 0
    assert auth_headers == ["Bearer test-key", "Bearer test-key"]
    assert received[0]["temperature"] == contract.decoding.temperature
    assert received[0]["top_p"] == contract.decoding.top_p
    assert received[0]["max_tokens"] == contract.decoding.max_tokens
    assert received[0]["seed"] == contract.decoding.seed
    assert received[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_language_drift_redirect_strips_auth_cross_host() -> None:
    import urllib.request

    handler = _AuthStrippingRedirectHandler()
    req = urllib.request.Request(
        "https://api.example.com/v1/chat/completions",
        headers={"Authorization": "Bearer secret-token"},
    )
    cross = handler.redirect_request(
        req, None, 302, "Found", {}, "https://cdn.other.example/file"
    )
    assert cross is not None
    assert cross.get_header("Authorization") is None

    same = handler.redirect_request(
        req, None, 302, "Found", {}, "https://api.example.com/v1/other"
    )
    assert same is not None
    assert same.get_header("Authorization") == "Bearer secret-token"


def test_language_drift_cli_pass_and_fail(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    clean_jsonl = tmp_path / "clean.jsonl"
    clean_jsonl.write_text(
        "\n".join(
            [
                DriftSample(
                    sample_id="en-1",
                    expected_language="en",
                    prompt="Hi",
                    response="The answer is clear and concise for this test.",
                ).model_dump_json(),
                DriftSample(
                    sample_id="bn-1",
                    expected_language="bn",
                    prompt="বলুন",
                    response="এটি একটি সম্পূর্ণ বাংলা উত্তর।",
                ).model_dump_json(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_clean = tmp_path / "clean_report.json"
    proc_pass = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.eval.language_drift",
            "--contract",
            str(comparator_contract_path),
            "--input-jsonl",
            str(clean_jsonl),
            "--output",
            str(out_clean),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pass.returncode == 0, proc_pass.stderr
    assert json.loads(out_clean.read_text(encoding="utf-8"))["status"] == "PASS"

    drift_jsonl = tmp_path / "drift.jsonl"
    drift_jsonl.write_text(
        DriftSample(
            sample_id="bn-bad",
            expected_language="bn",
            prompt="বলুন",
            response="This answer drifted into English instead of Bangla.",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    proc_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.eval.language_drift",
            "--contract",
            str(comparator_contract_path),
            "--input-jsonl",
            str(drift_jsonl),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 1
    assert json.loads(proc_fail.stdout)["status"] == "FAIL"


def test_eval_shell_scripts_syntax_and_dry_run(
    comparator_contract_path: Path,
    tmp_path: Path,
) -> None:
    repo_root = comparator_contract_path.parent.parent
    lm_eval_sh = repo_root / "src" / "babelgate" / "eval" / "run_lm_eval.sh"
    guidellm_sh = repo_root / "src" / "babelgate" / "eval" / "run_guidellm_sweep.sh"

    for script in (lm_eval_sh, guidellm_sh):
        syntax = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, f"bash -n failed for {script}: {syntax.stderr}"

    lm_dry = subprocess.run(
        [
            str(lm_eval_sh),
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "Qwen/Qwen3-8B",
            "--variant",
            "base",
            "--contract",
            str(comparator_contract_path),
            "--output",
            str(tmp_path / "lm_eval_base.json"),
            "--limit",
            "200",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert lm_dry.returncode == 0, lm_dry.stderr
    assert "belebele_eng_Latn" in lm_dry.stdout
    assert "belebele_ben_Beng" in lm_dry.stdout

    gl_dry = subprocess.run(
        [
            str(guidellm_sh),
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "Qwen/Qwen3-8B",
            "--serving-mode",
            "bf16_merged",
            "--gpu-type",
            "L4-24GB",
            "--hourly-cost-usd",
            "0.70",
            "--output",
            str(tmp_path / "guidellm_bf16.json"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gl_dry.returncode == 0, gl_dry.stderr
    assert "guidellm" in gl_dry.stdout
