"""Unit tests for Gate 3 checkpoint release inventory, SHA-256 manifest, and load probe."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from babelgate.train.release_gate import (
    RankSaveEvidence,
    check_checkpoint_inventory,
    compute_hash_manifest,
    evaluate_release_gate,
    run_clean_load_probe,
    verify_hash_manifest,
)


def _write_minimal_safetensors(path: Path, payload_bytes: bytes = b"\x00" * 16) -> None:
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {
            "dtype": "F16",
            "shape": [2, 4],
            "data_offsets": [0, len(payload_bytes)],
        },
    }
    raw_header = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + payload_bytes)


def _create_valid_checkpoint(ckpt_dir: Path) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    (ckpt_dir / "tokenizer.json").write_text('{"model": {"type": "BPE"}}\n', encoding="utf-8")
    _write_minimal_safetensors(ckpt_dir / "model.safetensors")
    return ckpt_dir


def test_valid_single_file_checkpoint_passes_release_gate(tmp_path: Path) -> None:
    ckpt = _create_valid_checkpoint(tmp_path / "ckpt_ok")
    record = evaluate_release_gate(run_id="test-ok", checkpoint_dir=ckpt)

    assert record.gate == "controlled"
    assert record.status == "PASS"
    assert record.rank_evidence == []
    assert record.rank_evidence_status == "unverified_not_provided"
    assert record.inventory.status == "PASS"
    assert record.clean_load_probe.status == "PASS"
    assert record.clean_load_probe.safetensors_checked == 1
    assert record.clean_load_probe.tensor_count == 1
    assert set(record.hash_manifest.keys()) == {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
    }
    assert verify_hash_manifest(ckpt, record.hash_manifest) == []


def test_sharded_checkpoint_inventory_and_missing_shard(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt_sharded"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    (ckpt / "tokenizer_config.json").write_text('{"eos_token": "</s>"}\n', encoding="utf-8")
    index = {
        "weight_map": {
            "layer0": "model-00001-of-00002.safetensors",
            "layer1": "model-00002-of-00002.safetensors",
        }
    }
    (ckpt / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    _write_minimal_safetensors(ckpt / "model-00001-of-00002.safetensors")

    missing_inv = check_checkpoint_inventory(ckpt)
    assert missing_inv.status == "FAIL"
    assert "model-00002-of-00002.safetensors" in missing_inv.missing_files

    _write_minimal_safetensors(ckpt / "model-00002-of-00002.safetensors")
    ok_record = evaluate_release_gate(run_id="sharded-ok", checkpoint_dir=ckpt)
    assert ok_record.status == "PASS"
    assert ok_record.clean_load_probe.safetensors_checked == 2
    assert ok_record.clean_load_probe.tensor_count == 2


@pytest.mark.parametrize("bad_name", ["pytorch_model.bin", "weights.pt", "legacy.pkl"])
def test_forbidden_pickle_files_fail_release_gate(tmp_path: Path, bad_name: str) -> None:
    ckpt = _create_valid_checkpoint(tmp_path / f"ckpt_{bad_name}")
    (ckpt / bad_name).write_bytes(b"not-safe")

    record = evaluate_release_gate(run_id="bad-pkl", checkpoint_dir=ckpt)
    assert record.status == "FAIL"
    assert record.inventory.forbidden_files == [bad_name]
    assert any("pickle" in r.lower() for r in record.blocking_reasons)


def test_corrupt_safetensors_empty_file_and_rank_evidence_failures(tmp_path: Path) -> None:
    ckpt = _create_valid_checkpoint(tmp_path / "ckpt_corrupt")
    # Overwrite safetensors with offsets claiming more bytes than exist.
    bad_header = json.dumps(
        {"w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 9999]}}
    ).encode("utf-8")
    (ckpt / "model.safetensors").write_bytes(
        struct.pack("<Q", len(bad_header)) + bad_header + b"\x00" * 4
    )
    (ckpt / "empty.txt").write_bytes(b"")

    probe = run_clean_load_probe(ckpt)
    assert probe.status == "FAIL"
    assert any("exceed payload" in err for err in probe.errors)

    record = evaluate_release_gate(
        run_id="bad-rank",
        checkpoint_dir=ckpt,
        expected_world_size=2,
        rank_evidence=[RankSaveEvidence(rank=0, status="failed", exit_code=1)],
    )
    assert record.status == "FAIL"
    assert "empty.txt" in record.inventory.empty_files
    assert any("ranks: [1]" in r for r in record.blocking_reasons)
    assert any("Rank 0 save failed" in r for r in record.blocking_reasons)


def test_manifest_tamper_unsafe_path_and_cli(tmp_path: Path) -> None:
    ckpt = _create_valid_checkpoint(tmp_path / "ckpt_cli")
    out_json = tmp_path / "release.json"

    proc_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.train.release_gate",
            "--run-id",
            "cli-ok",
            "--checkpoint-dir",
            str(ckpt),
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert json.loads(proc_ok.stdout)["status"] == "PASS"

    # Re-verify against saved manifest passes before tampering.
    proc_verify = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.train.release_gate",
            "--run-id",
            "cli-verify",
            "--checkpoint-dir",
            str(ckpt),
            "--verify-manifest",
            str(out_json),
            "--output",
            str(tmp_path / "verify.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_verify.returncode == 0, proc_verify.stderr

    # Unsafe traversal path rejected by verify_hash_manifest.
    unsafe_errors = verify_hash_manifest(ckpt, {"../escape.json": "0" * 64})
    assert any("Unsafe manifest path" in err for err in unsafe_errors)

    # Tampering config.json fails manifest verification via CLI.
    (ckpt / "config.json").write_text('{"model_type": "tampered"}\n', encoding="utf-8")
    proc_tamper = subprocess.run(
        [
            sys.executable,
            "-m",
            "babelgate.train.release_gate",
            "--run-id",
            "cli-tampered",
            "--checkpoint-dir",
            str(ckpt),
            "--verify-manifest",
            str(out_json),
            "--output",
            str(tmp_path / "tampered.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tamper.returncode == 1
    assert any("SHA-256 mismatch" in r for r in json.loads(proc_tamper.stdout)["blocking_reasons"])

    manifest = compute_hash_manifest(tmp_path / "does_not_exist")
    assert manifest == {}


def test_zero_tensor_safetensors_and_symlink_rejected(tmp_path: Path) -> None:
    ckpt = _create_valid_checkpoint(tmp_path / "ckpt_zero")
    empty_header = b"{}"
    (ckpt / "model.safetensors").write_bytes(struct.pack("<Q", len(empty_header)) + empty_header)

    probe = run_clean_load_probe(ckpt)
    assert probe.status == "FAIL"
    assert probe.tensor_count == 0
    zero_record = evaluate_release_gate(
        run_id="zero-tensor",
        checkpoint_dir=ckpt,
        rank_evidence=[RankSaveEvidence(rank=0, status="ok", exit_code=0)],
    )
    assert zero_record.status == "FAIL"
    assert zero_record.rank_evidence_status == "verified"

    # Symlink pointing outside checkpoint_dir must be rejected everywhere.
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("do-not-hash", encoding="utf-8")
    sym_ckpt = _create_valid_checkpoint(tmp_path / "ckpt_sym")
    (sym_ckpt / "leak.txt").symlink_to(outside)

    inv = check_checkpoint_inventory(sym_ckpt)
    assert inv.status == "FAIL"
    assert any("leak.txt" in item for item in inv.forbidden_files)
    assert "leak.txt" not in compute_hash_manifest(sym_ckpt)
    sym_errors = verify_hash_manifest(sym_ckpt, {"leak.txt": "0" * 64})
    assert any("symlink" in err.lower() for err in sym_errors)
    assert evaluate_release_gate(run_id="sym-fail", checkpoint_dir=sym_ckpt).status == "FAIL"
