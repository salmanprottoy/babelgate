"""Gate 3 Checkpoint Release Record: inventory, SHA-256 manifest, and clean-load probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

FORBIDDEN_SUFFIXES: tuple[str, ...] = (".bin", ".pt", ".pth", ".pkl", ".pickle")

_HASH_CHUNK_BYTES = 1024 * 1024

_PROBE_SCRIPT = r"""
import json
import struct
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
errors = []
safetensors_checked = 0
tensor_count = 0

cfg_path = root / "config.json"
if cfg_path.is_symlink() or not cfg_path.resolve().is_relative_to(root):
    errors.append("config.json must not be a symlink outside checkpoint directory.")
else:
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            errors.append("config.json must parse to a JSON object.")
    except Exception as exc:
        errors.append(f"config.json parse error: {exc}")

tok_path = root / "tokenizer.json"
if tok_path.exists() or tok_path.is_symlink():
    if tok_path.is_symlink() or not tok_path.resolve().is_relative_to(root):
        errors.append("tokenizer.json must not be a symlink outside checkpoint directory.")
    else:
        try:
            tok = json.loads(tok_path.read_text(encoding="utf-8"))
            if not isinstance(tok, dict):
                errors.append("tokenizer.json must parse to a JSON object.")
        except Exception as exc:
            errors.append(f"tokenizer.json parse error: {exc}")

idx_path = root / "model.safetensors.index.json"
if idx_path.exists() or idx_path.is_symlink():
    if idx_path.is_symlink() or not idx_path.resolve().is_relative_to(root):
        errors.append(
            "model.safetensors.index.json must not be a symlink outside checkpoint directory."
        )
    else:
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
                errors.append("model.safetensors.index.json must contain a 'weight_map' object.")
        except Exception as exc:
            errors.append(f"model.safetensors.index.json parse error: {exc}")

st_files = []
for candidate in sorted(root.rglob("*.safetensors")):
    if candidate.is_symlink() or not candidate.resolve().is_relative_to(root):
        errors.append(f"{candidate.name}: symlink rejected in checkpoint directory.")
        continue
    if candidate.is_file():
        st_files.append(candidate)

if not st_files:
    errors.append("No .safetensors files found in checkpoint directory.")

for st_path in st_files:
    safetensors_checked += 1
    try:
        file_size = st_path.stat().st_size
        if file_size < 8:
            errors.append(f"{st_path.name}: file smaller than 8-byte safetensors header.")
            continue
        with st_path.open("rb") as handle:
            raw_len = handle.read(8)
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 100_000_000 or 8 + header_len > file_size:
                errors.append(f"{st_path.name}: invalid safetensors header length {header_len}.")
                continue
            header_bytes = handle.read(header_len)
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            errors.append(f"{st_path.name}: safetensors header is not a JSON object.")
            continue
        data_len = file_size - 8 - header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(meta, dict):
                errors.append(f"{st_path.name}:{key}: metadata must be an object.")
                continue
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(v, int) for v in offsets)
            ):
                errors.append(f"{st_path.name}:{key}: invalid data_offsets.")
                continue
            start, end = offsets
            if start < 0 or end < start or end > data_len:
                errors.append(
                    f"{st_path.name}:{key}: data_offsets [{start}, {end}] "
                    f"exceed payload {data_len}."
                )
                continue
            tensor_count += 1
    except Exception as exc:
        errors.append(f"{st_path.name}: safetensors probe error: {exc}")

if st_files and tensor_count == 0:
    errors.append("Checkpoint contains zero tensors across .safetensors files.")

result = {
    "safetensors_checked": safetensors_checked,
    "tensor_count": tensor_count,
    "errors": errors,
}
sys.stdout.write(json.dumps(result) + "\n")
sys.exit(0 if not errors else 1)
"""


class RankSaveEvidence(BaseModel):
    """Rank-local save status reported by a distributed or single-process trainer."""

    model_config = ConfigDict(frozen=True)

    rank: int
    status: str
    exit_code: int


class InventoryCheckResult(BaseModel):
    """Checkpoint directory shard, config, tokenizer, and policy inventory result."""

    model_config = ConfigDict(frozen=True)

    expected_files: list[str]
    present_files: list[str]
    missing_files: list[str]
    empty_files: list[str]
    forbidden_files: list[str]
    status: Literal["PASS", "FAIL"]


class CleanLoadProbeResult(BaseModel):
    """Isolated subprocess clean-load probe result for checkpoint artifacts."""

    model_config = ConfigDict(frozen=True)

    exit_code: int
    safetensors_checked: int
    tensor_count: int
    errors: list[str]
    status: Literal["PASS", "FAIL"]


class CheckpointReleaseRecord(BaseModel):
    """Gate 3 Controlled Release integrity record for a candidate checkpoint."""

    model_config = ConfigDict(frozen=True)

    gate: Literal["controlled"] = "controlled"
    run_id: str
    checkpoint_dir: str
    inventory: InventoryCheckResult
    rank_evidence: list[RankSaveEvidence]
    rank_evidence_status: Literal["verified", "unverified_not_provided", "failed"] = "verified"
    hash_manifest: dict[str, str]
    clean_load_probe: CleanLoadProbeResult
    recovery_boundary: str
    blocking_reasons: list[str]
    status: Literal["PASS", "FAIL"]


def _is_safe_relative_path(raw_path: str) -> bool:
    rel = Path(raw_path)
    return bool(raw_path) and not rel.is_absolute() and ".." not in rel.parts


def _is_contained_regular_file(path: Path, root_resolved: Path) -> bool:
    if path.is_symlink():
        return False
    try:
        return path.resolve().is_relative_to(root_resolved) and path.is_file()
    except OSError:
        return False


def _stream_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def check_checkpoint_inventory(checkpoint_dir: Path) -> InventoryCheckResult:
    """Validate required config/tokenizer/safetensors files and reject pickle weights."""
    if not checkpoint_dir.is_dir():
        return InventoryCheckResult(
            expected_files=["config.json", "tokenizer.json", "model.safetensors"],
            present_files=[],
            missing_files=[f"checkpoint_dir missing: {checkpoint_dir}"],
            empty_files=[],
            forbidden_files=[],
            status="FAIL",
        )

    root_resolved = checkpoint_dir.resolve()
    present_files: list[str] = []
    symlink_files: list[str] = []
    for path in sorted(checkpoint_dir.rglob("*")):
        rel = path.relative_to(checkpoint_dir).as_posix()
        if path.is_symlink():
            symlink_files.append(rel)
            continue
        if _is_contained_regular_file(path, root_resolved):
            present_files.append(rel)
    present_set = set(present_files)
    forbidden_files = [
        rel for rel in present_files if rel.lower().endswith(FORBIDDEN_SUFFIXES)
    ] + [f"symlink:{rel}" for rel in symlink_files]

    expected_files: list[str] = ["config.json"]
    if "tokenizer.json" in present_set:
        expected_files.append("tokenizer.json")
    elif "tokenizer_config.json" in present_set:
        expected_files.append("tokenizer_config.json")
    else:
        expected_files.append("tokenizer.json")

    missing_files: list[str] = []
    if "model.safetensors.index.json" in present_set:
        expected_files.append("model.safetensors.index.json")
        index_path = checkpoint_dir / "model.safetensors.index.json"
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            missing_files.append(f"unreadable model.safetensors.index.json: {exc}")
            index_data = None
        if isinstance(index_data, dict) and isinstance(index_data.get("weight_map"), dict):
            shards = sorted({str(val) for val in index_data["weight_map"].values()})
            for shard in shards:
                if not _is_safe_relative_path(shard):
                    missing_files.append(f"unsafe shard path in index: {shard}")
                    continue
                expected_files.append(shard)
        elif index_data is not None:
            missing_files.append("model.safetensors.index.json missing valid 'weight_map'")
    else:
        expected_files.append("model.safetensors")

    for rel in expected_files:
        if rel not in present_set:
            missing_files.append(rel)

    empty_files = [
        rel
        for rel in present_files
        if (checkpoint_dir / rel).stat().st_size == 0
    ]

    failed = bool(missing_files or empty_files or forbidden_files)
    status: Literal["PASS", "FAIL"] = "FAIL" if failed else "PASS"
    return InventoryCheckResult(
        expected_files=sorted(set(expected_files)),
        present_files=present_files,
        missing_files=sorted(set(missing_files)),
        empty_files=empty_files,
        forbidden_files=forbidden_files,
        status=status,
    )


def compute_hash_manifest(checkpoint_dir: Path) -> dict[str, str]:
    """Compute a sorted relative-POSIX-path SHA-256 manifest (rejects symlinks)."""
    if not checkpoint_dir.is_dir():
        return {}
    root_resolved = checkpoint_dir.resolve()
    manifest: dict[str, str] = {}
    for path in sorted(checkpoint_dir.rglob("*")):
        if not _is_contained_regular_file(path, root_resolved):
            continue
        rel = path.relative_to(checkpoint_dir).as_posix()
        manifest[rel] = _stream_sha256(path)
    return dict(sorted(manifest.items()))


def verify_hash_manifest(
    checkpoint_dir: Path,
    manifest: Mapping[str, str],
) -> list[str]:
    """Verify ``checkpoint_dir`` files match every SHA-256 entry in ``manifest``."""
    errors: list[str] = []
    if not manifest:
        return ["Hash manifest is empty."]

    root_resolved = checkpoint_dir.resolve()
    for rel, expected in sorted(manifest.items()):
        if not _is_safe_relative_path(rel):
            errors.append(f"Unsafe manifest path rejected: {rel!r}")
            continue
        target = checkpoint_dir / rel
        if target.is_symlink():
            errors.append(f"Symlink rejected in manifest verification: {rel}")
            continue
        if not _is_contained_regular_file(target, root_resolved):
            errors.append(f"Missing or escaped file listed in manifest: {rel}")
            continue
        actual = _stream_sha256(target)
        if actual != expected.strip().lower():
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}.")
    return errors


def run_clean_load_probe(
    checkpoint_dir: Path,
    *,
    timeout_seconds: float = 60.0,
) -> CleanLoadProbeResult:
    """Validate config, tokenizer, and safetensors binary headers in a fresh subprocess."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_SCRIPT, str(checkpoint_dir)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return CleanLoadProbeResult(
            exit_code=-1,
            safetensors_checked=0,
            tensor_count=0,
            errors=[f"Clean-load probe timed out after {timeout_seconds}s."],
            status="FAIL",
        )

    safetensors_checked = 0
    tensor_count = 0
    errors: list[str] = []

    raw_stdout = proc.stdout.strip()
    if raw_stdout:
        try:
            payload = json.loads(raw_stdout)
            safetensors_checked = int(payload.get("safetensors_checked", 0))
            tensor_count = int(payload.get("tensor_count", 0))
            raw_errors = payload.get("errors", [])
            if isinstance(raw_errors, list):
                errors.extend(str(item) for item in raw_errors)
        except json.JSONDecodeError as exc:
            errors.append(f"Probe returned invalid JSON: {exc}")
    elif proc.returncode != 0:
        errors.append(proc.stderr.strip() or f"Probe exited with code {proc.returncode}.")

    status: Literal["PASS", "FAIL"] = (
        "PASS" if proc.returncode == 0 and not errors else "FAIL"
    )
    return CleanLoadProbeResult(
        exit_code=proc.returncode,
        safetensors_checked=safetensors_checked,
        tensor_count=tensor_count,
        errors=errors,
        status=status,
    )


def evaluate_release_gate(
    *,
    run_id: str,
    checkpoint_dir: Path,
    rank_evidence: Sequence[RankSaveEvidence] | None = None,
    expected_world_size: int = 1,
    timeout_seconds: float = 60.0,
) -> CheckpointReleaseRecord:
    """Execute Gate 3 release integrity verification and emit a CheckpointReleaseRecord."""
    if expected_world_size < 1:
        raise ValueError(f"expected_world_size must be >= 1, got {expected_world_size}")

    inventory = check_checkpoint_inventory(checkpoint_dir)
    hash_manifest = compute_hash_manifest(checkpoint_dir)
    probe = run_clean_load_probe(checkpoint_dir, timeout_seconds=timeout_seconds)

    blocking_reasons: list[str] = []
    if inventory.forbidden_files:
        blocking_reasons.append(
            f"Forbidden pickle/symlink/legacy weight files present: {inventory.forbidden_files}."
        )
    if inventory.missing_files:
        blocking_reasons.append(f"Missing required checkpoint files: {inventory.missing_files}.")
    if inventory.empty_files:
        blocking_reasons.append(f"Zero-byte checkpoint files detected: {inventory.empty_files}.")

    resolved_ranks: list[RankSaveEvidence]
    rank_evidence_status: Literal["verified", "unverified_not_provided", "failed"]
    if rank_evidence is None:
        # Never fabricate rank-0 exit_code=0 when no trainer reported save evidence.
        resolved_ranks = []
        rank_evidence_status = "unverified_not_provided"
    else:
        resolved_ranks = list(rank_evidence)
        rank_issues = False
        expected_ranks = set(range(expected_world_size))
        seen_ranks = {item.rank for item in resolved_ranks}
        missing_ranks = sorted(expected_ranks - seen_ranks)
        if missing_ranks:
            rank_issues = True
            blocking_reasons.append(
                f"Missing rank-local save evidence for ranks: {missing_ranks}."
            )
        for item in resolved_ranks:
            if item.exit_code != 0 or item.status != "ok":
                rank_issues = True
                blocking_reasons.append(
                    f"Rank {item.rank} save failed (status={item.status!r}, exit={item.exit_code})."
                )
        rank_evidence_status = "failed" if rank_issues else "verified"

    if not hash_manifest:
        blocking_reasons.append("Hash manifest is empty.")
    if probe.status != "PASS":
        blocking_reasons.append(f"Clean-load probe failed: {probe.errors}.")

    status: Literal["PASS", "FAIL"] = "PASS" if not blocking_reasons else "FAIL"
    return CheckpointReleaseRecord(
        run_id=run_id,
        checkpoint_dir=str(checkpoint_dir),
        inventory=inventory,
        rank_evidence=resolved_ranks,
        rank_evidence_status=rank_evidence_status,
        hash_manifest=hash_manifest,
        clean_load_probe=probe,
        recovery_boundary=f"last_verified_checkpoint:{run_id}",
        blocking_reasons=blocking_reasons,
        status=status,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute Gate 3 checkpoint integrity, SHA-256 manifest, and clean-load probe."
    )
    parser.add_argument("--run-id", required=True, help="Unique identifier for the release run.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Path to candidate checkpoint directory (safetensors only).",
    )
    parser.add_argument(
        "--expected-world-size",
        type=int,
        default=1,
        help="Expected number of rank-local save evidence entries.",
    )
    parser.add_argument(
        "--rank-evidence-json",
        type=Path,
        default=None,
        help="Optional JSON list of RankSaveEvidence records reported by trainer ranks.",
    )
    parser.add_argument(
        "--verify-manifest",
        type=Path,
        default=None,
        help="Optional existing release record JSON whose hash_manifest must match.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSON path "
            "(defaults to artifacts/gate_records/checkpoint_release_<run_id>.json)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    rank_evidence: list[RankSaveEvidence] | None = None
    if args.rank_evidence_json is not None:
        raw_ranks = json.loads(args.rank_evidence_json.read_text(encoding="utf-8"))
        if not isinstance(raw_ranks, list):
            sys.stderr.write("Invalid --rank-evidence-json: expected a JSON array.\n")
            return 1
        rank_evidence = [RankSaveEvidence.model_validate(item) for item in raw_ranks]

    record = evaluate_release_gate(
        run_id=args.run_id,
        checkpoint_dir=args.checkpoint_dir,
        rank_evidence=rank_evidence,
        expected_world_size=args.expected_world_size,
    )

    if args.verify_manifest is not None:
        loaded = json.loads(args.verify_manifest.read_text(encoding="utf-8"))
        expected_manifest = loaded.get("hash_manifest", loaded)
        if not isinstance(expected_manifest, dict):
            sys.stderr.write("Invalid manifest JSON: expected mapping.\n")
            return 1
        manifest_errors = verify_hash_manifest(args.checkpoint_dir, expected_manifest)
        if manifest_errors:
            merged_reasons = list(record.blocking_reasons) + manifest_errors
            record = record.model_copy(
                update={"blocking_reasons": merged_reasons, "status": "FAIL"}
            )

    output_path = args.output or Path(
        f"artifacts/gate_records/checkpoint_release_{args.run_id}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(
        json.dumps(
            {
                "run_id": record.run_id,
                "status": record.status,
                "files_hashed": len(record.hash_manifest),
                "safetensors_checked": record.clean_load_probe.safetensors_checked,
                "tensor_count": record.clean_load_probe.tensor_count,
                "blocking_reasons": record.blocking_reasons,
                "output": str(output_path),
            },
            indent=2,
        )
        + "\n"
    )
    return 0 if record.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
