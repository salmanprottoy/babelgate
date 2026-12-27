"""Stage 2 DPO runner with Gate 0/2A/1 enforcement and CPU-safe dry-run mode."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from babelgate.data.gate0_preflight import (
    ComparatorContract,
    DPOPreferencePair,
    Gate0Report,
    load_comparator_contract,
    truncate_dpo_pair_response_preserving,
)
from babelgate.train.gates import Gate1SmokeReport, Gate2SignalReport, load_gate_report


class DPOModelConfig(BaseModel):
    """Model section of ``configs/dpo_qwen3_8b.yaml``."""

    model_config = ConfigDict(frozen=True)

    repo_id: str
    enable_thinking: bool = False
    torch_dtype: str = "bf16"


class DPOCoreConfig(BaseModel):
    """Core DPO hyperparameters and truncation invariants."""

    model_config = ConfigDict(frozen=True)

    beta: float = 0.1
    loss_type: str = "sigmoid"
    max_length: int = 2048
    max_prompt_length: int = 1024
    max_completion_length: int = 1024
    truncation_policy: str = "response_preserving"
    prompt_trim_side: Literal["left", "right"] = "left"
    max_collapsed_pair_fraction: float = 0.0


class DPOTrainingConfig(BaseModel):
    """Trainer hyperparameters for DPO alignment."""

    model_config = ConfigDict(frozen=True)

    bf16: bool = True
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 5.0e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    num_train_epochs: int = 1
    seed: int = 42
    smoke_max_steps: int = 50


class DPOConfig(BaseModel):
    """Validated DPO configuration parsed from YAML."""

    model_config = ConfigDict(frozen=True)

    comparator_contract: str
    model: DPOModelConfig
    dpo: DPOCoreConfig
    training: DPOTrainingConfig


def load_dpo_config(path: Path) -> DPOConfig:
    """Load and validate a DPO YAML configuration using ``yaml.safe_load`` only."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in DPO config: {path}")
    return DPOConfig.model_validate(loaded)


def validate_dpo_prerequisites(
    *,
    mode: Literal["smoke", "full"],
    dpo_config: DPOConfig,
    contract: ComparatorContract,
    gate0_report: Gate0Report,
    gate2a_report: Gate2SignalReport,
    gate1_dpo_report: Gate1SmokeReport | None = None,
) -> list[str]:
    """Return blocking errors preventing DPO execution (empty list means safe to run)."""
    errors: list[str] = []

    if not contract.has_pinned_revisions():
        errors.append("Comparator contract does not contain strict 40-hex pinned SHAs.")
    if dpo_config.model.repo_id != contract.base_model.repo_id:
        errors.append(
            f"DPO repo_id {dpo_config.model.repo_id!r} mismatches contract "
            f"{contract.base_model.repo_id!r}."
        )
    if dpo_config.model.enable_thinking:
        errors.append("ADR-0001 requires enable_thinking=False for latency parity.")
    if dpo_config.dpo.truncation_policy != "response_preserving":
        errors.append(
            f"DPO requires truncation_policy='response_preserving', "
            f"got {dpo_config.dpo.truncation_policy!r}."
        )
    if dpo_config.dpo.max_collapsed_pair_fraction != 0.0:
        errors.append("DPO requires max_collapsed_pair_fraction == 0.0.")

    if gate0_report.base_model_repo_id != contract.base_model.repo_id:
        errors.append(
            f"Gate 0 base_model_repo_id {gate0_report.base_model_repo_id!r} mismatches contract "
            f"{contract.base_model.repo_id!r}."
        )
    if gate0_report.status != "PASS":
        errors.append(f"Gate 0 preflight status is {gate0_report.status!r}; expected 'PASS'.")
    if not gate0_report.revisions_pinned:
        errors.append("Gate 0 report indicates revisions_pinned=False.")
    if gate0_report.dpo_preflight.collapsed_pair_fraction != 0.0:
        errors.append(
            "Gate 0 collapsed_pair_fraction is "
            f"{gate0_report.dpo_preflight.collapsed_pair_fraction}; expected 0.0."
        )

    if gate2a_report.gate != "signal" or gate2a_report.stage != "sft":
        errors.append(
            f"Expected Gate 2A signal report for stage='sft', got "
            f"gate={gate2a_report.gate!r}, stage={gate2a_report.stage!r}."
        )
    if gate2a_report.status != "PASS":
        errors.append(
            f"Gate 2A SFT signal report status is {gate2a_report.status!r}; expected 'PASS'."
        )

    if mode == "full":
        if gate1_dpo_report is None:
            errors.append("DPO --mode full requires a passing --gate1-dpo-report.")
        else:
            if gate1_dpo_report.gate != "smoke" or gate1_dpo_report.stage != "dpo":
                errors.append(
                    f"Expected Gate 1 smoke report for stage='dpo', got "
                    f"gate={gate1_dpo_report.gate!r}, stage={gate1_dpo_report.stage!r}."
                )
            if gate1_dpo_report.base_revision_sha != contract.base_model.revision_sha:
                errors.append(
                    f"Gate 1 DPO base_revision_sha {gate1_dpo_report.base_revision_sha!r} "
                    f"mismatches contract {contract.base_model.revision_sha!r}."
                )
            if gate1_dpo_report.status != "PASS":
                errors.append(
                    f"Gate 1 DPO smoke status is {gate1_dpo_report.status!r}; expected 'PASS'."
                )

    return errors


def build_dpo_run_plan(
    *,
    mode: Literal["smoke", "full"],
    dpo_config: DPOConfig,
    contract: ComparatorContract,
    sft_adapter_dir: Path,
    train_jsonl: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build the resolved DPO execution plan for dry-run inspection and logging."""
    max_steps = dpo_config.training.smoke_max_steps if mode == "smoke" else -1
    return {
        "stage": "dpo",
        "mode": mode,
        "base_model_repo_id": contract.base_model.repo_id,
        "base_revision_sha": contract.base_model.revision_sha,
        "sft_adapter_dir": str(sft_adapter_dir),
        "enable_thinking": dpo_config.model.enable_thinking,
        "trust_remote_code": False,
        "beta": dpo_config.dpo.beta,
        "loss_type": dpo_config.dpo.loss_type,
        "truncation_policy": dpo_config.dpo.truncation_policy,
        "max_length": dpo_config.dpo.max_length,
        "max_prompt_length": dpo_config.dpo.max_prompt_length,
        "max_completion_length": dpo_config.dpo.max_completion_length,
        "max_steps": max_steps,
        "train_jsonl": str(train_jsonl),
        "output_dir": str(output_dir),
    }


def _pretruncate_dpo_rows(
    train_jsonl: Path,
    tokenizer: Any,
    dpo_config: DPOConfig,
) -> list[dict[str, str]]:
    """Apply response-preserving truncation before TRL DPOTrainer (fail if any collapse)."""
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    eos_token_id = (
        raw_eos if isinstance(raw_eos, int) and not isinstance(raw_eos, bool) else 2
    )
    rows: list[dict[str, str]] = []
    collapsed_ids: list[str] = []
    for raw_line in train_jsonl.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        pair = DPOPreferencePair.model_validate_json(stripped)
        truncated = truncate_dpo_pair_response_preserving(
            pair,
            tokenizer,
            max_length=dpo_config.dpo.max_length,
            max_prompt_length=dpo_config.dpo.max_prompt_length,
            max_completion_length=dpo_config.dpo.max_completion_length,
            eos_token_id=eos_token_id,
            prompt_trim_side=dpo_config.dpo.prompt_trim_side,
        )
        if truncated.collapsed:
            collapsed_ids.append(pair.pair_id)
            continue
        prompt_text = tokenizer.decode(truncated.prompt_ids, skip_special_tokens=False)
        chosen_text = tokenizer.decode(truncated.chosen_response_ids, skip_special_tokens=False)
        rejected_text = tokenizer.decode(
            truncated.rejected_response_ids, skip_special_tokens=False
        )
        rows.append({"prompt": prompt_text, "chosen": chosen_text, "rejected": rejected_text})
    if collapsed_ids:
        raise ValueError(
            f"DPO pre-truncation detected {len(collapsed_ids)} collapsed pair(s): "
            f"{collapsed_ids[:5]}"
        )
    return rows


def _execute_gpu_dpo(
    *,
    mode: Literal["smoke", "full"],
    dpo_config: DPOConfig,
    contract: ComparatorContract,
    sft_adapter_dir: Path,
    train_jsonl: Path,
    output_dir: Path,
) -> None:
    """Execute DPO alignment on GPU using lazy ML imports and ``trust_remote_code=False``."""
    try:
        import torch  # type: ignore[import-not-found]
        from datasets import Dataset  # type: ignore[import-not-found]
        from peft import PeftModel  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
        from trl import DPOConfig as TrlDPOConfig  # type: ignore[import-not-found]
        from trl import DPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies are missing. Install optional extra with: "
            "uv sync --extra hf --extra train"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        contract.base_model.repo_id,
        revision=contract.base_model.revision_sha,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = dpo_config.dpo.prompt_trim_side

    pretruncated = _pretruncate_dpo_rows(train_jsonl, tokenizer, dpo_config)
    dataset = Dataset.from_list(pretruncated)

    dtype = torch.bfloat16 if dpo_config.training.bf16 else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        contract.base_model.repo_id,
        revision=contract.base_model.revision_sha,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=False,
    )
    model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir), is_trainable=True)

    max_steps = dpo_config.training.smoke_max_steps if mode == "smoke" else -1
    output_dir.mkdir(parents=True, exist_ok=True)
    # trl 1.x removed ``max_prompt_length`` (prompt budget is enforced by pre-truncation above);
    # transformers v5 accepts float warmup ratios on ``warmup_steps``.
    training_args = TrlDPOConfig(
        output_dir=str(output_dir),
        beta=dpo_config.dpo.beta,
        loss_type=dpo_config.dpo.loss_type,
        bf16=dpo_config.training.bf16,
        max_length=dpo_config.dpo.max_length,
        per_device_train_batch_size=dpo_config.training.per_device_train_batch_size,
        gradient_accumulation_steps=dpo_config.training.gradient_accumulation_steps,
        learning_rate=dpo_config.training.learning_rate,
        lr_scheduler_type=dpo_config.training.lr_scheduler_type,
        warmup_steps=dpo_config.training.warmup_ratio,
        num_train_epochs=dpo_config.training.num_train_epochs,
        max_steps=max_steps,
        seed=dpo_config.training.seed,
        save_safetensors=True,
        report_to=[],
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Gate-checked DPO alignment for Qwen3-8B (supports CPU --dry-run)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dpo_qwen3_8b.yaml"),
        help="Path to DPO YAML config.",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=None,
        help="Override comparator contract YAML path.",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help="Run 50-step smoke gate or full DPO run.",
    )
    parser.add_argument(
        "--gate0-report",
        type=Path,
        default=Path("artifacts/gate_records/gate0_report.json"),
        help="Path to passing Gate 0 report JSON.",
    )
    parser.add_argument(
        "--gate2a-report",
        type=Path,
        default=Path("artifacts/gate_records/gate2a_sft_signal.json"),
        help="Path to passing Gate 2A SFT signal report JSON.",
    )
    parser.add_argument(
        "--gate1-dpo-report",
        type=Path,
        default=None,
        help="Path to passing Gate 1 DPO smoke report (required for --mode full).",
    )
    parser.add_argument(
        "--sft-adapter-dir",
        type=Path,
        default=Path("outputs/sft_qwen3_8b"),
        help="Verified SFT LoRA adapter directory.",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("artifacts/local/curated/dpo_train.jsonl"),
        help="Curated DPO training JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dpo_qwen3_8b"),
        help="Output directory for DPO adapter weights.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs and gate records without importing CUDA/Unsloth.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    dpo_config = load_dpo_config(args.config)
    contract_path = args.contract or Path(dpo_config.comparator_contract)
    contract = load_comparator_contract(contract_path)
    gate0_report = load_gate_report(args.gate0_report, Gate0Report)
    gate2a_report = load_gate_report(args.gate2a_report, Gate2SignalReport)
    gate1_dpo_report = (
        load_gate_report(args.gate1_dpo_report, Gate1SmokeReport)
        if args.gate1_dpo_report is not None
        else None
    )

    errors = validate_dpo_prerequisites(
        mode=args.mode,
        dpo_config=dpo_config,
        contract=contract,
        gate0_report=gate0_report,
        gate2a_report=gate2a_report,
        gate1_dpo_report=gate1_dpo_report,
    )
    if errors:
        sys.stderr.write(json.dumps({"status": "BLOCKED", "errors": errors}, indent=2) + "\n")
        return 1

    plan = build_dpo_run_plan(
        mode=args.mode,
        dpo_config=dpo_config,
        contract=contract,
        sft_adapter_dir=args.sft_adapter_dir,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
    )
    if args.dry_run:
        plan["status"] = "DRY_RUN_OK"
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return 0

    _execute_gpu_dpo(
        mode=args.mode,
        dpo_config=dpo_config,
        contract=contract,
        sft_adapter_dir=args.sft_adapter_dir,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
