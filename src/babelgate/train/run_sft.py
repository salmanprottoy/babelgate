"""Stage 1 QLoRA SFT runner with Gate 0/1 enforcement and CPU-safe dry-run mode."""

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
    IGNORE_INDEX,
    ComparatorContract,
    Gate0Report,
    load_comparator_contract,
)
from babelgate.train.gates import Gate1SmokeReport, load_gate_report


class SFTModelConfig(BaseModel):
    """Model section of ``configs/sft_qwen3_8b.yaml``."""

    model_config = ConfigDict(frozen=True)

    repo_id: str
    enable_thinking: bool = False
    load_in_4bit: bool = True
    torch_dtype: str = "bf16"


class LoRAConfig(BaseModel):
    """LoRA adapter hyperparameters."""

    model_config = ConfigDict(frozen=True)

    r: int
    alpha: int
    dropout: float = 0.0
    target_modules: list[str]


class SFTTrainingConfig(BaseModel):
    """Trainer hyperparameters for QLoRA SFT."""

    model_config = ConfigDict(frozen=True)

    bf16: bool = True
    max_seq_length: int = 2048
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2.0e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    num_train_epochs: int = 1
    seed: int = 42
    smoke_max_steps: int = 50


class LossMaskingConfig(BaseModel):
    """Label-masking invariants enforced before training starts."""

    model_config = ConfigDict(frozen=True)

    assistant_only: bool = True
    ignore_index: int = IGNORE_INDEX


class SFTConfig(BaseModel):
    """Validated SFT configuration parsed from YAML."""

    model_config = ConfigDict(frozen=True)

    comparator_contract: str
    model: SFTModelConfig
    lora: LoRAConfig
    training: SFTTrainingConfig
    loss_masking: LossMaskingConfig


def load_sft_config(path: Path) -> SFTConfig:
    """Load and validate an SFT YAML configuration using ``yaml.safe_load`` only."""
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in SFT config: {path}")
    return SFTConfig.model_validate(loaded)


def validate_sft_prerequisites(
    *,
    mode: Literal["smoke", "full"],
    sft_config: SFTConfig,
    contract: ComparatorContract,
    gate0_report: Gate0Report,
    gate1_report: Gate1SmokeReport | None = None,
) -> list[str]:
    """Return blocking errors preventing SFT execution (empty list means safe to run)."""
    errors: list[str] = []

    if not contract.has_pinned_revisions():
        errors.append("Comparator contract does not contain strict 40-hex pinned SHAs.")
    if sft_config.model.repo_id != contract.base_model.repo_id:
        errors.append(
            f"SFT repo_id {sft_config.model.repo_id!r} mismatches contract "
            f"{contract.base_model.repo_id!r}."
        )
    if sft_config.model.enable_thinking:
        errors.append("ADR-0001 requires enable_thinking=False for latency parity.")
    if not sft_config.loss_masking.assistant_only:
        errors.append("SFT requires loss_masking.assistant_only=True.")
    if sft_config.loss_masking.ignore_index != IGNORE_INDEX:
        errors.append(
            f"SFT requires loss_masking.ignore_index={IGNORE_INDEX}, "
            f"got {sft_config.loss_masking.ignore_index}."
        )

    if gate0_report.base_model_repo_id != contract.base_model.repo_id:
        errors.append(
            f"Gate 0 base_model_repo_id {gate0_report.base_model_repo_id!r} mismatches contract "
            f"{contract.base_model.repo_id!r}."
        )
    if gate0_report.status != "PASS":
        errors.append(f"Gate 0 preflight status is {gate0_report.status!r}; expected 'PASS'.")
    if not gate0_report.revisions_pinned:
        errors.append("Gate 0 report indicates revisions_pinned=False.")
    if gate0_report.sft_label_mask_audit.prompt_mask_fraction != 1.0:
        errors.append(
            "Gate 0 prompt_mask_fraction is "
            f"{gate0_report.sft_label_mask_audit.prompt_mask_fraction}; expected 1.0."
        )
    if gate0_report.decontamination.contaminated_rows != 0:
        errors.append(
            "Gate 0 contaminated_rows is "
            f"{gate0_report.decontamination.contaminated_rows}; expected 0."
        )

    if mode == "full":
        if gate1_report is None:
            errors.append("SFT --mode full requires a passing --gate1-report.")
        else:
            if gate1_report.gate != "smoke" or gate1_report.stage != "sft":
                errors.append(
                    f"Expected Gate 1 smoke report for stage='sft', got "
                    f"gate={gate1_report.gate!r}, stage={gate1_report.stage!r}."
                )
            if gate1_report.base_revision_sha != contract.base_model.revision_sha:
                errors.append(
                    f"Gate 1 base_revision_sha {gate1_report.base_revision_sha!r} mismatches "
                    f"contract {contract.base_model.revision_sha!r}."
                )
            if gate1_report.status != "PASS":
                errors.append(
                    f"Gate 1 SFT smoke report status is {gate1_report.status!r}; expected 'PASS'."
                )

    return errors


def build_sft_run_plan(
    *,
    mode: Literal["smoke", "full"],
    sft_config: SFTConfig,
    contract: ComparatorContract,
    train_jsonl: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build the resolved SFT execution plan for dry-run inspection and logging."""
    max_steps = sft_config.training.smoke_max_steps if mode == "smoke" else -1
    return {
        "stage": "sft",
        "mode": mode,
        "base_model_repo_id": contract.base_model.repo_id,
        "base_revision_sha": contract.base_model.revision_sha,
        "enable_thinking": sft_config.model.enable_thinking,
        "trust_remote_code": False,
        "lora_r": sft_config.lora.r,
        "lora_alpha": sft_config.lora.alpha,
        "max_seq_length": sft_config.training.max_seq_length,
        "max_steps": max_steps,
        "loss_masking": sft_config.loss_masking.model_dump(),
        "train_jsonl": str(train_jsonl),
        "output_dir": str(output_dir),
    }


def _execute_gpu_sft(
    *,
    mode: Literal["smoke", "full"],
    sft_config: SFTConfig,
    contract: ComparatorContract,
    train_jsonl: Path,
    output_dir: Path,
) -> None:
    """Execute QLoRA SFT on GPU using lazy ML imports and ``trust_remote_code=False``."""
    try:
        import torch  # type: ignore[import-not-found]
        from datasets import load_dataset  # type: ignore[import-not-found]
        from peft import LoraConfig as PeftLoraConfig  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from trl import SFTConfig as TrlSFTConfig  # type: ignore[import-not-found]
        from trl import SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies are missing. Install optional extra with: "
            "uv sync --extra hf --extra train"
        ) from exc

    dataset = load_dataset("json", data_files=str(train_jsonl), split="train")
    tokenizer = AutoTokenizer.from_pretrained(
        contract.base_model.repo_id,
        revision=contract.base_model.revision_sha,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=sft_config.model.load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if sft_config.training.bf16 else torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        contract.base_model.repo_id,
        revision=contract.base_model.revision_sha,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=False,
    )
    peft_config = PeftLoraConfig(
        r=sft_config.lora.r,
        lora_alpha=sft_config.lora.alpha,
        lora_dropout=sft_config.lora.dropout,
        target_modules=sft_config.lora.target_modules,
        task_type="CAUSAL_LM",
    )

    max_steps = sft_config.training.smoke_max_steps if mode == "smoke" else -1
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep conversational ``messages`` column intact so TRL computes assistant-only loss
    # via ``apply_chat_template(..., return_assistant_tokens_mask=True)``; transformers v5
    # accepts float warmup ratios on ``warmup_steps``.
    training_args = TrlSFTConfig(
        output_dir=str(output_dir),
        bf16=sft_config.training.bf16,
        max_length=sft_config.training.max_seq_length,
        per_device_train_batch_size=sft_config.training.per_device_train_batch_size,
        gradient_accumulation_steps=sft_config.training.gradient_accumulation_steps,
        learning_rate=sft_config.training.learning_rate,
        lr_scheduler_type=sft_config.training.lr_scheduler_type,
        warmup_steps=sft_config.training.warmup_ratio,
        num_train_epochs=sft_config.training.num_train_epochs,
        max_steps=max_steps,
        seed=sft_config.training.seed,
        assistant_only_loss=True,
        chat_template_kwargs={"enable_thinking": False},
        save_safetensors=True,
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Gate-checked QLoRA SFT for Qwen3-8B (supports CPU --dry-run)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sft_qwen3_8b.yaml"),
        help="Path to SFT YAML config.",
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
        help="Run 50-step smoke gate or full SFT run.",
    )
    parser.add_argument(
        "--gate0-report",
        type=Path,
        default=Path("artifacts/gate_records/gate0_report.json"),
        help="Path to passing Gate 0 report JSON.",
    )
    parser.add_argument(
        "--gate1-report",
        type=Path,
        default=None,
        help="Path to passing Gate 1 SFT smoke report (required for --mode full).",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("artifacts/local/curated/sft_train.jsonl"),
        help="Curated SFT training JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sft_qwen3_8b"),
        help="Output directory for LoRA adapter weights.",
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

    sft_config = load_sft_config(args.config)
    contract_path = args.contract or Path(sft_config.comparator_contract)
    contract = load_comparator_contract(contract_path)
    gate0_report = load_gate_report(args.gate0_report, Gate0Report)
    gate1_report = (
        load_gate_report(args.gate1_report, Gate1SmokeReport)
        if args.gate1_report is not None
        else None
    )

    errors = validate_sft_prerequisites(
        mode=args.mode,
        sft_config=sft_config,
        contract=contract,
        gate0_report=gate0_report,
        gate1_report=gate1_report,
    )
    if errors:
        sys.stderr.write(json.dumps({"status": "BLOCKED", "errors": errors}, indent=2) + "\n")
        return 1

    plan = build_sft_run_plan(
        mode=args.mode,
        sft_config=sft_config,
        contract=contract,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
    )
    if args.dry_run:
        plan["status"] = "DRY_RUN_OK"
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return 0

    _execute_gpu_sft(
        mode=args.mode,
        sft_config=sft_config,
        contract=contract,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
