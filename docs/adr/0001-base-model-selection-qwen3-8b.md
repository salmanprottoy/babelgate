# ADR-0001: Base Model Selection — `Qwen3-8B`

**Status:** Accepted (with `Gemma-3-4B-it` retained as a low-VRAM tokenizer comparator)

## Context

English-centric tokenizers fragment agglutinative Finnish words and multi-byte Bangla script into excessive subword tokens, wasting sequence budget and increasing the risk of DPO prompt/completion truncation bugs. The primary model must provide strong baseline coverage across English (`en`), Finnish (`fi`), and Bangla (`bn`) while remaining practical to fine-tune with 4-bit QLoRA on a single 16–24 GB GPU (e.g., L4 or A100).

## Considered Options

1. `Llama-3.1-8B-Instruct` — strong English and Western European baseline, but higher subword fertility overhead on Bangla script.
2. `Qwen3-8B` — 119-language pretraining with dual thinking/non-thinking modes, paired with `Gemma-3-4B-it` (262K SentencePiece vocabulary) as a tokenizer fertility comparator.

## Decision

Select `Qwen3-8B` (non-thinking mode for direct instruction latency parity) as the primary SFT -> DPO base model, preceded by an automated `tokens/word` fertility audit comparing `Qwen3` against `Gemma-3` across `en`, `fi`, and `bn`.

## Consequences

- **Gained:** Strong multilingual starting point that fits cleanly inside single-GPU QLoRA memory budgets.
- **Trade-off:** Full SFT -> DPO training across multiple base families doubles compute cost; `Gemma-3-4B-it` is therefore scoped as a tokenizer and Stage 0/base comparator unless multi-GPU budget is allocated.
