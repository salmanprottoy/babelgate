# ADR-0003: `vLLM` Serving-Mode Benchmark Matrix

**Status:** Accepted

## Context

Serving multilingual model adaptations involves concrete systems trade-offs between single merged-weight throughput, quantized memory savings, and dynamic per-language LoRA adapter routing. Benchmarking only one mode hides whether dynamic adapters or quantization violate production latency SLOs.

## Considered Options

1. Benchmark merged 16-bit weights exclusively.
2. Benchmark three serving configurations on identical GPU hardware using `GuideLLM`: (a) merged `bf16`, (b) quantized `AWQ`/`FP8`, and (c) base model plus dynamic LoRA (`--enable-lora`) adapters.

## Decision

Benchmark all three serving modes under identical concurrency sweeps and publish an empirical accuracy vs. TTFT vs. cost-per-1M-tokens Pareto table.

## Consequences

- **Gained:** Evidence-backed guidance showing when dynamic LoRA or quantization stays within latency and quality SLOs.
- **Trade-off:** Adds approximately 30 minutes of extra GPU benchmarking during Milestone M5.
