# Security Policy

## Supported Versions

Only the latest minor release line receives security fixes.

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes (current development line, M0–M1 complete) |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Do **not** open a public GitHub issue for security vulnerabilities. Report them privately using one of these channels:

1. **GitHub Security Advisories (preferred):** [Open a private advisory](https://github.com/salmanprottoy/babelgate/security/advisories/new)
2. **Email:** `salman.prottoy@gmail.com` (include `[babelgate security]` in the subject line)

Please include:
- Affected version, commit SHA, or configuration file
- Minimal reproduction steps (avoid sharing live tokens, credentials, or private datasets)
- Impact assessment and suggested remediation, if known

### Response Targets

| Stage | Target |
| --- | --- |
| Acknowledgment | Within 3 business days |
| Initial triage & remediation plan | Within 7 business days |

## Model Artifact & Supply-Chain Integrity Policy

Machine learning pipelines execute untrusted deserialization and remote code paths if left unchecked. BabelGate enforces the following rules:

- **`safetensors`-only weights:** Release artifacts and checkpoint inventories must use `safetensors` rather than `pickle`-based formats (`.bin`, `.pt`, `.pth`).
- **No unsafe deserialization:** Never use `pickle`, `torch.load(..., weights_only=False)`, `eval`, or `yaml.load`. All YAML parsing must use `yaml.safe_load`.
- **Safe remote model loading:** Model and tokenizer loaders must default to `trust_remote_code=False`. Enabling remote code execution requires explicit caller opt-in and review of the pinned repository commit SHA.
- **Pinned revisions:** Comparator contracts require exact model and tokenizer revision SHAs before GPU benchmarking or release promotion (placeholder `<PIN_EXACT_...>` values must fail release-mode gating).
- **Gate 3 verification:** Before publishing any checkpoint, Gate 3 generates a full SHA-256 hash manifest covering every weight shard, index, config, and tokenizer file, paired with a clean subprocess load-probe exit check.

## Inference & Evidence Privacy Policy

- **No raw prompt logging by default:** `BABELGATE_LOG_RAW_PROMPTS` defaults to `false`. Inference logs should capture operational metadata (request ID, active adapter, token counts, latency, error codes) rather than user payloads.
- **No secrets or private data in evidence bundles:** Never commit `.env` files, `HF_TOKEN`, `VLLM_API_KEY`, private prompts, or proprietary evaluation examples into `artifacts/gate_records/` or `artifacts/benchmarks/`.

## Known Security Gaps (v0.1.0 / M1)

These controls are explicitly **not yet implemented** at Milestone M1 and are tracked for M2–M5:

- **Automated SCA/SAST & secret scanning:** Offline CPU CI (`.github/workflows/preflight-and-ci.yml`) is active, but no `pip-audit` dependency scan, SAST, or secret-scanning gate is configured yet, and workflow actions are currently pinned by major tag (`@v4`, `@v5`) rather than full commit SHA.
- **Artifact signing:** Gate 3 SHA-256 manifests detect tampering relative to the committed record, but cryptographic signing (e.g., Sigstore/cosign) is not yet configured.
- **Local `tokenizer.json` digest verification:** `load_hf_tokenizer_from_json` records `tokenizer.json` SHA-256 digests but does not yet enforce a pinned `tokenizer_json_sha256` check against cached downloads.
- **Serving & Helm hardening:** The `vLLM` runtime image, API authentication/TLS termination, network policies, and Kubernetes GPU Helm chart security contexts are scheduled for M2–M5.
- **Release gate runner:** `src/babelgate/train/release_gate.py` (Gate 3 hash manifest writer and load probe) is not yet implemented at M1.
