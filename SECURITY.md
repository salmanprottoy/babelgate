# Security Policy

## Supported Versions

Only the latest minor release line receives security fixes.

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes (current development line, M0–M5 complete; real L4 GPU Gate 0–3 pilot archived) |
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

## Known Security Gaps (v0.1.0 / M5)

These controls are explicitly **not yet implemented** at Milestone M5 (real L4 GPU pilot executed via Colab Pro; Docker image and Kubernetes Helm chart remain lint/template-verified only):

- **Automated SCA/SAST & secret scanning:** Offline CPU CI (`.github/workflows/preflight-and-ci.yml`) is active with all three GitHub Actions pinned to full 40-hex commit SHAs (`actions/checkout`, `astral-sh/setup-uv`, `azure/setup-helm`), and CodeQL default code scanning is enabled on the public repository. Automated `pip-audit` dependency scanning and secret-scanning gates are not yet configured.
- **Artifact signing:** Gate 3 SHA-256 manifests detect tampering relative to the committed record (and reject symlinks, pickle suffixes, and zero-tensor `.safetensors` files), but cryptographic signing (e.g., Sigstore/cosign) is not yet configured.
- **Gate 3 clean-load probe scope:** `src/babelgate/train/release_gate.py` validates JSON metadata and binary `.safetensors` headers/tensor byte offsets in an isolated subprocess without running a full `AutoModel` forward pass, and marks omitted rank-save evidence as `unverified_not_provided` unless `--rank-evidence-json` is provided.
- **Local `tokenizer.json` digest enforcement scope:** `tokenizer_json_sha256` is pinned in `configs/comparator_contract.yaml` and enforced by `curate_datasets.py --mode hub` (both downloaded and cached bytes), and cross-host `Authorization` header stripping is enforced everywhere via `src/babelgate/_http.py`. However, the `tokenizer_fertility --hf-models` CLI enforces SHA-256 only when `#<sha256>` is supplied, and `load_hf_tokenizer_from_json` cache verification remains opt-in when `expected_sha256` is omitted.
- **Container & Kubernetes runtime verification:** `infra/docker/Dockerfile.vllm` (`vllm/vllm-openai:v0.36.0`, non-root `10001:10001`; live Colab sweeps used `vllm 0.33.0`) and `infra/helm/babelgate-vllm/` (`allowPrivilegeEscalation: false`, `capabilities.drop: ["ALL"]`, `automountServiceAccountToken: false`, `readOnlyRootFilesystem: false` with `/tmp` `emptyDir` for runtime caches) are lint/template-verified only—API authentication/TLS termination, network policies, and live GPU cluster deployment checks have not yet been executed.
