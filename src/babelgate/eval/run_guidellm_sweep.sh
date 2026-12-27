#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_guidellm_sweep.sh --base-url URL --model NAME --serving-mode MODE --gpu-type TYPE --output PATH [options]

Required:
  --base-url URL          OpenAI-compatible API base URL (e.g. http://127.0.0.1:8000/v1)
  --model NAME            Served model name registered on the vLLM endpoint
  --serving-mode MODE     One of: bf16_merged, awq, fp8, dynamic_lora
  --gpu-type TYPE         GPU hardware identifier (e.g. L4-24GB, A100-40GB, A100-80GB)
  --output PATH           Destination path for raw sweep manifest JSON

Optional:
  --hourly-cost-usd USD   Optional hourly GPU cost in USD (omit on compute-unit runtimes like Colab)
  --cost-basis BASIS      One of: unset, user_assumed, provider_list (auto-derived if omitted)
  --evidence-type TYPE    One of: real_gpu, mock_ci, offline_fixture (default: real_gpu)
  --concurrencies LIST    Space-separated concurrency levels (default: "1 2 4 8 16 32 64")
  --dry-run               Print resolved guidellm 0.9.x run commands without calling network or GPU
  -h, --help              Show this help message
EOF
}

BASE_URL=""
MODEL=""
SERVING_MODE=""
GPU_TYPE=""
HOURLY_COST_USD=""
COST_BASIS=""
EVIDENCE_TYPE="real_gpu"
CONCURRENCIES="1 2 4 8 16 32 64"
OUTPUT=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      BASE_URL="${2:-}"
      shift 2
      ;;
    --model)
      MODEL="${2:-}"
      shift 2
      ;;
    --serving-mode)
      SERVING_MODE="${2:-}"
      shift 2
      ;;
    --gpu-type)
      GPU_TYPE="${2:-}"
      shift 2
      ;;
    --hourly-cost-usd)
      HOURLY_COST_USD="${2:-}"
      shift 2
      ;;
    --cost-basis)
      COST_BASIS="${2:-}"
      shift 2
      ;;
    --evidence-type)
      EVIDENCE_TYPE="${2:-}"
      shift 2
      ;;
    --concurrencies)
      CONCURRENCIES="${2:-}"
      shift 2
      ;;
    --output)
      OUTPUT="${2:-}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${BASE_URL}" || -z "${MODEL}" || -z "${SERVING_MODE}" || -z "${GPU_TYPE}" || -z "${OUTPUT}" ]]; then
  echo "ERROR: --base-url, --model, --serving-mode, --gpu-type, and --output are required." >&2
  usage >&2
  exit 2
fi

case "${SERVING_MODE}" in
  bf16_merged|awq|fp8|dynamic_lora) ;;
  *)
    echo "ERROR: --serving-mode must be one of bf16_merged|awq|fp8|dynamic_lora (got '${SERVING_MODE}')." >&2
    exit 2
    ;;
esac

case "${EVIDENCE_TYPE}" in
  real_gpu|mock_ci|offline_fixture) ;;
  *)
    echo "ERROR: --evidence-type must be one of real_gpu|mock_ci|offline_fixture (got '${EVIDENCE_TYPE}')." >&2
    exit 2
    ;;
esac

if [[ -n "${HOURLY_COST_USD}" && ! "${HOURLY_COST_USD}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "ERROR: --hourly-cost-usd must be a non-negative number (got '${HOURLY_COST_USD}')." >&2
  exit 2
fi

if [[ -z "${COST_BASIS}" ]]; then
  if [[ -n "${HOURLY_COST_USD}" ]]; then
    COST_BASIS="user_assumed"
  else
    COST_BASIS="unset"
  fi
fi

case "${COST_BASIS}" in
  unset|user_assumed|provider_list) ;;
  *)
    echo "ERROR: --cost-basis must be one of unset|user_assumed|provider_list (got '${COST_BASIS}')." >&2
    exit 2
    ;;
esac

read -r -a CONC_ARRAY <<< "${CONCURRENCIES}"
if [[ "${#CONC_ARRAY[@]}" -eq 0 ]]; then
  echo "ERROR: --concurrencies must contain at least one positive integer." >&2
  exit 2
fi

for conc in "${CONC_ARRAY[@]}"; do
  if [[ ! "${conc}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: Invalid concurrency '${conc}'; expected positive integer." >&2
    exit 2
  fi
done

BASE_URL_CLEAN="${BASE_URL%/}"
TARGET_URL="${BASE_URL_CLEAN%/v1}"
HEALTH_URL="${TARGET_URL}/health"

OUT_DIR="$(dirname "${OUTPUT}")"
OUT_BASE="$(basename "${OUTPUT}")"
OUT_STEM="${OUT_BASE%.json}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] evidence_type=${EVIDENCE_TYPE}"
  echo "[dry-run] serving_mode=${SERVING_MODE}"
  echo "[dry-run] model=${MODEL}"
  echo "[dry-run] gpu_type=${GPU_TYPE}"
  echo "[dry-run] hourly_cost_usd=${HOURLY_COST_USD:-unset}"
  echo "[dry-run] cost_basis=${COST_BASIS}"
  echo "[dry-run] target_url=${TARGET_URL}"
  echo "[dry-run] health_url=${HEALTH_URL}"
  echo "[dry-run] concurrencies=${CONCURRENCIES}"
  echo "[dry-run] manifest_output=${OUTPUT}"
  for conc in "${CONC_ARRAY[@]}"; do
    CONC_OUT="${OUT_DIR}/${OUT_STEM}_c${conc}.json"
    CMD=(
      guidellm run
      --backend "kind=openai_http,target=${TARGET_URL},model=${MODEL}"
      --profile "kind=concurrent,streams=${conc}"
      --data "kind=synthetic_text,prompt_tokens=256,output_tokens=128"
      --constraint "kind=max_duration,seconds=60"
      --output "kind=json,path=${CONC_OUT}"
    )
    printf '[dry-run] command (c=%s):' "${conc}"
    printf ' %q' "${CMD[@]}"
    printf '\n'
  done
  exit 0
fi

if ! command -v guidellm >/dev/null 2>&1; then
  echo "ERROR: guidellm CLI not found on PATH. Install with: pip install 'guidellm[recommended]==0.9.0'" >&2
  exit 1
fi

echo "Checking endpoint health: ${HEALTH_URL}"
if ! curl -fsS --max-time 10 "${HEALTH_URL}" >/dev/null; then
  echo "ERROR: Health check failed at ${HEALTH_URL}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

SWEEP_FILES=()
for conc in "${CONC_ARRAY[@]}"; do
  CONC_OUT="${OUT_DIR}/${OUT_STEM}_c${conc}.json"
  echo "Running GuideLLM sweep: serving_mode=${SERVING_MODE}, concurrency=${conc}"
  guidellm run \
    --backend "kind=openai_http,target=${TARGET_URL},model=${MODEL}" \
    --profile "kind=concurrent,streams=${conc}" \
    --data "kind=synthetic_text,prompt_tokens=256,output_tokens=128" \
    --constraint "kind=max_duration,seconds=60" \
    --output "kind=json,path=${CONC_OUT}"
  SWEEP_FILES+=("${CONC_OUT}")
done

uv run python - "${OUTPUT}" "${EVIDENCE_TYPE}" "${SERVING_MODE}" "${MODEL}" "${GPU_TYPE}" "${HOURLY_COST_USD}" "${COST_BASIS}" "${TARGET_URL}" "${CONCURRENCIES}" "${SWEEP_FILES[@]}" <<'PY'
import json
import sys
from pathlib import Path

output_path = Path(sys.argv[1])
hourly_raw = sys.argv[6]
manifest = {
    "manifest_kind": "raw_guidellm_sweep_manifest",
    "evidence_type": sys.argv[2],
    "parsed_into_scorecard": False,
    "serving_mode": sys.argv[3],
    "model_name": sys.argv[4],
    "gpu_type": sys.argv[5],
    "hourly_gpu_cost_usd": float(hourly_raw) if hourly_raw else None,
    "cost_basis": sys.argv[7],
    "target_url": sys.argv[8],
    "concurrencies": [int(x) for x in sys.argv[9].split()],
    "sweep_files": sys.argv[10:],
}
output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
echo "Wrote raw sweep manifest: ${OUTPUT}"
