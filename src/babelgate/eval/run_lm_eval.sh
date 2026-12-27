#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_lm_eval.sh --base-url URL --model NAME --variant {base|sft|dpo} --output PATH [options]

Required:
  --base-url URL       OpenAI-compatible API base URL (e.g. http://127.0.0.1:8000/v1)
  --model NAME         Served model name registered on the vLLM endpoint
  --variant VARIANT    One of: base, sft, dpo
  --output PATH        Destination path for lm-eval JSON output

Optional:
  --contract PATH      Path to comparator contract YAML (default: configs/comparator_contract.yaml)
  --tasks CSV          Override comma-separated task list (defaults to contract benchmarks)
  --limit N            Limit samples per task (positive integer, e.g. 200 for Gate 2 signal)
  --dry-run            Print the resolved lm_eval command without calling network or GPU
  -h, --help           Show this help message
EOF
}

BASE_URL=""
MODEL=""
VARIANT=""
CONTRACT="configs/comparator_contract.yaml"
TASKS_OVERRIDE=""
OUTPUT=""
LIMIT=""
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
    --variant)
      VARIANT="${2:-}"
      shift 2
      ;;
    --contract)
      CONTRACT="${2:-}"
      shift 2
      ;;
    --tasks)
      TASKS_OVERRIDE="${2:-}"
      shift 2
      ;;
    --output)
      OUTPUT="${2:-}"
      shift 2
      ;;
    --limit)
      LIMIT="${2:-}"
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

if [[ -z "${BASE_URL}" || -z "${MODEL}" || -z "${VARIANT}" || -z "${OUTPUT}" ]]; then
  echo "ERROR: --base-url, --model, --variant, and --output are required." >&2
  usage >&2
  exit 2
fi

case "${VARIANT}" in
  base|sft|dpo) ;;
  *)
    echo "ERROR: --variant must be one of base|sft|dpo (got '${VARIANT}')." >&2
    exit 2
    ;;
esac

if [[ -n "${LIMIT}" && ! "${LIMIT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --limit must be a positive integer (got '${LIMIT}')." >&2
  exit 2
fi

if [[ ! -f "${CONTRACT}" ]]; then
  echo "ERROR: Contract file not found: ${CONTRACT}" >&2
  exit 2
fi

# Extract benchmarks and pinned decoding parameters using yaml.safe_load only.
PARSED_OUTPUT="$(
  uv run python - "${CONTRACT}" <<'PY'
import sys
import yaml

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = yaml.safe_load(fh)

if not isinstance(data, dict):
    raise SystemExit("Contract YAML root must be a mapping")

decoding = data["decoding"]
benchmarks = data["benchmarks"]
if not isinstance(benchmarks, list) or not benchmarks:
    raise SystemExit("Contract YAML must define a non-empty benchmarks list")

print(decoding["temperature"])
print(decoding["top_p"])
print(decoding["max_tokens"])
print(decoding["seed"])
print(",".join(str(task) for task in benchmarks))
PY
)"

LINES=()
while IFS= read -r line; do
  LINES+=("${line}")
done <<< "${PARSED_OUTPUT}"

if [[ "${#LINES[@]}" -ne 5 ]]; then
  echo "ERROR: Failed to parse decoding params and benchmarks from ${CONTRACT}" >&2
  exit 1
fi

TEMPERATURE="${LINES[0]}"
TOP_P="${LINES[1]}"
MAX_TOKENS="${LINES[2]}"
SEED="${LINES[3]}"
TASKS_CSV="${LINES[4]}"

if [[ -n "${TASKS_OVERRIDE}" ]]; then
  TASKS_CSV="${TASKS_OVERRIDE}"
fi

BASE_URL_CLEAN="${BASE_URL%/}"
HEALTH_URL="${BASE_URL_CLEAN%/v1}/health"

CMD=(
  lm_eval
  --model local-completions
  --model_args "model=${MODEL},base_url=${BASE_URL_CLEAN}/completions,num_concurrent=1,max_retries=3,tokenized_requests=False"
  --tasks "${TASKS_CSV}"
  --gen_kwargs "temperature=${TEMPERATURE},top_p=${TOP_P},max_gen_toks=${MAX_TOKENS}"
  --seed "${SEED}"
  --output_path "${OUTPUT}"
)

if [[ -n "${LIMIT}" ]]; then
  CMD+=(--limit "${LIMIT}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] variant=${VARIANT}"
  echo "[dry-run] contract=${CONTRACT}"
  echo "[dry-run] health_url=${HEALTH_URL}"
  echo "[dry-run] tasks=${TASKS_CSV}"
  echo "[dry-run] decoding=temperature:${TEMPERATURE},top_p:${TOP_P},max_tokens:${MAX_TOKENS},seed:${SEED}"
  echo "[dry-run] preflight=lm_eval.tasks.TaskManager validation runs before GPU execution"
  printf '[dry-run] command:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

if ! command -v lm_eval >/dev/null 2>&1; then
  echo "ERROR: lm_eval CLI not found on PATH. Install with: pip install 'lm-eval[vllm]==0.4.13'" >&2
  exit 1
fi

# Fail fast on unknown task names before spending GPU time.
echo "Validating lm-eval task names: ${TASKS_CSV}"
python3 - "${TASKS_CSV}" <<'PY'
import sys
from lm_eval.tasks import TaskManager

requested = [t.strip() for t in sys.argv[1].split(",") if t.strip()]
available = set(TaskManager().all_tasks)
missing = [t for t in requested if t not in available]
if missing:
    raise SystemExit(
        f"ERROR: Unknown lm-eval task(s): {missing}. "
        "Update configs/comparator_contract.yaml or pass --tasks / custom --include_path."
    )
print(f"All {len(requested)} tasks verified in lm_eval.tasks.TaskManager.")
PY

echo "Checking endpoint health: ${HEALTH_URL}"
if ! curl -fsS --max-time 10 "${HEALTH_URL}" >/dev/null; then
  echo "ERROR: Health check failed at ${HEALTH_URL}" >&2
  exit 1
fi

OUT_DIR="$(dirname "${OUTPUT}")"
OUT_BASE="$(basename "${OUTPUT}")"
OUT_STEM="${OUT_BASE%.json}"
META_OUT="${OUT_DIR}/${OUT_STEM}.meta.json"
mkdir -p "${OUT_DIR}"

echo "Running lm-eval for variant=${VARIANT}, model=${MODEL}"
"${CMD[@]}"

uv run python - "${META_OUT}" "${VARIANT}" "${MODEL}" "${CONTRACT}" "${TASKS_CSV}" "${TEMPERATURE}" "${TOP_P}" "${MAX_TOKENS}" "${SEED}" "${LIMIT}" "${OUTPUT}" <<'PY'
import json
import sys
from pathlib import Path

meta = {
    "variant": sys.argv[2],
    "model_name": sys.argv[3],
    "contract_path": sys.argv[4],
    "tasks": [t for t in sys.argv[5].split(",") if t],
    "decoding": {
        "temperature": float(sys.argv[6]),
        "top_p": float(sys.argv[7]),
        "max_tokens": int(sys.argv[8]),
        "seed": int(sys.argv[9]),
    },
    "limit": int(sys.argv[10]) if sys.argv[10] else None,
    "lm_eval_output_path": sys.argv[11],
    "parsed_into_scorecard": False,
}
Path(sys.argv[1]).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
PY
echo "Wrote lm-eval run metadata: ${META_OUT}"
