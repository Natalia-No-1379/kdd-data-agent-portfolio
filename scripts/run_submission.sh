#!/usr/bin/env bash
set -Eeuo pipefail

LOG_FILE="${LOG_FILE:-/logs/runtime.log}"
CONFIG_PATH="${CONFIG_PATH:-/tmp/submission_config.yaml}"

mkdir -p /logs /output
touch "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

require_env() {
    local name="$1"
    if [[ -z "${!name:-}" ]]; then
        echo "Missing required environment variable: ${name}" >&2
        exit 64
    fi
}

require_env MODEL_API_URL
require_env MODEL_API_KEY
require_env MODEL_NAME

if [[ ! -d /input ]]; then
    echo "Missing dataset root: /input" >&2
    exit 66
fi

export DATA_AGENT_SELECTIVE_CONSISTENCY="${DATA_AGENT_SELECTIVE_CONSISTENCY:-1}"
export DATA_AGENT_SELECTIVE_CONSISTENCY_EXTRA_ATTEMPTS="${DATA_AGENT_SELECTIVE_CONSISTENCY_EXTRA_ATTEMPTS:-1}"
export DATA_AGENT_SELECTIVE_CONSISTENCY_MAX_EXTRA_TASKS="${DATA_AGENT_SELECTIVE_CONSISTENCY_MAX_EXTRA_TASKS:-90}"
export DATA_AGENT_BOARD_MODE="${DATA_AGENT_BOARD_MODE:-auto}"
export DATA_AGENT_A_TOTAL_BUDGET_SECONDS="${DATA_AGENT_A_TOTAL_BUDGET_SECONDS:-6900}"
export DATA_AGENT_A_MIN_REMAINING_SECONDS="${DATA_AGENT_A_MIN_REMAINING_SECONDS:-300}"
export DATA_AGENT_A_TASK_SOFT_TIMEOUT_SECONDS="${DATA_AGENT_A_TASK_SOFT_TIMEOUT_SECONDS:-360}"
export DATA_AGENT_A_CANDIDATE_SOFT_TIMEOUT_SECONDS="${DATA_AGENT_A_CANDIDATE_SOFT_TIMEOUT_SECONDS:-210}"
export DATA_AGENT_A_REPAIR_SOFT_TIMEOUT_SECONDS="${DATA_AGENT_A_REPAIR_SOFT_TIMEOUT_SECONDS:-150}"
export DATA_AGENT_B_TOTAL_BUDGET_SECONDS="${DATA_AGENT_B_TOTAL_BUDGET_SECONDS:-41400}"
export DATA_AGENT_B_MIN_REMAINING_SECONDS="${DATA_AGENT_B_MIN_REMAINING_SECONDS:-1800}"
export DATA_AGENT_B_TASK_SOFT_TIMEOUT_SECONDS="${DATA_AGENT_B_TASK_SOFT_TIMEOUT_SECONDS:-300}"
export DATA_AGENT_B_CANDIDATE_SOFT_TIMEOUT_SECONDS="${DATA_AGENT_B_CANDIDATE_SOFT_TIMEOUT_SECONDS:-180}"
export DATA_AGENT_B_REPAIR_SOFT_TIMEOUT_SECONDS="${DATA_AGENT_B_REPAIR_SOFT_TIMEOUT_SECONDS:-120}"
export SUBMISSION_MAX_WORKERS="${SUBMISSION_MAX_WORKERS:-4}"
export SUBMISSION_TASK_TIMEOUT_SECONDS="${SUBMISSION_TASK_TIMEOUT_SECONDS:-420}"

export CONFIG_PATH
TMP_RUN_ROOT="${TMP_RUN_ROOT:-/tmp/dabench_runs}"
mkdir -p "$TMP_RUN_ROOT"
export TMP_RUN_ROOT

export RUN_ID="${RUN_ID:-submission_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
RUN_DIR="${TMP_RUN_ROOT}/${RUN_ID}"

echo "Starting DABench submission run."
echo "Dataset root: /input"
echo "Output dir: /output"
echo "Temporary run dir: ${RUN_DIR}"
echo "Run id: ${RUN_ID}"
echo "DATA_AGENT_BOARD_MODE: ${DATA_AGENT_BOARD_MODE}"
echo "DATA_AGENT_SELECTIVE_CONSISTENCY_MAX_EXTRA_TASKS: ${DATA_AGENT_SELECTIVE_CONSISTENCY_MAX_EXTRA_TASKS}"
echo "DATA_AGENT_B_TOTAL_BUDGET_SECONDS: ${DATA_AGENT_B_TOTAL_BUDGET_SECONDS}"
echo "DATA_AGENT_B_MIN_REMAINING_SECONDS: ${DATA_AGENT_B_MIN_REMAINING_SECONDS}"
echo "DATA_AGENT_B_TASK_SOFT_TIMEOUT_SECONDS: ${DATA_AGENT_B_TASK_SOFT_TIMEOUT_SECONDS}"
echo "DATA_AGENT_B_CANDIDATE_SOFT_TIMEOUT_SECONDS: ${DATA_AGENT_B_CANDIDATE_SOFT_TIMEOUT_SECONDS}"
echo "DATA_AGENT_B_REPAIR_SOFT_TIMEOUT_SECONDS: ${DATA_AGENT_B_REPAIR_SOFT_TIMEOUT_SECONDS}"
echo "SUBMISSION_MAX_WORKERS: ${SUBMISSION_MAX_WORKERS}"
echo "SUBMISSION_TASK_TIMEOUT_SECONDS: ${SUBMISSION_TASK_TIMEOUT_SECONDS}"
echo "Command: uv run --frozen dabench run-benchmark --config ${CONFIG_PATH}"

python - <<'PY'
import json
import os
from pathlib import Path

config = {
    "dataset": {
        "root_path": "/input",
    },
    "agent": {
        "model": os.environ["MODEL_NAME"],
        "api_base": os.environ["MODEL_API_URL"],
        "api_key": os.environ["MODEL_API_KEY"],
        "max_steps": 24,
        "temperature": 0.0,
    },
    "run": {
        "output_dir": os.environ["TMP_RUN_ROOT"],
        "run_id": os.environ["RUN_ID"],
        "max_workers": int(os.environ.get("SUBMISSION_MAX_WORKERS", "4")),
        "task_timeout_seconds": int(os.environ.get("SUBMISSION_TASK_TIMEOUT_SECONDS", "420")),
    },
}

config_path = Path(os.environ.get("CONFIG_PATH", "/tmp/submission_config.yaml"))
config_path.write_text(json.dumps(config, indent=2) + "\n")
config_path.chmod(0o600)
PY

set +e
uv run --frozen dabench run-benchmark --config "$CONFIG_PATH"
status=$?
set -e

published=0

if [[ -d "$RUN_DIR" ]]; then
    shopt -s nullglob
    for task_dir in "$RUN_DIR"/task_*; do
        task_id="$(basename "$task_dir")"
        if [[ -f "$task_dir/prediction.csv" ]]; then
            mkdir -p "/output/${task_id}"
            cp "$task_dir/prediction.csv" "/output/${task_id}/prediction.csv"
            published=$((published + 1))
        fi
    done
    shopt -u nullglob
    echo "Published ${published} prediction.csv files to /output/task_<id>/prediction.csv."
else
    echo "Run directory was not created: ${RUN_DIR}" >&2
fi

if (( published > 0 )); then
    exit 0
fi

exit "$status"
