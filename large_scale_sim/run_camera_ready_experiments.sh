#!/usr/bin/env bash
# Compatibility entry point for the recovered Table 7 vNMSE workflow.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
elif command -v python3 >/dev/null 2>&1; then
    python_bin="$(command -v python3)"
elif type module >/dev/null 2>&1; then
    module load python/3.8.5
    python_bin="$(command -v python3)"
else
    echo "error: Python 3 was not found; set PYTHON_BIN to a Python 3 executable" >&2
    exit 1
fi

args=(
    --log-n "${LOG_N:-13}"
    --trials "${NTRIALS:-1}"
    --repeats "${REPEATS:-4}"
    --seed-start "${SEED:-6}"
    --num-chunks "${NUM_CHUNKS:-524288}"
    --bucket-size "${BUCKET_SIZE:-16}"
    --chunk-batch-size "${CHUNK_BATCH_SIZE:-64}"
    --input-distribution "${INPUT_DISTRIBUTION:-double_lognormal}"
)
if [[ -n "${RESULTS_DIR:-}" ]]; then
    args+=(--output-dir "$RESULTS_DIR")
fi
exec "$python_bin" "$script_dir/run_table7.py" "${args[@]}" "$@"
