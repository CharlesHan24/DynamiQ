#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
simulator="${script_dir}/scale_sim.py"
run_stamp="$(date -u +%Y%m%d_%H%M%S)"
results_dir="${RESULTS_DIR:-${script_dir}/results/camera_ready_${run_stamp}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="${PYTHON_BIN}"
elif command -v python3 >/dev/null 2>&1; then
    python_bin="$(command -v python3)"
elif type module >/dev/null 2>&1; then
    module load python/3.8.5
    python_bin="$(command -v python3)"
else
    echo "error: Python 3 was not found; set PYTHON_BIN to a Python 3 executable" >&2
    exit 1
fi

if ! "${python_bin}" -c 'import numpy' >/dev/null 2>&1; then
    echo "error: ${python_bin} cannot import NumPy" >&2
    exit 1
fi

mkdir -p -- "${results_dir}"

# The defaults below reproduce the camera-ready experiment. Environment
# overrides are provided only to make artifact smoke testing inexpensive.
log_n="${LOG_N:-13}"
ntrials="${NTRIALS:-100}"
seed="${SEED:-6}"
num_chunks="${NUM_CHUNKS:-512}"
chunk_batch_size="${CHUNK_BATCH_SIZE:-64}"

common_args=(
    --min-log-n "${log_n}"
    --max-log-n "${log_n}"
    --ntrial "${ntrials}"
    --seed "${seed}"
    --num-chunks "${num_chunks}"
    --chunk-batch-size "${chunk_batch_size}"
    --dynamiq-bucket-size 16
    --dynamiq-super-bucket-size 256
    --mxfp8-bucket-size 32
    --dynamiq-bits 5 6 8.5
    --dynamiq-headroom-bits 0.625
    --dynamic-correlated-scale-rounding exact
    --quantizers MEE MXFP8
    --methods
        dynamic_correlated_hierarchical
        mxfp8_e4m3
        dynamic_correlated_hierarchical_butterfly
        mxfp8_e4m3_butterfly
)

echo "Running camera-ready large-scale simulations"
echo "Results directory: ${results_dir}"
echo "Configuration: N=$((1 << log_n)), b={5,6,8.5}, trials=${ntrials}, seed=${seed}"

for distribution in lognormal double_lognormal; do
    echo "Starting distribution: ${distribution}"
    "${python_bin}" -u "${simulator}" \
        "${common_args[@]}" \
        --input-distribution "${distribution}" \
        --progress-log "${results_dir}/${distribution}_progress.csv" \
        --output "${results_dir}/${distribution}_results.csv" \
        2>&1 | tee "${results_dir}/${distribution}.log"
done

echo "Completed all camera-ready simulations."
echo "Results are in: ${results_dir}"
