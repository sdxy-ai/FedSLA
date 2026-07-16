#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
FORCE="${FORCE:-0}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"
FULL_PREFIX="${FULL_PREFIX:-pairv2full}"
NOSPLIT_PREFIX="${NOSPLIT_PREFIX:-pairv2nosplit}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

RUNNER="scripts/run_topology_external_decision_v1.sh"
MANIFEST_ROOT="results/gcfl_pairv2_manifests"

if [[ ! -f "${RUNNER}" ]]; then
    echo "[FATAL] Missing ${RUNNER}" >&2
    exit 2
fi

mkdir -p "${MANIFEST_ROOT}"

write_manifest() {
    local seed="$1"
    local manifest_dir="${MANIFEST_ROOT}/${DATASET,,}_seed_${seed}"
    mkdir -p "${manifest_dir}"

    {
        echo "timestamp=$(date -Iseconds)"
        echo "pwd=$(pwd)"
        echo "dataset=${DATASET}"
        echo "clients=${CLIENTS}"
        echo "rounds=${ROUNDS}"
        echo "seed=${seed}"
        echo "gpu=${GPU}"
        echo "python_bin=${PYTHON_BIN}"
        echo "cublas_workspace_config=${CUBLAS_WORKSPACE_CONFIG}"
        echo "omp_num_threads=${OMP_NUM_THREADS}"
        echo "mkl_num_threads=${MKL_NUM_THREADS}"
        echo "cache_graph_batches=${CACHE_GRAPH_BATCHES}"
        echo "full_prefix=${FULL_PREFIX}"
        echo "nosplit_prefix=${NOSPLIT_PREFIX}"
        echo "git_head=$(git rev-parse HEAD 2>/dev/null || echo UNKNOWN)"
        echo "git_branch=$(git branch --show-current 2>/dev/null || echo UNKNOWN)"
        echo "git_status_begin"
        git status --short 2>/dev/null || true
        echo "git_status_end"
    } > "${manifest_dir}/manifest.txt"

    "${PYTHON_BIN}" - <<'PY' > "${manifest_dir}/python_environment.txt"
import os
import platform
import sys

import numpy
import pandas
import torch

print("python", sys.version)
print("platform", platform.platform())
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("cudnn", torch.backends.cudnn.version())
print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("deterministic_enabled", torch.are_deterministic_algorithms_enabled())
print("CUBLAS_WORKSPACE_CONFIG", os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
print("PYTHONHASHSEED", os.environ.get("PYTHONHASHSEED"))
PY

    local split="results/canonical_splits/topo_${DATASET}${CLIENTS}_seed${seed}.json"
    sha256sum \
        "${RUNNER}" \
        run_exp.py \
        openfgl/flcore/gcfl_plus/client.py \
        openfgl/flcore/gcfl_plus/server.py \
        openfgl/task/graph_cls.py \
        "${split}" \
        > "${manifest_dir}/sha256.txt"

    git diff -- \
        "${RUNNER}" \
        run_exp.py \
        openfgl/flcore/gcfl_plus/client.py \
        openfgl/flcore/gcfl_plus/server.py \
        openfgl/task/graph_cls.py \
        > "${manifest_dir}/relevant_git_diff.patch" \
        || true

    nvidia-smi \
        > "${manifest_dir}/nvidia_smi.txt" \
        2>&1 || true
}

run_one() {
    local seed="$1"
    local prefix="$2"
    local eps1="$3"
    local eps2="$4"

    PYTHONHASHSEED="${seed}" \
    CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS}" \
    MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
    GPU="${GPU}" \
    USE_CUDA=1 \
    PYTHON_BIN="${PYTHON_BIN}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    ROUNDS="${ROUNDS}" \
    SEEDS="${seed}" \
    METHODS="gcfl_plus" \
    PREFIX="${prefix}" \
    RESULT_ROOT="./results" \
    SPLIT_DIR="./results/canonical_splits" \
    FORCE="${FORCE}" \
    GLOBAL_EPOCHS=5 \
    BATCH_SIZE=32 \
    HID_DIM=64 \
    NUM_LAYERS=2 \
    DROPOUT=0.5 \
    LOCAL_LR=0.001 \
    WEIGHT_DECAY=0.0005 \
    CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES}" \
    GRAPH_DATA_ON_CPU=1 \
    GCFL_EPS1="${eps1}" \
    GCFL_EPS2="${eps2}" \
    GCFL_SEQ_LENGTH=5 \
    GCFL_STANDARDIZE=0 \
    bash "${RUNNER}"
}

for seed in ${SEEDS}; do
    echo
    echo "================================================================================"
    echo "PAIRED GCFL+ REPRODUCTION dataset=${DATASET} seed=${seed}"
    echo "================================================================================"

    export PYTHONHASHSEED="${seed}"
    write_manifest "${seed}"

    # Full and No-Split are executed back-to-back from the same checked code.
    run_one "${seed}" "${FULL_PREFIX}" 0.05 0.1
    run_one "${seed}" "${NOSPLIT_PREFIX}" 0.0 1e30
done

echo
echo "[DONE] Paired full/No-Split runs completed."
