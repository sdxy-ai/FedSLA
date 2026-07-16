#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
PREFIX="${PREFIX:-decisionv1nosplit}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"

RUNNER="scripts/run_topology_external_decision_v1.sh"
SPLIT_DIR="./results/canonical_splits"

if [[ ! -f "${RUNNER}" ]]; then
    echo "[FATAL] Missing ${RUNNER}" >&2
    exit 2
fi

for dataset in ${DATASETS}; do
    for seed in ${SEEDS}; do
        split="${SPLIT_DIR}/topo_${dataset}${CLIENTS}_seed${seed}.json"
        if [[ ! -f "${split}" ]]; then
            echo "[FATAL] Missing canonical split: ${split}" >&2
            exit 3
        fi
    done
done

echo "========================================================================"
echo "GCFL+ NO-SPLIT STRICT CONTROL"
echo "Datasets       : ${DATASETS}"
echo "Clients        : ${CLIENTS}"
echo "Rounds         : ${ROUNDS}"
echo "Seeds          : ${SEEDS}"
echo "Prefix         : ${PREFIX}"
echo "Disable split  : eps1=0.0, eps2=1e30"
echo "========================================================================"

for dataset in ${DATASETS}; do
    GPU="${GPU}" \
    USE_CUDA=1 \
    PYTHON_BIN="${PYTHON_BIN}" \
    DATASET="${dataset}" \
    CLIENTS="${CLIENTS}" \
    ROUNDS="${ROUNDS}" \
    SEEDS="${SEEDS}" \
    METHODS="gcfl_plus" \
    PREFIX="${PREFIX}" \
    RESULT_ROOT="./results" \
    SPLIT_DIR="${SPLIT_DIR}" \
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
    GCFL_EPS1=0.0 \
    GCFL_EPS2=1e30 \
    GCFL_SEQ_LENGTH=5 \
    GCFL_STANDARDIZE=0 \
    bash "${RUNNER}"
done

echo
echo "[DONE] GCFL+ No-Split strict control completed or skipped."
