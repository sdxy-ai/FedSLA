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
PREFIX="${PREFIX:-decisionv1}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

for dataset in ${DATASETS}; do
    echo "================================================================"
    echo "FedStar strict: ${dataset}/${CLIENTS}, rounds=${ROUNDS}, seeds=${SEEDS}"
    echo "================================================================"

    PYTHONHASHSEED=0 \
    GPU="${GPU}" \
    USE_CUDA=1 \
    PYTHON_BIN="${PYTHON_BIN}" \
    DATASET="${dataset}" \
    CLIENTS="${CLIENTS}" \
    ROUNDS="${ROUNDS}" \
    SEEDS="${SEEDS}" \
    METHODS="fedstar" \
    PREFIX="${PREFIX}" \
    RESULT_ROOT=./results \
    SPLIT_DIR=./results/canonical_splits \
    FORCE="${FORCE}" \
    GLOBAL_EPOCHS=5 \
    BATCH_SIZE=32 \
    HID_DIM=64 \
    NUM_LAYERS=2 \
    DROPOUT=0.5 \
    LOCAL_LR=0.001 \
    WEIGHT_DECAY=0.0005 \
    CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}" \
    GRAPH_DATA_ON_CPU=1 \
    FEDSTAR_N_RW=16 \
    FEDSTAR_N_DG=16 \
    FEDSTAR_TYPE_INIT=rw_dg \
    bash scripts/run_topology_external_decision_v1.sh
done
