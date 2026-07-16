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
    echo "FedSSP official strict: ${dataset}/${CLIENTS}, rounds=${ROUNDS}, seeds=${SEEDS}"
    echo "================================================================"

    PYTHONHASHSEED=0 \
    GPU="${GPU}" \
    USE_CUDA=1 \
    PYTHON_BIN="${PYTHON_BIN}" \
    DATASET="${dataset}" \
    CLIENTS="${CLIENTS}" \
    ROUNDS="${ROUNDS}" \
    SEEDS="${SEEDS}" \
    PREFIX="${PREFIX}" \
    RESULT_ROOT=./results \
    SPLIT_DIR=./results/canonical_splits \
    FORCE="${FORCE}" \
    LOCAL_EPOCH=5 \
    LR=0.001 \
    WEIGHT_DECAY=0.0005 \
    NLAYER=2 \
    HIDDEN=64 \
    DROPOUT=0.5 \
    BATCH_SIZE="${BATCH_SIZE:-4}" \
    TYPE_INIT=rw_dg \
    N_RW=16 \
    N_DG=16 \
    MOMENTUM=0.5 \
    TAU_WEIGHT=100.0 \
    HEAD=4 \
    bash scripts/run_fedssp_topology_decision_v1.sh
done
