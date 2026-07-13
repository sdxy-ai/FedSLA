#!/usr/bin/env bash
set -Eeuo pipefail

# Master entry point for one topology-skew scenario.
#
# NCI1-5 full path:
#   DATASET=NCI1 CLIENTS=5 SEEDS="0 1 2" \
#     bash scripts/run_topology_decision_path_v1.sh
#
# PROTEINS-10 full path:
#   DATASET=PROTEINS CLIENTS=10 SEEDS="0 1 2" \
#     bash scripts/run_topology_decision_path_v1.sh
#
# Run selected stages only:
#   STAGES="splits internal route" ...
#   STAGES="external fedssp analyze" ...

DATASET="${DATASET:-NCI1}"
CLIENTS="${CLIENTS:-5}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
PREFIX="${PREFIX:-decisionv1}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
FORCE="${FORCE:-0}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"

STAGES="${STAGES:-splits internal external fedssp route analyze}"
INTERNAL_METHODS="${INTERNAL_METHODS:-global_cheb bsr_only}"
EXTERNAL_METHODS="${EXTERNAL_METHODS:-gcfl_plus fedstar}"
ANALYSIS_METHODS="${ANALYSIS_METHODS:-global_cheb bsr_only gcfl_plus fedstar fedssp}"

has_stage() {
    local target="$1"
    for stage in ${STAGES}; do
        if [[ "${stage}" == "${target}" ]]; then
            return 0
        fi
    done
    return 1
}

echo "================================================================"
echo "FedSLA-BSR decision path"
echo "Dataset/clients : ${DATASET}/${CLIENTS}"
echo "Rounds/seeds    : ${ROUNDS}/${SEEDS}"
echo "Stages          : ${STAGES}"
echo "Prefix          : ${PREFIX}"
echo "================================================================"

if has_stage splits; then
    seed_csv="$(printf '%s' "${SEEDS}" | tr ' ' ',')"
    "${PYTHON_BIN}" scripts/make_topology_canonical_splits.py \
        --root ./data \
        --out_dir "${SPLIT_DIR}" \
        --datasets "${DATASET}" \
        --clients "${CLIENTS}" \
        --seeds "${seed_csv}"
fi

if has_stage internal; then
    GPU="${GPU}" \
    USE_CUDA="${USE_CUDA}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    ROUNDS="${ROUNDS}" \
    SEEDS="${SEEDS}" \
    METHODS="${INTERNAL_METHODS}" \
    PREFIX="${PREFIX}" \
    RESULT_ROOT="${RESULT_ROOT}" \
    SPLIT_DIR="${SPLIT_DIR}" \
    FORCE="${FORCE}" \
    CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES}" \
    bash scripts/run_topology_internal_decision_v1.sh
fi

if has_stage external; then
    GPU="${GPU}" \
    USE_CUDA="${USE_CUDA}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    ROUNDS="${ROUNDS}" \
    SEEDS="${SEEDS}" \
    METHODS="${EXTERNAL_METHODS}" \
    PREFIX="${PREFIX}" \
    RESULT_ROOT="${RESULT_ROOT}" \
    SPLIT_DIR="${SPLIT_DIR}" \
    FORCE="${FORCE}" \
    CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES}" \
    bash scripts/run_topology_external_decision_v1.sh
fi

if has_stage fedssp; then
    GPU="${GPU}" \
    USE_CUDA="${USE_CUDA}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    ROUNDS="${ROUNDS}" \
    SEEDS="${SEEDS}" \
    PREFIX="${PREFIX}" \
    RESULT_ROOT="${RESULT_ROOT}" \
    SPLIT_DIR="${SPLIT_DIR}" \
    FORCE="${FORCE}" \
    bash scripts/run_fedssp_topology_decision_v1.sh
fi

if has_stage route; then
    "${PYTHON_BIN}" scripts/analyze_bsr_route_mechanism_v1.py \
        --result-root "${RESULT_ROOT}" \
        --dataset "${DATASET}" \
        --clients "${CLIENTS}" \
        --rounds "${ROUNDS}" \
        --seeds ${SEEDS} \
        --prefix "${PREFIX}" \
        --method bsr_only \
        --strict
fi

if has_stage analyze; then
    "${PYTHON_BIN}" scripts/analyze_topology_decision_v1.py \
        --result-root "${RESULT_ROOT}" \
        --dataset "${DATASET}" \
        --clients "${CLIENTS}" \
        --rounds "${ROUNDS}" \
        --seeds ${SEEDS} \
        --methods ${ANALYSIS_METHODS} \
        --prefix "${PREFIX}" \
        --strict
fi

echo "[DONE] Decision path completed for ${DATASET}/${CLIENTS}"