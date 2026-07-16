#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
SEEDS="${SEEDS:-0 1 2}"
MODES="${MODES:-original local_init_endpoint common_init_forked common_init_consuming}"
PREFIX="${PREFIX:-gcflbasev1}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"
RUN_ALPHA0="${RUN_ALPHA0:-1}"

DATASET_LOWER="$(printf '%s' "${DATASET}" | tr '[:upper:]' '[:lower:]')"
SPLIT_DIR="./results/canonical_splits"
LOG_DIR="logs/${PREFIX}_${DATASET_LOWER}_${ROUNDS}r"
mkdir -p "${LOG_DIR}"

is_complete() {
    local directory="$1"
    "${PYTHON_BIN}" - "${directory}" "${ROUNDS}" "${CLIENTS}" <<'PY'
import sys
from pathlib import Path
import pandas as pd

directory = Path(sys.argv[1])
rounds = int(sys.argv[2])
clients = int(sys.argv[3])
metrics = directory / "metrics.csv"
client_metrics = directory / "client_metrics.csv"

if not metrics.is_file() or not client_metrics.is_file():
    raise SystemExit(1)

global_frame = pd.read_csv(metrics)
client_frame = pd.read_csv(client_metrics)
round_col = next(
    (
        name
        for name in ("current_round", "curr_round", "round")
        if name in global_frame.columns
    ),
    None,
)
client_round_col = next(
    (
        name
        for name in ("current_round", "curr_round", "round")
        if name in client_frame.columns
    ),
    None,
)
client_col = next(
    (
        name
        for name in ("client_id", "client", "client_idx", "cid")
        if name in client_frame.columns
    ),
    None,
)
ok = (
    round_col is not None
    and client_round_col is not None
    and client_col is not None
    and global_frame[round_col].nunique() >= rounds
    and client_frame[client_round_col].nunique() >= rounds
    and client_frame[client_col].nunique() == clients
)
raise SystemExit(0 if ok else 1)
PY
}

run_alpha0() {
    local seed="$1"
    local alpha_prefix="${PREFIX}_alpha0_current"
    local directory="results/${alpha_prefix}_${DATASET_LOWER}_hytg_sp_gin_${ROUNDS}r_seed_${seed}"
    local log="${LOG_DIR}/${alpha_prefix}_seed${seed}.log"

    if is_complete "${directory}" && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${directory}"
        return
    fi

    PYTHONHASHSEED="${seed}" \
    CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS}" \
    MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
    FORCE=1 \
    GPU="${GPU}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    SEED="${seed}" \
    ROUNDS="${ROUNDS}" \
    PREFIX="${alpha_prefix}" \
    SPECTRAL_GAMMA_MAX=0.0 \
    SPECTRAL_GATE_EVAL_SOURCE=official_val \
    bash scripts/run_hytg_sp_gin_v20_graph_spectral_readout.sh \
        2>&1 | tee "${log}"
}

run_control() {
    local seed="$1"
    local mode="$2"
    local split="${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${seed}.json"
    local exp="topo${CLIENTS}_${PREFIX}_${mode}_${DATASET_LOWER}_gcfl_plus_control_${ROUNDS}r"
    local directory="results/${exp}_seed_${seed}"
    local log="${LOG_DIR}/${exp}_seed_${seed}.log"

    if [[ ! -f "${split}" ]]; then
        echo "[FATAL] Missing split ${split}" >&2
        exit 3
    fi

    if is_complete "${directory}" && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${directory}"
        return
    fi

    if [[ -d "${directory}" && "${FORCE}" == "1" ]]; then
        mv "${directory}" "${directory}.archive_$(date +%Y%m%d_%H%M%S)"
    fi

    echo
    echo "================================================================================"
    echo "GCFL BASE CONTROL dataset=${DATASET} seed=${seed} mode=${mode}"
    echo "================================================================================"

    PYTHONHASHSEED="${seed}" \
    CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS}" \
    MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
    GCFL_BASE_CONTROL_MODE="${mode}" \
    GCFL_BASE_CONTROL_STATE_AUDIT=1 \
    "${PYTHON_BIN}" run_exp.py \
        --exp "${exp}" \
        --seed "${seed}" \
        --split_file "${split}" \
        --result_root ./results \
        --use_cuda 1 \
        --gpuid "${GPU}" \
        --scenario graph_fl \
        --task graph_cls \
        --dataset "${DATASET}" \
        --simulation graph_fl_topology_skew \
        --clients "${CLIENTS}" \
        --split 0.6-0.2-0.2 \
        --train_val_test 0.6-0.2-0.2 \
        --rounds "${ROUNDS}" \
        --client_frac 1.0 \
        --global_epochs 5 \
        --batch_size 32 \
        --hid_dim 64 \
        --num_layers 2 \
        --dropout 0.5 \
        --local_lr 0.001 \
        --weight_decay 0.0005 \
        --agg_weight sample \
        --graph_data_on_cpu 1 \
        --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
        --algorithm gcfl_plus_control \
        --model gin \
        --gcfl_eps1 0.0 \
        --gcfl_eps2 1e30 \
        --gcfl_seq_length 5 \
        --gcfl_standardize 0 \
        2>&1 | tee "${log}"
}

for seed in ${SEEDS}; do
    if [[ "${RUN_ALPHA0}" == "1" ]]; then
        run_alpha0 "${seed}"
    fi
    for mode in ${MODES}; do
        run_control "${seed}" "${mode}"
    done
done

echo
echo "[DONE] GCFL base factorial controls completed."
