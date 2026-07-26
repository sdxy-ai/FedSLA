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
PREFIX="${PREFIX:-protocolv3}"
FORCE="${FORCE:-0}"
MODES="${MODES:-endpoint_probe delta_probe endpoint_zero delta_zero}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET_LOWER="$(
  printf '%s' "${DATASET}" |
  tr '[:upper:]' '[:lower:]'
)"
LOG_DIR="logs/${PREFIX}_${DATASET_LOWER}_${ROUNDS}r"
mkdir -p "${LOG_DIR}"

mode_values() {
    local mode="$1"
    case "${mode}" in
        endpoint_probe)
            echo "endpoint on"
            ;;
        delta_probe)
            echo "delta on"
            ;;
        endpoint_zero)
            echo "endpoint zero"
            ;;
        delta_zero)
            echo "delta zero"
            ;;
        *)
            echo "[FATAL] Unknown mode ${mode}" >&2
            exit 2
            ;;
    esac
}

complete() {
    local directory="$1"
    "${PYTHON_BIN}" - \
        "${directory}" \
        "${ROUNDS}" \
        "${CLIENTS}" <<'PY'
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

def resolve(frame, names):
    return next(
        (
            name
            for name in names
            if name in frame.columns
        ),
        None,
    )

round_col = resolve(
    global_frame,
    ["current_round", "curr_round", "round"],
)
client_round_col = resolve(
    client_frame,
    ["current_round", "curr_round", "round"],
)
client_col = resolve(
    client_frame,
    ["client_id", "client", "client_idx", "cid"],
)

valid = (
    round_col is not None
    and client_round_col is not None
    and client_col is not None
    and global_frame[round_col].nunique() >= rounds
    and client_frame[client_round_col].nunique() >= rounds
    and client_frame[client_col].nunique() == clients
)

raise SystemExit(0 if valid else 1)
PY
}

run_one() {
    local seed="$1"
    local mode="$2"
    local values
    values="$(mode_values "${mode}")"
    local aggregation="${values%% *}"
    local probe="${values##* }"

    local split="results/canonical_splits/topo_${DATASET}${CLIENTS}_seed${seed}.json"
    local exp="${PREFIX}_${mode}_${DATASET_LOWER}_hytg_sp_gin_protocol_v3_${ROUNDS}r"
    local directory="results/${exp}_seed_${seed}"
    local log="${LOG_DIR}/${exp}_seed_${seed}.log"

    if [[ ! -f "${split}" ]]; then
        echo "[FATAL] Missing ${split}" >&2
        exit 3
    fi

    if complete "${directory}" && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${directory}"
        return
    fi

    if [[ -d "${directory}" && "${FORCE}" == "1" ]]; then
        mv \
          "${directory}" \
          "${directory}.archive_$(date +%Y%m%d_%H%M%S)"
    fi

    echo
    echo "================================================================================"
    echo "protocol-v3 seed=${seed} mode=${mode}"
    echo "aggregation=${aggregation} probe=${probe}"
    echo "================================================================================"

    PYTHONHASHSEED="${seed}" \
    CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS}" \
    MKL_NUM_THREADS="${MKL_NUM_THREADS}" \
    HYTG_PROTOCOL_V3_AGG="${aggregation}" \
    HYTG_PROTOCOL_V3_PROBE="${probe}" \
    SPECTRAL_GAMMA_MAX=0.0 \
    SPECTRAL_GATE_EVAL_SOURCE=official_val \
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
        --algorithm hytg_sp_gin_protocol_v3 \
        --model gin \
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
        --cache_graph_batches 1 \
        --sp_k 7 \
        --sp_eps 0.00000001 \
        --sp_feature_norm graph_fro \
        --sp_signature_mode log_delta \
        --sp_max_batches 0 \
        --hytg_seq_length 5 \
        --hytg_split_start 5 \
        --hytg_split_dispersion 0.35 \
        --hytg_split_gain_min 0.10 \
        --hytg_min_cluster_size 2 \
        --hytg_max_clusters 1 \
        --hytg_standardize 0 \
        --hytg_common_init 1 \
        2>&1 | tee "${log}"
}

for seed in ${SEEDS}; do
    for mode in ${MODES}; do
        run_one "${seed}" "${mode}"
    done
done

echo "[DONE] protocol-v3 runs completed."
