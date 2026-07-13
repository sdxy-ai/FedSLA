#!/usr/bin/env bash
set -Eeuo pipefail

# General topology-skew runner for the necessary OpenFGL baselines:
#   gcfl_plus
#   fedstar
#
# Example:
#   DATASET=NCI1 CLIENTS=5 SEEDS="0 1 2" \
#     bash scripts/run_topology_external_decision_v1.sh

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET="${DATASET:-NCI1}"
CLIENTS="${CLIENTS:-5}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-gcfl_plus fedstar}"

RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
PREFIX="${PREFIX:-decisionv1}"
FORCE="${FORCE:-0}"

GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"
GRAPH_DATA_ON_CPU="${GRAPH_DATA_ON_CPU:-1}"

GCFL_EPS1="${GCFL_EPS1:-0.05}"
GCFL_EPS2="${GCFL_EPS2:-0.1}"
GCFL_SEQ_LENGTH="${GCFL_SEQ_LENGTH:-5}"
GCFL_STANDARDIZE="${GCFL_STANDARDIZE:-0}"

FEDSTAR_N_RW="${FEDSTAR_N_RW:-16}"
FEDSTAR_N_DG="${FEDSTAR_N_DG:-16}"
FEDSTAR_TYPE_INIT="${FEDSTAR_TYPE_INIT:-rw_dg}"

DATASET_LOWER="$(printf '%s' "${DATASET}" | tr '[:upper:]' '[:lower:]')"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_DIR:-logs/topo${CLIENTS}_${PREFIX}_external_${DATASET_LOWER}_${ROUNDS}r_${STAMP}}"
ARCHIVE_ROOT="${RESULT_ROOT}/_${PREFIX}_archives/${STAMP}"

mkdir -p "${LOG_DIR}" "${RESULT_ROOT}"

check_method() {
    case "$1" in
        gcfl_plus|fedstar) ;;
        *)
            echo "[ERROR] Unsupported external method: $1" >&2
            exit 2
            ;;
    esac
}

is_complete() {
    local metrics="$1"
    local clients_csv="$2"
    "${PYTHON_BIN}" - "${metrics}" "${clients_csv}" "${ROUNDS}" "${CLIENTS}" <<'PY'
import sys
from pathlib import Path
import pandas as pd

metrics_path = Path(sys.argv[1])
clients_path = Path(sys.argv[2])
rounds = int(sys.argv[3])
clients = int(sys.argv[4])

if not metrics_path.is_file() or not clients_path.is_file():
    raise SystemExit(1)

try:
    metrics = pd.read_csv(metrics_path)
    client_metrics = pd.read_csv(clients_path)
except Exception:
    raise SystemExit(1)

metric_round = next(
    (c for c in ("current_round", "curr_round", "round") if c in metrics.columns),
    None,
)
client_round = next(
    (c for c in ("current_round", "curr_round", "round") if c in client_metrics.columns),
    None,
)
client_id = next(
    (c for c in ("client_id", "client", "client_idx", "cid") if c in client_metrics.columns),
    None,
)

ok = (
    metric_round is not None
    and client_round is not None
    and client_id is not None
    and len(metrics) == rounds
    and metrics[metric_round].nunique() == rounds
    and len(client_metrics) == rounds * clients
    and client_metrics[client_round].nunique() == rounds
    and client_metrics[client_id].nunique() == clients
    and client_metrics.duplicated([client_round, client_id]).sum() == 0
)
raise SystemExit(0 if ok else 1)
PY
}

run_one() {
    local method="$1"
    local seed="$2"
    check_method "${method}"

    local split_file="${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${seed}.json"
    local exp="topo${CLIENTS}_${PREFIX}_${DATASET_LOWER}_${method}_${ROUNDS}r"
    local out_dir="${RESULT_ROOT}/${exp}_seed_${seed}"
    local metrics="${out_dir}/metrics.csv"
    local clients_csv="${out_dir}/client_metrics.csv"
    local log_file="${LOG_DIR}/${exp}_seed_${seed}.log"

    if [[ ! -f "${split_file}" ]]; then
        echo "[ERROR] Missing canonical split: ${split_file}" >&2
        exit 3
    fi

    if is_complete "${metrics}" "${clients_csv}" && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${out_dir}"
        return 0
    fi

    if [[ -e "${out_dir}" && "${FORCE}" == "1" ]]; then
        mkdir -p "${ARCHIVE_ROOT}"
        mv "${out_dir}" "${ARCHIVE_ROOT}/"
        echo "[ARCHIVE] ${out_dir} -> ${ARCHIVE_ROOT}/"
    fi

    local method_args=()
    case "${method}" in
        gcfl_plus)
            method_args=(
                --algorithm gcfl_plus
                --model gin
                --gcfl_eps1 "${GCFL_EPS1}"
                --gcfl_eps2 "${GCFL_EPS2}"
                --gcfl_seq_length "${GCFL_SEQ_LENGTH}"
                --gcfl_standardize "${GCFL_STANDARDIZE}"
            )
            ;;
        fedstar)
            method_args=(
                --algorithm fedstar
                --model gin
                --fedstar_n_rw "${FEDSTAR_N_RW}"
                --fedstar_n_dg "${FEDSTAR_N_DG}"
                --fedstar_type_init "${FEDSTAR_TYPE_INIT}"
            )
            ;;
    esac

    echo "================================================================"
    echo "Experiment      : ${exp}_seed_${seed}"
    echo "Method          : ${method}"
    echo "Dataset/clients : ${DATASET}/${CLIENTS}"
    echo "Rounds/seed     : ${ROUNDS}/${seed}"
    echo "Split           : ${split_file}"
    echo "Output          : ${out_dir}"
    echo "================================================================"

    set +e
    "${PYTHON_BIN}" run_exp.py \
        --exp "${exp}" \
        --seed "${seed}" \
        --split_file "${split_file}" \
        --result_root "${RESULT_ROOT}" \
        --use_cuda "${USE_CUDA}" \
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
        --global_epochs "${GLOBAL_EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --hid_dim "${HID_DIM}" \
        --num_layers "${NUM_LAYERS}" \
        --dropout "${DROPOUT}" \
        --local_lr "${LOCAL_LR}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --agg_weight sample \
        --graph_data_on_cpu "${GRAPH_DATA_ON_CPU}" \
        --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
        "${method_args[@]}" \
        2>&1 | tee "${log_file}"
    status="${PIPESTATUS[0]}"
    set -e

    if [[ "${status}" -ne 0 ]]; then
        echo "${exp}_seed_${seed} FAILED status=${status}" \
            | tee -a "${LOG_DIR}/failed.txt"
        exit "${status}"
    fi

    if ! is_complete "${metrics}" "${clients_csv}"; then
        echo "${exp}_seed_${seed} INCOMPLETE" \
            | tee -a "${LOG_DIR}/failed.txt"
        exit 4
    fi

    echo "${exp}_seed_${seed} OK" \
        | tee -a "${LOG_DIR}/finished.txt"
}

for seed in ${SEEDS}; do
    for method in ${METHODS}; do
        run_one "${method}" "${seed}"
    done
done

echo "[DONE] External topology experiments"
echo "Logs: ${LOG_DIR}"