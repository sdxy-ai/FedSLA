#!/usr/bin/env bash
set -Eeuo pipefail

# General topology-skew runner for the frozen internal methods:
#   global_cheb : shared Chebyshev model without spectral routing
#   supa_v2     : single-relation spectral update routing
#   bsr_only    : frozen band-wise spectral routing, no Adapter/local head
#
# Examples:
#   DATASET=NCI1 CLIENTS=5 SEEDS="0 1 2" METHODS="global_cheb bsr_only" \
#     bash scripts/run_topology_internal_decision_v1.sh
#
#   DATASET=PROTEINS CLIENTS=10 SEEDS="0 1 2" \
#     bash scripts/run_topology_internal_decision_v1.sh

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET="${DATASET:-NCI1}"
CLIENTS="${CLIENTS:-5}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-global_cheb bsr_only}"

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
CHEB_K="${CHEB_K:-7}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"
GRAPH_DATA_ON_CPU="${GRAPH_DATA_ON_CPU:-1}"

SUPA_BETA="${SUPA_BETA:-0.5}"
SUPA_TAU="${SUPA_TAU:-0.5}"
SUPA_START_ROUND="${SUPA_START_ROUND:-1}"
SUPA_LAYERS="${SUPA_LAYERS:-conv2}"
SUPA_NORMALIZE="${SUPA_NORMALIZE:-l1}"
SUPA_INCLUDE_SAMPLE_WEIGHT="${SUPA_INCLUDE_SAMPLE_WEIGHT:-1}"
SUPA_CENTER_FINGERPRINT="${SUPA_CENTER_FINGERPRINT:-0}"
SUPA_MASK_SELF="${SUPA_MASK_SELF:-0}"
SUPA_ADAPTIVE_BETA="${SUPA_ADAPTIVE_BETA:-1}"
SUPA_MIN_BETA="${SUPA_MIN_BETA:-0}"
SUPA_CONF_THRESHOLD="${SUPA_CONF_THRESHOLD:-0}"
SUPA_BLEND_SCOPE="${SUPA_BLEND_SCOPE:-all}"

BSR_GRID_SIZE="${BSR_GRID_SIZE:-21}"
BSR_BAND_EDGES="${BSR_BAND_EDGES:-0,0.6666667,1.3333333,2}"
BSR_SIMILARITY="${BSR_SIMILARITY:-hybrid}"
BSR_DIRECTION_WEIGHT="${BSR_DIRECTION_WEIGHT:-0.5}"
BSR_ENERGY_TAU="${BSR_ENERGY_TAU:-0.25}"
BSR_RECON_RIDGE="${BSR_RECON_RIDGE:-0.001}"
BSR_BAND_GATE="${BSR_BAND_GATE:-1}"
BSR_CLASSIFIER_ROUTE="${BSR_CLASSIFIER_ROUTE:-energy_weighted}"
BSR_SAVE_ROUTES="${BSR_SAVE_ROUTES:-1}"
BSR_SAVE_ROUTE_EVERY="${BSR_SAVE_ROUTE_EVERY:-5}"

DATASET_LOWER="$(printf '%s' "${DATASET}" | tr '[:upper:]' '[:lower:]')"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_DIR:-logs/topo${CLIENTS}_${PREFIX}_internal_${DATASET_LOWER}_${ROUNDS}r_${STAMP}}"
ARCHIVE_ROOT="${RESULT_ROOT}/_${PREFIX}_archives/${STAMP}"

mkdir -p "${LOG_DIR}" "${RESULT_ROOT}"

check_method() {
    case "$1" in
        global_cheb|supa_v2|bsr_only) ;;
        *)
            echo "[ERROR] Unsupported internal method: $1" >&2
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

archive_if_needed() {
    local out_dir="$1"
    if [[ -e "${out_dir}" && "${FORCE}" == "1" ]]; then
        mkdir -p "${ARCHIVE_ROOT}"
        mv "${out_dir}" "${ARCHIVE_ROOT}/"
        echo "[ARCHIVE] ${out_dir} -> ${ARCHIVE_ROOT}/"
    fi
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
    local route_dir="${out_dir}/bsr_routes"

    if [[ ! -f "${split_file}" ]]; then
        echo "[ERROR] Missing canonical split: ${split_file}" >&2
        exit 3
    fi

    if is_complete "${metrics}" "${clients_csv}" && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${out_dir}"
        return 0
    fi

    archive_if_needed "${out_dir}"
    mkdir -p "${route_dir}"

    local method_args=()
    case "${method}" in
        global_cheb)
            method_args=(
                --spectral_update_agg 0
                --supa_route_mode single
                --supa_beta 0
                --supa_adaptive_beta 0
            )
            ;;
        supa_v2)
            method_args=(
                --spectral_update_agg 1
                --supa_route_mode single
                --supa_beta "${SUPA_BETA}"
                --supa_tau "${SUPA_TAU}"
                --supa_start_round "${SUPA_START_ROUND}"
                --supa_layers "${SUPA_LAYERS}"
                --supa_normalize "${SUPA_NORMALIZE}"
                --supa_include_sample_weight "${SUPA_INCLUDE_SAMPLE_WEIGHT}"
                --supa_center_fingerprint "${SUPA_CENTER_FINGERPRINT}"
                --supa_mask_self "${SUPA_MASK_SELF}"
                --supa_adaptive_beta "${SUPA_ADAPTIVE_BETA}"
                --supa_min_beta "${SUPA_MIN_BETA}"
                --supa_conf_threshold "${SUPA_CONF_THRESHOLD}"
                --supa_blend_scope "${SUPA_BLEND_SCOPE}"
            )
            ;;
        bsr_only)
            method_args=(
                --spectral_update_agg 1
                --supa_route_mode bsr
                --supa_anchor_mode sent
                --supa_beta "${SUPA_BETA}"
                --supa_tau "${SUPA_TAU}"
                --supa_start_round "${SUPA_START_ROUND}"
                --supa_layers "${SUPA_LAYERS}"
                --supa_normalize "${SUPA_NORMALIZE}"
                --supa_include_sample_weight "${SUPA_INCLUDE_SAMPLE_WEIGHT}"
                --supa_center_fingerprint "${SUPA_CENTER_FINGERPRINT}"
                --supa_mask_self "${SUPA_MASK_SELF}"
                --supa_adaptive_beta "${SUPA_ADAPTIVE_BETA}"
                --supa_min_beta "${SUPA_MIN_BETA}"
                --supa_conf_threshold "${SUPA_CONF_THRESHOLD}"
                --supa_blend_scope "${SUPA_BLEND_SCOPE}"
                --bsr_grid_size "${BSR_GRID_SIZE}"
                --bsr_band_edges "${BSR_BAND_EDGES}"
                --bsr_similarity "${BSR_SIMILARITY}"
                --bsr_direction_weight "${BSR_DIRECTION_WEIGHT}"
                --bsr_energy_tau "${BSR_ENERGY_TAU}"
                --bsr_recon_ridge "${BSR_RECON_RIDGE}"
                --bsr_band_gate "${BSR_BAND_GATE}"
                --bsr_classifier_route "${BSR_CLASSIFIER_ROUTE}"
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

    local save_routes=0
    if [[ "${method}" == "bsr_only" ]]; then
        save_routes="${BSR_SAVE_ROUTES}"
    fi

    set +e
    BSR_SAVE_ROUTES="${save_routes}" \
    BSR_SAVE_ROUTE_EVERY="${BSR_SAVE_ROUTE_EVERY}" \
    BSR_ROUTE_DIR="${route_dir}" \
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
        --algorithm fedsla \
        --model fedsla_cheb \
        --rounds "${ROUNDS}" \
        --client_frac 1.0 \
        --global_epochs "${GLOBAL_EPOCHS}" \
        --adapter_epochs 0 \
        --rank 1 \
        --adapter_alpha 0 \
        --adapter_reg 0 \
        --local_head 0 \
        --upload_adapter 0 \
        --safe_adapter 0 \
        --batch_size "${BATCH_SIZE}" \
        --hid_dim "${HID_DIM}" \
        --num_layers "${NUM_LAYERS}" \
        --dropout "${DROPOUT}" \
        --local_lr "${LOCAL_LR}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --cheb_k "${CHEB_K}" \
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

echo "[DONE] Internal topology experiments"
echo "Logs: ${LOG_DIR}"