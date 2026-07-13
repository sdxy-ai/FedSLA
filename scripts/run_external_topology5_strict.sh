#!/usr/bin/env bash

set -euo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-5}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"

METHODS="${METHODS:-local fedavg fedprox gcfl_plus fedstar}"

RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
FORCE="${FORCE:-0}"

GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
FEDPROX_MU="${FEDPROX_MU:-0.001}"

GCFL_EPS1="${GCFL_EPS1:-0.05}"
GCFL_EPS2="${GCFL_EPS2:-0.1}"
GCFL_SEQ_LENGTH="${GCFL_SEQ_LENGTH:-5}"
GCFL_STANDARDIZE="${GCFL_STANDARDIZE:-0}"

FEDSTAR_N_RW="${FEDSTAR_N_RW:-16}"
FEDSTAR_N_DG="${FEDSTAR_N_DG:-16}"
FEDSTAR_TYPE_INIT="${FEDSTAR_TYPE_INIT:-rw_dg}"

DATASET_LOWER="$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')"

LOG_DIR="${LOG_DIR:-logs/external_topology5_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"
mkdir -p "${RESULT_ROOT}"

run_one() {
    local method="$1"
    local seed="$2"

    local split_file="${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${seed}.json"
    local exp="topo${CLIENTS}_extv1_${DATASET_LOWER}_${method}_${ROUNDS}r_seed_${seed}"
    local out_dir="${RESULT_ROOT}/${exp}"
    local log_file="${LOG_DIR}/${exp}.log"

    if [[ ! -f "${split_file}" ]]; then
        echo "[ERROR] Missing split: ${split_file}"
        exit 1
    fi

    if [[ -f "${out_dir}/metrics.csv" && "${FORCE}" != "1" ]]; then
        echo "[SKIP] ${out_dir}/metrics.csv already exists"
        return 0
    fi

    local extra_args=()

    case "${method}" in
        local)
            extra_args=(
                --algorithm local
                --model gin
            )
            ;;

        fedavg)
            extra_args=(
                --algorithm fedavg
                --model gin
                --agg_weight sample
            )
            ;;

        fedprox)
            extra_args=(
                --algorithm fedprox
                --model gin
                --agg_weight sample
                --fedprox_mu "${FEDPROX_MU}"
            )
            ;;

        gcfl_plus)
            extra_args=(
                --algorithm gcfl_plus
                --model gin
                --gcfl_eps1 "${GCFL_EPS1}"
                --gcfl_eps2 "${GCFL_EPS2}"
                --gcfl_seq_length "${GCFL_SEQ_LENGTH}"
                --gcfl_standardize "${GCFL_STANDARDIZE}"
            )
            ;;

        fedstar)
            extra_args=(
                --algorithm fedstar
                --model gin
                --fedstar_n_rw "${FEDSTAR_N_RW}"
                --fedstar_n_dg "${FEDSTAR_N_DG}"
                --fedstar_type_init "${FEDSTAR_TYPE_INIT}"
            )
            ;;

        *)
            echo "[ERROR] Unsupported method: ${method}"
            exit 1
            ;;
    esac

    echo "============================================================"
    echo "Experiment : ${exp}"
    echo "Method     : ${method}"
    echo "Dataset    : ${DATASET}"
    echo "Seed       : ${seed}"
    echo "Rounds     : ${ROUNDS}"
    echo "Split      : ${split_file}"
    echo "Output     : ${out_dir}"
    echo "============================================================"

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
        --graph_data_on_cpu 1 \
        --cache_graph_batches 1 \
        "${extra_args[@]}" \
        2>&1 | tee "${log_file}"

    status="${PIPESTATUS[0]}"

    if [[ "${status}" -ne 0 ]]; then
        echo "${exp} FAILED status=${status}" \
            | tee -a "${LOG_DIR}/failed.txt"
        exit "${status}"
    fi

    echo "${exp} OK" \
        | tee -a "${LOG_DIR}/finished.txt"
}

for seed in ${SEEDS}; do
    for method in ${METHODS}; do
        run_one "${method}" "${seed}"
    done
done