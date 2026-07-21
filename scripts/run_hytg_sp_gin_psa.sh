#!/usr/bin/env bash
set -Eeuo pipefail

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-psa_manual}"
ALGORITHM="${ALGORITHM:-hytg_sp_gin_psa}"
ARM="${ARM:-all}"
FORCE="${FORCE:-0}"

RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_FILE="${SPLIT_FILE:-./results/canonical_splits/topo_${DATASET}${CLIENTS}_seed${SEED}.json}"
GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"

DATASET_LOWER="$(printf '%s' "${DATASET}" | tr '[:upper:]' '[:lower:]')"
EXP="${PREFIX}_${DATASET_LOWER}_${ALGORITHM}_${ARM}_${ROUNDS}r"
RESULT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"
LOG_DIR="${RESULT_ROOT}/logs_psa"
LOG_FILE="${LOG_DIR}/${EXP}_seed_${SEED}.log"
mkdir -p "${LOG_DIR}"

[[ -f "${SPLIT_FILE}" ]] || {
  echo "[FATAL] Missing split: ${SPLIT_FILE}" >&2
  exit 2
}

if [[ -d "${RESULT_DIR}" && "${FORCE}" == "1" ]]; then
  mv "${RESULT_DIR}" "${RESULT_DIR}.archive_$(date +%Y%m%d_%H%M%S)"
fi
if [[ -f "${RESULT_DIR}/metrics.csv" && "${FORCE}" != "1" ]]; then
  echo "[SKIP COMPLETE] ${RESULT_DIR}"
  exit 0
fi

echo "================================================================"
echo "FedSLA-PSA experiment"
echo "dataset=${DATASET} clients=${CLIENTS} seed=${SEED} rounds=${ROUNDS}"
echo "algorithm=${ALGORITHM} arm=${ARM}"
echo "PSA_MODE=${PSA_MODE:-off} placement=${PSA_PLACEMENT:-readout}"
echo "kind=${PSA_ADAPTER_KIND:-spectral} rank=${PSA_RANK:-2}"
echo "CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG}"
echo "output=${RESULT_DIR}"
echo "================================================================"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}" \
PYTHONHASHSEED="${SEED}" \
"${PYTHON_BIN}" run_exp.py \
  --exp "${EXP}" \
  --seed "${SEED}" \
  --split_file "${SPLIT_FILE}" \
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
  --algorithm "${ALGORITHM}" \
  --model gin \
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
  --graph_data_on_cpu 1 \
  --cache_graph_batches 1 \
  --sp_k 7 \
  --sp_eps 1e-8 \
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
  2>&1 | tee "${LOG_FILE}"

status="${PIPESTATUS[0]}"
if [[ "${status}" -ne 0 ]]; then
  echo "[FATAL] Training failed with status ${status}" >&2
  exit "${status}"
fi

for required in "${RESULT_DIR}/metrics.csv" "${RESULT_DIR}/client_metrics.csv"; do
  [[ -f "${required}" ]] || {
    echo "[FATAL] Missing output: ${required}" >&2
    exit 3
  }
done

if grep -niE \
  'Traceback|RuntimeError|ValueError|KeyError|AttributeError' \
  "${LOG_FILE}" >/dev/null 2>&1; then
  echo "[FATAL] Exception token found in log" >&2
  exit 4
fi

echo "[DONE] ${RESULT_DIR}"
