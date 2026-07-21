#!/usr/bin/env bash
set -Eeuo pipefail

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
HOLDOUT="${HOLDOUT:?HOLDOUT is required}"
SOURCE_DATASETS_CSV="${SOURCE_DATASETS_CSV:?SOURCE_DATASETS_CSV is required}"
CLIENTS="${CLIENTS:?CLIENTS is required}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
RESULT_ROOT="${RESULT_ROOT:-./results}"

HOLDOUT_SAFE="$(printf '%s' "${HOLDOUT}" | tr '[:upper:]' '[:lower:]' | tr '_' '-')"
EXP="csa_source_holdout_${HOLDOUT_SAFE}_${ROUNDS}r"
RESULT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"
LOG_DIR="${RESULT_ROOT}/logs_csa"
LOG_FILE="${LOG_DIR}/${EXP}_seed_${SEED}.log"
mkdir -p "${LOG_DIR}"

if [[ -d "${RESULT_DIR}" && "${FORCE}" == "1" ]]; then
  mv "${RESULT_DIR}" "${RESULT_DIR}.archive_$(date +%Y%m%d_%H%M%S)"
fi
if [[ -f "${RESULT_DIR}/coldstart_source_bundle.pt" && "${FORCE}" != "1" ]]; then
  echo "[SKIP COMPLETE] ${RESULT_DIR}"
  exit 0
fi

echo "================================================================"
echo "CSA source training"
echo "holdout=${HOLDOUT}"
echo "sources=${SOURCE_DATASETS_CSV}"
echo "clients=${CLIENTS} seed=${SEED} rounds=${ROUNDS}"
echo "output=${RESULT_DIR}"
echo "================================================================"

CSA_HOLDOUT="${HOLDOUT}" \
CSA_DESCRIPTOR_K="${CSA_DESCRIPTOR_K:-7}" \
CSA_DESCRIPTOR_MAX_GRAPHS="${CSA_DESCRIPTOR_MAX_GRAPHS:-0}" \
CSA_SOURCE_RESPONSE_KEY="${CSA_SOURCE_RESPONSE_KEY:-trained_response}" \
CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG}" \
PYTHONHASHSEED="${SEED}" \
"${PYTHON_BIN}" run_exp.py \
  --exp "${EXP}" \
  --seed "${SEED}" \
  --result_root "${RESULT_ROOT}" \
  --use_cuda "${USE_CUDA}" \
  --gpuid "${GPU}" \
  --scenario graph_fl \
  --task graph_cls \
  --dataset "${SOURCE_DATASETS_CSV}" \
  --simulation graph_fl_cross_domain \
  --clients "${CLIENTS}" \
  --split 0.6-0.2-0.2 \
  --train_val_test 0.6-0.2-0.2 \
  --algorithm hytg_sp_gin_csa_source \
  --model gin \
  --rounds "${ROUNDS}" \
  --client_frac 1.0 \
  --global_epochs "${GLOBAL_EPOCHS:-5}" \
  --batch_size "${BATCH_SIZE:-32}" \
  --hid_dim "${HID_DIM:-64}" \
  --num_layers "${NUM_LAYERS:-2}" \
  --dropout "${DROPOUT:-0.5}" \
  --local_lr "${LOCAL_LR:-0.001}" \
  --weight_decay "${WEIGHT_DECAY:-0.0005}" \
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
  echo "[FATAL] Source training failed: ${status}" >&2
  exit "${status}"
fi

for required in \
  "${RESULT_DIR}/metrics.csv" \
  "${RESULT_DIR}/client_metrics.csv" \
  "${RESULT_DIR}/coldstart_source_bundle.pt" \
  "${RESULT_DIR}/coldstart_source_profiles.csv"
do
  [[ -f "${required}" ]] || {
    echo "[FATAL] Missing ${required}" >&2
    exit 3
  }
done

echo "[DONE] ${RESULT_DIR}"
