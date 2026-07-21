#!/usr/bin/env bash
set -Eeuo pipefail

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
HOLDOUT="${HOLDOUT:?HOLDOUT is required}"
BUNDLE="${BUNDLE:?BUNDLE is required}"
ARM="${ARM:?ARM is required}"
SHOTS="${SHOTS:-all}"
SEED="${SEED:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-csa_target}"
RESULT_ROOT="${RESULT_ROOT:-./results}"

[[ -f "${BUNDLE}" ]] || {
  echo "[FATAL] Missing bundle: ${BUNDLE}" >&2
  exit 2
}

HOLDOUT_SAFE="$(printf '%s' "${HOLDOUT}" | tr '[:upper:]' '[:lower:]' | tr '_' '-')"
SHOTS_SAFE="$(printf '%s' "${SHOTS}" | tr '[:upper:]' '[:lower:]')"
EXP="${PREFIX}_${HOLDOUT_SAFE}_${ARM}_${SHOTS_SAFE}"
RESULT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"
LOG_DIR="${RESULT_ROOT}/logs_csa"
LOG_FILE="${LOG_DIR}/${EXP}_seed_${SEED}.log"
mkdir -p "${LOG_DIR}"

if [[ -d "${RESULT_DIR}" && "${FORCE}" == "1" ]]; then
  mv "${RESULT_DIR}" "${RESULT_DIR}.archive_$(date +%Y%m%d_%H%M%S)"
fi
if [[ -f "${RESULT_DIR}/coldstart_target_audit.csv" && "${FORCE}" != "1" ]]; then
  echo "[SKIP COMPLETE] ${RESULT_DIR}"
  exit 0
fi

echo "================================================================"
echo "CSA unseen target audit"
echo "holdout=${HOLDOUT} arm=${ARM} shots=${SHOTS} seed=${SEED}"
echo "bundle=${BUNDLE}"
echo "output=${RESULT_DIR}"
echo "================================================================"

CSA_BUNDLE="${BUNDLE}" \
CSA_HOLDOUT="${HOLDOUT}" \
CSA_ARM="${ARM}" \
CSA_SHOTS="${SHOTS}" \
CSA_BASE_EPOCHS="${CSA_BASE_EPOCHS:-30}" \
CSA_ADAPTER_EPOCHS="${CSA_ADAPTER_EPOCHS:-5}" \
CSA_BASE_LR="${CSA_BASE_LR:-0.001}" \
CSA_ADAPTER_LR="${CSA_ADAPTER_LR:-0.005}" \
CSA_FIXED_GAMMA="${CSA_FIXED_GAMMA:-0.2}" \
CSA_USE_VAL_GAMMA="${CSA_USE_VAL_GAMMA:-0}" \
CSA_GAMMA_CANDIDATES="${CSA_GAMMA_CANDIDATES:-0,0.05,0.1,0.2}" \
CSA_RESPONSE_KEY="${CSA_RESPONSE_KEY:-trained_response}" \
CSA_DESCRIPTOR_K="${CSA_DESCRIPTOR_K:-7}" \
CSA_TRAIN_HEAD_DURING_ADAPTER="${CSA_TRAIN_HEAD_DURING_ADAPTER:-0}" \
CSA_FREEZE_TRANSFER="${CSA_FREEZE_TRANSFER:-0}" \
CSA_RANDOM_RESPONSE_STD="${CSA_RANDOM_RESPONSE_STD:-0.02}" \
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
  --dataset "${HOLDOUT}" \
  --simulation graph_fl_label_skew \
  --clients 1 \
  --split 0.6-0.2-0.2 \
  --train_val_test 0.6-0.2-0.2 \
  --algorithm hytg_sp_gin_csa_target \
  --model gin \
  --rounds 1 \
  --client_frac 1.0 \
  --global_epochs 1 \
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
  --hytg_min_cluster_size 1 \
  --hytg_max_clusters 1 \
  --hytg_standardize 0 \
  --hytg_common_init 1 \
  2>&1 | tee "${LOG_FILE}"

status="${PIPESTATUS[0]}"
if [[ "${status}" -ne 0 ]]; then
  echo "[FATAL] Target audit failed: ${status}" >&2
  exit "${status}"
fi

for required in \
  "${RESULT_DIR}/metrics.csv" \
  "${RESULT_DIR}/client_metrics.csv" \
  "${RESULT_DIR}/coldstart_target_audit.csv"
do
  [[ -f "${required}" ]] || {
    echo "[FATAL] Missing ${required}" >&2
    exit 3
  }
done

echo "[DONE] ${RESULT_DIR}"
