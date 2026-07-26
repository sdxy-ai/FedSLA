#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-4}"
ROUNDS="${ROUNDS:-8}"
PREFIX="${PREFIX:-probe_hytg_sp_gin_v1}"
FORCE="${FORCE:-0}"

RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
SPLIT_FILE="${SPLIT_FILE:-${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${SEED}.json}"

GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"
GRAPH_DATA_ON_CPU="${GRAPH_DATA_ON_CPU:-1}"

SP_K="${SP_K:-7}"
SP_EPS="${SP_EPS:-0.00000001}"
SP_FEATURE_NORM="${SP_FEATURE_NORM:-graph_fro}"
SP_SIGNATURE_MODE="${SP_SIGNATURE_MODE:-log_delta}"
SP_MAX_BATCHES="${SP_MAX_BATCHES:-0}"

HYTG_SEQ_LENGTH="${HYTG_SEQ_LENGTH:-5}"
HYTG_SPLIT_START="${HYTG_SPLIT_START:-5}"
HYTG_SPLIT_DISPERSION="${HYTG_SPLIT_DISPERSION:-0.35}"
HYTG_SPLIT_GAIN_MIN="${HYTG_SPLIT_GAIN_MIN:-0.10}"
HYTG_MIN_CLUSTER_SIZE="${HYTG_MIN_CLUSTER_SIZE:-2}"
HYTG_MAX_CLUSTERS="${HYTG_MAX_CLUSTERS:-2}"
HYTG_STANDARDIZE="${HYTG_STANDARDIZE:-0}"

DATASET_LOWER="$(
  printf '%s' "${DATASET}" |
  tr '[:upper:]' '[:lower:]'
)"

EXP="${PREFIX}_${DATASET_LOWER}_hytg_sp_gin_${ROUNDS}r"
RESULT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"
LOG_FILE="${EXP}_seed${SEED}.log"

if [[ ! -f "${SPLIT_FILE}" ]]; then
  echo "[FATAL] Missing canonical split: ${SPLIT_FILE}" >&2
  exit 1
fi

if [[ "${FORCE}" == "1" ]]; then
  rm -rf "${RESULT_DIR}"
elif [[ -f "${RESULT_DIR}/metrics.csv" ]]; then
  echo "[SKIP] Existing result: ${RESULT_DIR}"
  exit 0
fi

echo "============================================================"
echo "HyTG-SP-GIN v1"
echo "dataset=${DATASET} clients=${CLIENTS} seed=${SEED}"
echo "rounds=${ROUNDS} local_epochs=${GLOBAL_EPOCHS}"
echo "probe=Chebyshev(K=${SP_K}, norm=${SP_FEATURE_NORM}, mode=${SP_SIGNATURE_MODE})"
echo "split_start=${HYTG_SPLIT_START} max_clusters=${HYTG_MAX_CLUSTERS}"
echo "split=${SPLIT_FILE}"
echo "output=${RESULT_DIR}"
echo "============================================================"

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
  --algorithm hytg_sp_gin \
  --model gin \
  --rounds "${ROUNDS}" \
  --client_frac 1.0 \
  --global_epochs "${GLOBAL_EPOCHS}" \
   --adapter_epochs 0 \
  --hytg_mode cluster_only \
  --hytg_utility_enabled 0 \
  --batch_size "${BATCH_SIZE}" \
  --hid_dim "${HID_DIM}" \
  --num_layers "${NUM_LAYERS}" \
  --dropout "${DROPOUT}" \
  --local_lr "${LOCAL_LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --agg_weight sample \
  --graph_data_on_cpu "${GRAPH_DATA_ON_CPU}" \
  --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
  --sp_k "${SP_K}" \
  --sp_eps "${SP_EPS}" \
  --sp_feature_norm "${SP_FEATURE_NORM}" \
  --sp_signature_mode "${SP_SIGNATURE_MODE}" \
  --sp_max_batches "${SP_MAX_BATCHES}" \
  --hytg_seq_length "${HYTG_SEQ_LENGTH}" \
  --hytg_split_start "${HYTG_SPLIT_START}" \
  --hytg_split_dispersion "${HYTG_SPLIT_DISPERSION}" \
  --hytg_split_gain_min "${HYTG_SPLIT_GAIN_MIN}" \
  --hytg_min_cluster_size "${HYTG_MIN_CLUSTER_SIZE}" \
  --hytg_max_clusters "${HYTG_MAX_CLUSTERS}" \
  --hytg_standardize "${HYTG_STANDARDIZE}" \
  --hytg_common_init 1 \
  2>&1 | tee "${LOG_FILE}"

for required in \
  "${RESULT_DIR}/metrics.csv" \
  "${RESULT_DIR}/client_metrics.csv" \
  "${RESULT_DIR}/hytg_clusters.jsonl"
do
  if [[ ! -f "${required}" ]]; then
    echo "[FATAL] Missing output: ${required}" >&2
    exit 2
  fi
done

if grep -niE \
  'Traceback|RuntimeError|ValueError|KeyError|ZeroDivisionError' \
  "${LOG_FILE}" >/dev/null 2>&1; then
  echo "[FATAL] Exception token found in log" >&2
  grep -niE \
    'Traceback|RuntimeError|ValueError|KeyError|ZeroDivisionError' \
    "${LOG_FILE}" || true
  exit 3
fi

echo "[DONE] ${RESULT_DIR}"
