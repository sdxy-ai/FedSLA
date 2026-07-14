#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-4}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-topo10_backbonefair}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-5}"
CHEB_K="${CHEB_K:-7}"

GCFL_EPS1="${GCFL_EPS1:-0.05}"
GCFL_EPS2="${GCFL_EPS2:-0.1}"
GCFL_SEQ_LENGTH="${GCFL_SEQ_LENGTH:-5}"
GCFL_STANDARDIZE="${GCFL_STANDARDIZE:-0}"

GRAPH_DATA_ON_CPU="${GRAPH_DATA_ON_CPU:-1}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"

DATASET_TAG="$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')"
SPLIT_FILE="${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${SEED}.json"
EXP="${PREFIX}_${DATASET_TAG}_gcfl_plus_cheb_${ROUNDS}r"
OUT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"
LOG_FILE="${EXP}_seed${SEED}.log"

if [[ ! -f "${SPLIT_FILE}" ]]; then
  echo "[FATAL] Missing canonical split: ${SPLIT_FILE}" >&2
  exit 1
fi

if [[ "${FORCE}" == "1" ]]; then
  rm -rf "${OUT_DIR}"
elif [[ -f "${OUT_DIR}/metrics.csv" ]]; then
  echo "[SKIP] Existing result: ${OUT_DIR}"
  exit 0
fi

"${PYTHON_BIN}" run_exp.py \
  --exp "${EXP}" \
  --seed "${SEED}" \
  --split_file "${SPLIT_FILE}" \
  --result_root "${RESULT_ROOT}" \
  --use_cuda 1 \
  --gpuid "${GPU}" \
  --scenario graph_fl \
  --task graph_cls \
  --dataset "${DATASET}" \
  --simulation graph_fl_topology_skew \
  --clients "${CLIENTS}" \
  --algorithm gcfl_plus_cheb \
  --model fedsla_cheb \
  --rounds "${ROUNDS}" \
  --hid_dim "${HID_DIM}" \
  --num_layers "${NUM_LAYERS}" \
  --dropout "${DROPOUT}" \
  --batch_size "${BATCH_SIZE}" \
  --local_lr "${LOCAL_LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --global_epochs "${GLOBAL_EPOCHS}" \
  --adapter_epochs 0 \
  --rank 1 \
  --adapter_alpha 0 \
  --safe_adapter 0 \
  --spectral_update_agg 0 \
  --cheb_k "${CHEB_K}" \
  --agg_weight sample \
  --gcfl_eps1 "${GCFL_EPS1}" \
  --gcfl_eps2 "${GCFL_EPS2}" \
  --gcfl_seq_length "${GCFL_SEQ_LENGTH}" \
  --gcfl_standardize "${GCFL_STANDARDIZE}" \
  --hytg_common_init 1 \
  --graph_data_on_cpu "${GRAPH_DATA_ON_CPU}" \
  --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
  2>&1 | tee "${LOG_FILE}"

printf '[DONE] %s\n' "${OUT_DIR}"
