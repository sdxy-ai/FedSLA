#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO_TAG="${SCENARIO_TAG:?SCENARIO_TAG is required}"
DATASETS_CSV="${DATASETS_CSV:?DATASETS_CSV is required}"
CLIENTS="${CLIENTS:?CLIENTS is required}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-30}"
PATTERN="${PATTERN:-uniform}"
CORRUPTION_RATE="${CORRUPTION_RATE:-0.30}"
RESTORE_FRACTION="${RESTORE_FRACTION:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-sra_audit}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-5}"

rate_tag() {
    printf '%s' "$1" | sed 's/-/m/g; s/\./p/g'
}

RATE_TAG="$(rate_tag "${CORRUPTION_RATE}")"
RESTORE_TAG="$(rate_tag "${RESTORE_FRACTION}")"
EXP="${PREFIX}_${SCENARIO_TAG}_${PATTERN}_c${RATE_TAG}_r${RESTORE_TAG}_${ROUNDS}r"
OUT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"

if [[ -f "${OUT_DIR}/metrics.csv" && -f "${OUT_DIR}/sra_corruption_manifest.csv" && "${FORCE}" != "1" ]]; then
    echo "[SKIP] ${OUT_DIR}"
    exit 0
fi

if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${OUT_DIR}"
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export SRA_SCENARIO_TAG="${SCENARIO_TAG}"
export SRA_PATTERN="${PATTERN}"
export SRA_CORRUPTION_RATE="${CORRUPTION_RATE}"
export SRA_RESTORE_FRACTION="${RESTORE_FRACTION}"

# Disable the old graph-level spectral readout. This audit isolates topology
# information loss/recovery rather than readout-level personalization.
export SPECTRAL_GAMMA_MAX="${SPECTRAL_GAMMA_MAX:-0}"

echo "================================================================"
echo "SRA structure-recovery audit"
echo "scenario=${SCENARIO_TAG}"
echo "pattern=${PATTERN}"
echo "corruption=${CORRUPTION_RATE}"
echo "restore=${RESTORE_FRACTION}"
echo "seed=${SEED} rounds=${ROUNDS}"
echo "output=${OUT_DIR}"
echo "================================================================"

"${PYTHON_BIN}" run_exp.py \
  --exp "${EXP}" \
  --seed "${SEED}" \
  --use_cuda 1 \
  --gpuid 0 \
  --root ./data \
  --result_root "${RESULT_ROOT}" \
  --scenario graph_fl \
  --task graph_cls \
  --dataset "${DATASETS_CSV}" \
  --simulation graph_fl_cross_domain \
  --clients "${CLIENTS}" \
  --split 0.6-0.2-0.2 \
  --train_val_test 0.6-0.2-0.2 \
  --algorithm hytg_sp_gin_sra \
  --model gin \
  --hid_dim "${HID_DIM}" \
  --num_layers "${NUM_LAYERS}" \
  --dropout "${DROPOUT}" \
  --rounds "${ROUNDS}" \
  --client_frac 1.0 \
  --batch_size "${BATCH_SIZE}" \
  --local_lr "${LOCAL_LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --global_epochs "${LOCAL_EPOCHS}" \
  --adapter_epochs 0 \
  --agg_weight sample \
  --sp_k 7 \
  --sp_feature_norm graph_fro \
  --sp_signature_mode log_delta

echo "[DONE] ${OUT_DIR}"
