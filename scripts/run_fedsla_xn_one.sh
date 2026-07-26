#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:-webkb3}"
METHOD="${METHOD:-shared}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-xn_audit}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

EXP="${PREFIX}_${SCENARIO}_${METHOD}_${ROUNDS}r_seed_${SEED}"
OUT="./results/${EXP}"

if [[ -d "${OUT}" ]]; then
  if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${OUT}"
  elif [[ -f "${OUT}/metrics.csv" && -f "${OUT}/client_metrics.csv" ]]; then
    echo "[SKIP] complete ${OUT}"
    exit 0
  else
    echo "[FATAL] incomplete output exists: ${OUT}" >&2
    echo "Use FORCE=1 or remove the directory." >&2
    exit 3
  fi
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

"${PYTHON_BIN}" scripts/run_fedsla_xn.py \
  --exp-name "${EXP}" \
  --result-root ./results \
  --data-root ./data/fedsla_xn \
  --scenario "${SCENARIO}" \
  --method "${METHOD}" \
  --seed "${SEED}" \
  --rounds "${ROUNDS}" \
  --use-cuda 1 \
  --gpu 0 \
  --force 0 \
  --hidden-dim "${HIDDEN_DIM:-64}" \
  --num-layers "${NUM_LAYERS:-2}" \
  --order-count "${ORDER_COUNT:-5}" \
  --dropout "${DROPOUT:-0.5}" \
  --local-epochs "${LOCAL_EPOCHS:-5}" \
  --local-lr "${LOCAL_LR:-0.01}" \
  --weight-decay "${WEIGHT_DECAY:-0.0005}" \
  --adapter-rank "${ADAPTER_RANK:-1}" \
  --adapter-epochs "${ADAPTER_EPOCHS:-2}" \
  --adapter-lr "${ADAPTER_LR:-0.01}" \
  --adapter-weight-decay "${ADAPTER_WEIGHT_DECAY:-0.0001}" \
  --adapter-train-gamma "${ADAPTER_TRAIN_GAMMA:-1.0}" \
  --gamma-candidates "${GAMMA_CANDIDATES:-0,0.25,0.5,0.75,1.0}" \
  --rank-candidates "${RANK_CANDIDATES:-0,1,2,4}" \
  --rc-delta "${RC_DELTA:-0.05}" \
  --rc-min-gain "${RC_MIN_GAIN:-0.0}" \
  --bootstrap-samples "${BOOTSTRAP_SAMPLES:-1000}" \
  --loss-clip "${LOSS_CLIP:-2.0}" \
  --require-non-degrading-f1 "${REQUIRE_NON_DEGRADING_F1:-1}" \
  --f1-tolerance "${F1_TOLERANCE:-0.0}" \
  --train-ratio "${TRAIN_RATIO:-0.30}" \
  --calibration-ratio "${CALIBRATION_RATIO:-0.10}" \
  --val-ratio "${VAL_RATIO:-0.20}" \
  --test-ratio "${TEST_RATIO:-0.40}" \
  --hetero-threshold "${HETERO_THRESHOLD:-0.50}"
