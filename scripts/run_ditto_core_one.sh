#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:-mix6}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-2}"
DITTO_LAMBDA="${DITTO_LAMBDA:-0.01}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-ditto_core_v1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

LAMBDA_TAG="$("${PYTHON_BIN}" - "${DITTO_LAMBDA}" <<'PY'
import sys
value = float(sys.argv[1])
text = f"{value:.12g}".replace("-", "m").replace(".", "p")
print(text)
PY
)"

EXP="${PREFIX}_${SCENARIO}_lambda${LAMBDA_TAG}_${ROUNDS}r_seed_${SEED}"
OUT="./results/${EXP}"

if [[ -d "${OUT}" ]]; then
  if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${OUT}"
  elif [[ -f "${OUT}/metrics.csv" \
       && -f "${OUT}/client_metrics.csv" \
       && -f "${OUT}/run_complete.json" ]]; then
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

"${PYTHON_BIN}" scripts/run_ditto_core.py \
  --exp-name "${EXP}" \
  --result-root ./results \
  --data-root ./data/fedsla_xn \
  --scenario "${SCENARIO}" \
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
  --adapter-rank 1 \
  --personal-epochs "${PERSONAL_EPOCHS:-2}" \
  --personal-lr "${PERSONAL_LR:-0.01}" \
  --personal-weight-decay "${PERSONAL_WEIGHT_DECAY:-0.0001}" \
  --ditto-lambda "${DITTO_LAMBDA}" \
  --train-ratio "${TRAIN_RATIO:-0.30}" \
  --calibration-ratio "${CALIBRATION_RATIO:-0.10}" \
  --val-ratio "${VAL_RATIO:-0.20}" \
  --test-ratio "${TEST_RATIO:-0.40}" \
  --hetero-threshold "${HETERO_THRESHOLD:-0.50}"
