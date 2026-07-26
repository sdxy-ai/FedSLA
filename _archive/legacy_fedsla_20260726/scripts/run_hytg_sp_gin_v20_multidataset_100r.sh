#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
ROUNDS="${ROUNDS:-100}"
CLIENTS="${CLIENTS:-10}"
DATASETS="${DATASETS:-NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-alpha0 graph_spectral_readout}"
FORCE_RUN="${FORCE_RUN:-0}"

# Frozen v2.0 hyperparameters. Do not tune per dataset.
SP_K="${SP_K:-7}"
SP_FEATURE_NORM="${SP_FEATURE_NORM:-graph_fro}"
SP_SIGNATURE_MODE="${SP_SIGNATURE_MODE:-log_delta}"
SP_MAX_BATCHES="${SP_MAX_BATCHES:-0}"

SPECTRAL_READOUT_K="${SPECTRAL_READOUT_K:-5}"
SPECTRAL_READOUT_RANK="${SPECTRAL_READOUT_RANK:-2}"
SPECTRAL_GAMMA_MAX="${SPECTRAL_GAMMA_MAX:-0.2}"
SPECTRAL_MAX_RESIDUAL_RATIO="${SPECTRAL_MAX_RESIDUAL_RATIO:-1.0}"
SPECTRAL_GATE_TAU="${SPECTRAL_GATE_TAU:-1.0}"
SPECTRAL_GATE_START_ROUND="${SPECTRAL_GATE_START_ROUND:-1}"
SPECTRAL_GATE_MIN_SCALE="${SPECTRAL_GATE_MIN_SCALE:-1e-8}"
SPECTRAL_GAMMA_CANDIDATES="${SPECTRAL_GAMMA_CANDIDATES:-0,0.25,0.5,1.0}"

SPECTRAL_EPOCHS="${SPECTRAL_EPOCHS:-2}"
SPECTRAL_LR="${SPECTRAL_LR:-0.005}"
SPECTRAL_WEIGHT_DECAY="${SPECTRAL_WEIGHT_DECAY:-0.0001}"
SPECTRAL_TRAIN_MAX_BATCHES="${SPECTRAL_TRAIN_MAX_BATCHES:-0}"
SPECTRAL_VAL_MAX_BATCHES="${SPECTRAL_VAL_MAX_BATCHES:-0}"

SPECTRAL_F1_MARGIN="${SPECTRAL_F1_MARGIN:-0.005}"
SPECTRAL_F1_TOLERANCE="${SPECTRAL_F1_TOLERANCE:-1e-12}"
SPECTRAL_LOSS_MARGIN="${SPECTRAL_LOSS_MARGIN:-0.001}"
SPECTRAL_GAIN_EMA_MU="${SPECTRAL_GAIN_EMA_MU:-0.8}"
SPECTRAL_F1_EMA_MARGIN="${SPECTRAL_F1_EMA_MARGIN:-0.001}"
SPECTRAL_LOSS_EMA_MARGIN="${SPECTRAL_LOSS_EMA_MARGIN:-0.0005}"

RUNNER="scripts/run_hytg_sp_gin_v20_graph_spectral_readout.sh"

if [[ ! -f "${RUNNER}" ]]; then
  echo "[ERROR] Missing ${RUNNER}"
  exit 1
fi

is_complete() {
  local metrics_path="$1"
  local expected_rounds="$2"

  if [[ ! -f "${metrics_path}" ]]; then
    return 1
  fi

  python - "${metrics_path}" "${expected_rounds}" <<'PY'
import sys
from pathlib import Path

import pandas as pd

path = Path(sys.argv[1])
expected = int(sys.argv[2])

try:
    frame = pd.read_csv(path)
except Exception:
    raise SystemExit(1)

if frame.empty:
    raise SystemExit(1)

round_col = (
    "current_round"
    if "current_round" in frame.columns
    else "round"
    if "round" in frame.columns
    else None
)

if round_col is None:
    raise SystemExit(1)

rounds = pd.to_numeric(
    frame[round_col],
    errors="coerce",
).dropna().astype(int)

raise SystemExit(
    0 if rounds.nunique() >= expected else 1
)
PY
}

for DATASET in ${DATASETS}
do
  DATASET_LOWER="$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')"

  for METHOD in ${METHODS}
  do
    case "${METHOD}" in
      alpha0)
        PREFIX="topo10_hytg_sp_gin_v20_alpha0_100r"
        METHOD_GAMMA_MAX="0.0"
        ;;
      graph_spectral_readout)
        PREFIX="topo10_hytg_sp_gin_v20_graph_spectral_readout_100r"
        METHOD_GAMMA_MAX="${SPECTRAL_GAMMA_MAX}"
        ;;
      *)
        echo "[ERROR] Unsupported METHOD=${METHOD}"
        exit 1
        ;;
    esac

    for SEED in ${SEEDS}
    do
      RESULT_DIR="results/${PREFIX}_${DATASET_LOWER}_hytg_sp_gin_${ROUNDS}r_seed_${SEED}"
      METRICS_PATH="${RESULT_DIR}/metrics.csv"
      LOG_PATH="${PREFIX}_${DATASET_LOWER}_seed${SEED}.log"

      echo
      echo "================================================================================"
      echo "dataset=${DATASET} method=${METHOD} seed=${SEED} rounds=${ROUNDS}"
      echo "result=${RESULT_DIR}"
      echo "log=${LOG_PATH}"
      echo "================================================================================"

      if [[ "${FORCE_RUN}" != "1" ]] && is_complete "${METRICS_PATH}" "${ROUNDS}"; then
        echo "[SKIP COMPLETE] ${RESULT_DIR}"
        continue
      fi

      PYTHONHASHSEED="${SEED}" \
      CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      OMP_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 \
      FORCE=1 \
      GPU="${GPU}" \
      DATASET="${DATASET}" \
      CLIENTS="${CLIENTS}" \
      SEED="${SEED}" \
      ROUNDS="${ROUNDS}" \
      PREFIX="${PREFIX}" \
      SP_K="${SP_K}" \
      SP_FEATURE_NORM="${SP_FEATURE_NORM}" \
      SP_SIGNATURE_MODE="${SP_SIGNATURE_MODE}" \
      SP_MAX_BATCHES="${SP_MAX_BATCHES}" \
      SPECTRAL_READOUT_K="${SPECTRAL_READOUT_K}" \
      SPECTRAL_READOUT_RANK="${SPECTRAL_READOUT_RANK}" \
      SPECTRAL_GAMMA_MAX="${METHOD_GAMMA_MAX}" \
      SPECTRAL_MAX_RESIDUAL_RATIO="${SPECTRAL_MAX_RESIDUAL_RATIO}" \
      SPECTRAL_GATE_TAU="${SPECTRAL_GATE_TAU}" \
      SPECTRAL_GATE_START_ROUND="${SPECTRAL_GATE_START_ROUND}" \
      SPECTRAL_GATE_MIN_SCALE="${SPECTRAL_GATE_MIN_SCALE}" \
      SPECTRAL_GAMMA_CANDIDATES="${SPECTRAL_GAMMA_CANDIDATES}" \
      SPECTRAL_EPOCHS="${SPECTRAL_EPOCHS}" \
      SPECTRAL_LR="${SPECTRAL_LR}" \
      SPECTRAL_WEIGHT_DECAY="${SPECTRAL_WEIGHT_DECAY}" \
      SPECTRAL_TRAIN_MAX_BATCHES="${SPECTRAL_TRAIN_MAX_BATCHES}" \
      SPECTRAL_VAL_MAX_BATCHES="${SPECTRAL_VAL_MAX_BATCHES}" \
      SPECTRAL_F1_MARGIN="${SPECTRAL_F1_MARGIN}" \
      SPECTRAL_F1_TOLERANCE="${SPECTRAL_F1_TOLERANCE}" \
      SPECTRAL_LOSS_MARGIN="${SPECTRAL_LOSS_MARGIN}" \
      SPECTRAL_GAIN_EMA_MU="${SPECTRAL_GAIN_EMA_MU}" \
      SPECTRAL_F1_EMA_MARGIN="${SPECTRAL_F1_EMA_MARGIN}" \
      SPECTRAL_LOSS_EMA_MARGIN="${SPECTRAL_LOSS_EMA_MARGIN}" \
      bash "${RUNNER}" \
        2>&1 | tee "${LOG_PATH}"
    done
  done
done

echo
echo "All requested experiments completed or were already complete."
