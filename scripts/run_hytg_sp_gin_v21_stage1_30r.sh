#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASETS="${DATASETS:-NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-30}"
CLIENTS="${CLIENTS:-10}"
FORCE_RUN="${FORCE_RUN:-0}"

is_complete() {
  local metrics_path="$1"
  local expected="$2"

  [[ -f "${metrics_path}" ]] || return 1

  python - "${metrics_path}" "${expected}" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
expected = int(sys.argv[2])
frame = pd.read_csv(path)
column = (
    "current_round"
    if "current_round" in frame.columns
    else "round"
)
rounds = pd.to_numeric(
    frame[column],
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

  for SEED in ${SEEDS}
  do
    PREFIX="topo10_hytg_sp_gin_v21_calibration_30r"
    RESULT_DIR="results/${PREFIX}_${DATASET_LOWER}_hytg_sp_gin_${ROUNDS}r_seed_${SEED}"
    LOG="${PREFIX}_${DATASET_LOWER}_seed${SEED}.log"

    echo
    echo "================================================================================"
    echo "v2.1 calibration | dataset=${DATASET} seed=${SEED} rounds=${ROUNDS}"
    echo "result=${RESULT_DIR}"
    echo "================================================================================"

    if [[ "${FORCE_RUN}" != "1" ]] && is_complete "${RESULT_DIR}/metrics.csv" "${ROUNDS}"; then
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
    SPECTRAL_GATE_EVAL_SOURCE=calibration \
    SPECTRAL_CALIBRATION_RATIO=0.2 \
    SPECTRAL_CALIBRATION_SEED_OFFSET=410003 \
    SPECTRAL_CALIBRATION_MIN_GRAPHS=2 \
    bash scripts/run_hytg_sp_gin_v21_independent_calibration.sh \
      2>&1 | tee "${LOG}"
  done
done
