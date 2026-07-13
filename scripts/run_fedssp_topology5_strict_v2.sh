#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-100}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-5}"

DATAPATH="${DATAPATH:-./data}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
LOG_ROOT="${LOG_ROOT:-./logs}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

LOCAL_EPOCH="${LOCAL_EPOCH:-5}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
NLAYER="${NLAYER:-2}"
HIDDEN="${HIDDEN:-64}"
DROPOUT="${DROPOUT:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-32}"

TYPE_INIT="${TYPE_INIT:-rw_dg}"
N_RW="${N_RW:-16}"
N_DG="${N_DG:-16}"
MOMENTUM="${MOMENTUM:-0.5}"
TAU_WEIGHT="${TAU_WEIGHT:-100.0}"
HEAD="${HEAD:-4}"

DATASET_LOWER="$(
  printf '%s' "${DATASET}" \
  | tr '[:upper:]' '[:lower:]'
)"
EXP="topo${CLIENTS}_bsrv1_${DATASET_LOWER}_fedssp_${ROUNDS}r"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/topo${CLIENTS}_fedssp_${DATASET_LOWER}_${ROUNDS}r_${STAMP}"
LOCK_FILE="/tmp/fedsla_gpu_${GPU}.lock"

mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "GPU ${GPU} is locked by another FedSLA/FedSSP experiment: ${LOCK_FILE}" >&2
  exit 2
fi

is_complete() {
  local metrics="$1"
  local clients_csv="$2"

  "${PYTHON_BIN}" - \
    "${metrics}" \
    "${clients_csv}" \
    "${ROUNDS}" \
    "${CLIENTS}" <<'PY'
import sys
from pathlib import Path
import pandas as pd

metrics_path = Path(sys.argv[1])
clients_path = Path(sys.argv[2])
rounds = int(sys.argv[3])
clients = int(sys.argv[4])

if not metrics_path.is_file() or not clients_path.is_file():
    sys.exit(1)

try:
    metrics = pd.read_csv(metrics_path)
    client_metrics = pd.read_csv(clients_path)
except Exception:
    sys.exit(1)

if metrics.empty or client_metrics.empty:
    sys.exit(1)

metric_round_col = next(
    (
        column
        for column in [
            "current_round",
            "curr_round",
            "round",
        ]
        if column in metrics.columns
    ),
    None,
)
client_round_col = next(
    (
        column
        for column in [
            "current_round",
            "round",
        ]
        if column in client_metrics.columns
    ),
    None,
)

if metric_round_col is None or client_round_col is None:
    sys.exit(1)

complete = (
    len(metrics) == rounds
    and metrics[metric_round_col].nunique() == rounds
    and client_metrics[client_round_col].nunique() == rounds
    and len(client_metrics) == rounds * clients
)

sys.exit(0 if complete else 1)
PY
}

echo "============================================================"
echo "FedSSP strict topology-skew comparison"
echo "GPU=${GPU}"
echo "PYTHON_BIN=${PYTHON_BIN}"
echo "DATASET=${DATASET}"
echo "CLIENTS=${CLIENTS}"
echo "SEEDS=${SEEDS}"
echo "ROUNDS=${ROUNDS}"
echo "DATAPATH=${DATAPATH}"
echo "SPLIT_DIR=${SPLIT_DIR}"
echo "RESULT_ROOT=${RESULT_ROOT}"
echo "EXP=${EXP}"
echo "LOG_DIR=${LOG_DIR}"
echo "Aggregation: FedSSP official uniform client aggregation"
echo "============================================================"

for seed in ${SEEDS}; do
  split_file="${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${seed}.json"
  out_dir="${RESULT_ROOT}/${EXP}_seed_${seed}"
  metrics="${out_dir}/metrics.csv"
  clients_csv="${out_dir}/client_metrics.csv"
  log_file="${LOG_DIR}/${EXP}_seed_${seed}.log"

  if [[ ! -f "${split_file}" ]]; then
    echo "Missing split: ${split_file}" >&2
    exit 1
  fi

  if is_complete "${metrics}" "${clients_csv}" \
    && [[ "${FORCE}" != "1" ]]; then
    echo "[SKIP COMPLETE] ${out_dir}"
    continue
  fi

  if [[ -e "${out_dir}" ]]; then
    archive_root="${RESULT_ROOT}/_fedssp_topology_archives/${STAMP}"
    mkdir -p "${archive_root}"
    mv "${out_dir}" "${archive_root}/"
    echo "[ARCHIVE] ${out_dir} -> ${archive_root}/"
  fi

  echo ""
  echo "------------------------------------------------------------"
  echo "[START] ${EXP} seed=${seed}"
  echo "Split: ${split_file}"
  echo "Output: ${out_dir}"
  echo "------------------------------------------------------------"

  set +e
  /usr/bin/time \
    -f 'Elapsed: %E\nMaxRSS: %M KB' \
    -o "${log_file}.time" \
    "${PYTHON_BIN}" \
    third_party/FedSSP_official/run_fedssp_topology_strict.py \
      --exp "${EXP}" \
      --seed "${seed}" \
      --split_file "${split_file}" \
      --datapath "${DATAPATH}" \
      --dataset "${DATASET}" \
      --clients "${CLIENTS}" \
      --result_root "${RESULT_ROOT}" \
      --num_rounds "${ROUNDS}" \
      --local_epoch "${LOCAL_EPOCH}" \
      --lr "${LR}" \
      --weight_decay "${WEIGHT_DECAY}" \
      --nlayer "${NLAYER}" \
      --hidden "${HIDDEN}" \
      --dropout "${DROPOUT}" \
      --batch_size "${BATCH_SIZE}" \
      --type_init "${TYPE_INIT}" \
      --n_rw "${N_RW}" \
      --n_dg "${N_DG}" \
      --momentum "${MOMENTUM}" \
      --tau_weight "${TAU_WEIGHT}" \
      --head "${HEAD}" \
      --device "cuda:${GPU}" \
      2>&1 | tee "${log_file}"

  status="${PIPESTATUS[0]}"
  set -e

  if [[ "${status}" -ne 0 ]]; then
    echo "${EXP}_seed_${seed} FAILED status=${status}" \
      | tee -a "${LOG_DIR}/failed.txt"
    exit "${status}"
  fi

  if ! is_complete "${metrics}" "${clients_csv}"; then
    echo "${EXP}_seed_${seed} INCOMPLETE" \
      | tee -a "${LOG_DIR}/failed.txt"
    exit 3
  fi

  echo "${EXP}_seed_${seed} OK" \
    | tee -a "${LOG_DIR}/finished.txt"
done

echo ""
echo "FedSSP topology-skew experiments finished."
echo "Logs: ${LOG_DIR}"