#!/usr/bin/env bash
set -Eeuo pipefail

# General official-FedSSP topology-skew runner.
#
# Example:
#   DATASET=NCI1 CLIENTS=5 SEEDS="0 1 2" \
#     bash scripts/run_fedssp_topology_decision_v1.sh

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET="${DATASET:-NCI1}"
CLIENTS="${CLIENTS:-5}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"

DATAPATH="${DATAPATH:-./data}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
PREFIX="${PREFIX:-decisionv1}"
FORCE="${FORCE:-0}"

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

DATASET_LOWER="$(printf '%s' "${DATASET}" | tr '[:upper:]' '[:lower:]')"
EXP="topo${CLIENTS}_${PREFIX}_${DATASET_LOWER}_fedssp_${ROUNDS}r"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_DIR:-logs/topo${CLIENTS}_${PREFIX}_fedssp_${DATASET_LOWER}_${ROUNDS}r_${STAMP}}"
ARCHIVE_ROOT="${RESULT_ROOT}/_${PREFIX}_archives/${STAMP}"

if [[ "${USE_CUDA}" == "1" ]]; then
    DEVICE="${DEVICE:-cuda:${GPU}}"
else
    DEVICE="${DEVICE:-cpu}"
fi

mkdir -p "${LOG_DIR}" "${RESULT_ROOT}"

is_complete() {
    local metrics="$1"
    local clients_csv="$2"
    "${PYTHON_BIN}" - "${metrics}" "${clients_csv}" "${ROUNDS}" "${CLIENTS}" <<'PY'
import sys
from pathlib import Path
import pandas as pd

metrics_path = Path(sys.argv[1])
clients_path = Path(sys.argv[2])
rounds = int(sys.argv[3])
clients = int(sys.argv[4])

if not metrics_path.is_file() or not clients_path.is_file():
    raise SystemExit(1)

try:
    metrics = pd.read_csv(metrics_path)
    client_metrics = pd.read_csv(clients_path)
except Exception:
    raise SystemExit(1)

metric_round = next(
    (c for c in ("current_round", "curr_round", "round") if c in metrics.columns),
    None,
)
client_round = next(
    (c for c in ("current_round", "curr_round", "round") if c in client_metrics.columns),
    None,
)
client_id = next(
    (c for c in ("client_id", "client", "client_idx", "cid") if c in client_metrics.columns),
    None,
)

ok = (
    metric_round is not None
    and client_round is not None
    and client_id is not None
    and len(metrics) == rounds
    and metrics[metric_round].nunique() == rounds
    and len(client_metrics) == rounds * clients
    and client_metrics[client_round].nunique() == rounds
    and client_metrics[client_id].nunique() == clients
    and client_metrics.duplicated([client_round, client_id]).sum() == 0
)
raise SystemExit(0 if ok else 1)
PY
}

if [[ ! -f third_party/FedSSP_official/run_fedssp_topology_strict.py ]]; then
    echo "[ERROR] Missing official wrapper:" >&2
    echo "third_party/FedSSP_official/run_fedssp_topology_strict.py" >&2
    exit 2
fi

for seed in ${SEEDS}; do
    split_file="${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${seed}.json"
    out_dir="${RESULT_ROOT}/${EXP}_seed_${seed}"
    metrics="${out_dir}/metrics.csv"
    clients_csv="${out_dir}/client_metrics.csv"
    log_file="${LOG_DIR}/${EXP}_seed_${seed}.log"

    if [[ ! -f "${split_file}" ]]; then
        echo "[ERROR] Missing canonical split: ${split_file}" >&2
        exit 3
    fi

    if is_complete "${metrics}" "${clients_csv}" && [[ "${FORCE}" != "1" ]]; then
        echo "[SKIP COMPLETE] ${out_dir}"
        continue
    fi

    if [[ -e "${out_dir}" && "${FORCE}" == "1" ]]; then
        mkdir -p "${ARCHIVE_ROOT}"
        mv "${out_dir}" "${ARCHIVE_ROOT}/"
        echo "[ARCHIVE] ${out_dir} -> ${ARCHIVE_ROOT}/"
    fi

    echo "================================================================"
    echo "Experiment      : ${EXP}_seed_${seed}"
    echo "Method          : FedSSP official"
    echo "Dataset/clients : ${DATASET}/${CLIENTS}"
    echo "Rounds/seed     : ${ROUNDS}/${seed}"
    echo "Split           : ${split_file}"
    echo "Device          : ${DEVICE}"
    echo "Output          : ${out_dir}"
    echo "================================================================"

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
        --device "${DEVICE}" \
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
        exit 4
    fi

    echo "${EXP}_seed_${seed} OK" \
        | tee -a "${LOG_DIR}/finished.txt"
done

echo "[DONE] Official FedSSP topology experiments"
echo "Logs: ${LOG_DIR}"