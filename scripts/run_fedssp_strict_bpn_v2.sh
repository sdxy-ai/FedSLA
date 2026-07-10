#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-100}"
DATAPATH="${DATAPATH:-./data}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
LOG_ROOT="${LOG_ROOT:-./logs}"
FORCE="${FORCE:-0}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/bpn_strict_v2_fedssp_${STAMP}"
LOCK_FILE="/tmp/fedsla_gpu_${GPU}.lock"
mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "GPU ${GPU} is locked by another FedSLA/FedSSP experiment: ${LOCK_FILE}" >&2
  exit 2
fi

is_complete() {
  local metrics="$1"
  python - "$metrics" "$ROUNDS" <<'PY'
import sys
from pathlib import Path
import pandas as pd
p = Path(sys.argv[1]); rounds = int(sys.argv[2])
if not p.is_file(): sys.exit(1)
try: df = pd.read_csv(p)
except Exception: sys.exit(1)
if df.empty: sys.exit(1)
col = next((c for c in ["current_round", "curr_round", "round"] if c in df.columns), None)
if col is None: sys.exit(1)
last = int(float(df.iloc[-1][col]))
sys.exit(0 if len(df) >= rounds and last >= rounds - 1 else 1)
PY
}

for seed in ${SEEDS}; do
  split_file="${SPLIT_DIR}/bpn_seed${seed}.json"
  exp="strictv2_bpn_fedssp_official_seed${seed}"
  out_dir="${RESULT_ROOT}/${exp}_seed_${seed}"
  metrics="${out_dir}/metrics.csv"
  log_file="${LOG_DIR}/${exp}_seed_${seed}.log"

  [[ -f "${split_file}" ]] || { echo "Missing split: ${split_file}" >&2; exit 1; }
  if is_complete "${metrics}" && [[ "${FORCE}" != "1" ]]; then
    echo "[SKIP COMPLETE] ${out_dir}"
    continue
  fi
  if [[ -e "${out_dir}" ]]; then
    archive_root="${RESULT_ROOT}/_strictv2_archives/${STAMP}"
    mkdir -p "${archive_root}"
    mv "${out_dir}" "${archive_root}/"
  fi

  echo "[START] ${exp} seed=${seed}"
  set +e
  /usr/bin/time -f 'Elapsed: %E\nMaxRSS: %M KB' -o "${log_file}.time" \
    python third_party/FedSSP_official/run_fedssp_bpn_strict.py \
      --exp "${exp}" \
      --seed "${seed}" \
      --split_file "${split_file}" \
      --datapath "${DATAPATH}" \
      --result_root "${RESULT_ROOT}" \
      --num_rounds "${ROUNDS}" \
      --local_epoch 5 \
      --lr 0.001 \
      --weight_decay 0.0005 \
      --nlayer 2 \
      --hidden 64 \
      --dropout 0.5 \
      --batch_size 32 \
      --type_init rw_dg \
      --n_rw 16 \
      --n_dg 16 \
      --momentum 0.5 \
      --tau_weight 100.0 \
      --head 4 \
      --device "cuda:${GPU}" \
      2>&1 | tee "${log_file}"
  status="${PIPESTATUS[0]}"
  set -e

  if [[ "${status}" -ne 0 ]]; then
    echo "${exp}_seed_${seed} FAILED status=${status}" | tee -a "${LOG_DIR}/failed.txt"
    exit "${status}"
  fi
  if ! is_complete "${metrics}"; then
    echo "${exp}_seed_${seed} INCOMPLETE" | tee -a "${LOG_DIR}/failed.txt"
    exit 3
  fi
  echo "${exp}_seed_${seed} OK" | tee -a "${LOG_DIR}/finished.txt"
done

echo "Strict-v2 FedSSP BPN experiments finished. Logs: ${LOG_DIR}"