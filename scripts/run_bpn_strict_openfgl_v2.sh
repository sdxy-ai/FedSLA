#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-fedavg fedprox global_cheb alpha0 supa}"
ROUNDS="${ROUNDS:-100}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-0}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
LOG_ROOT="${LOG_ROOT:-./logs}"
FORCE="${FORCE:-0}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/bpn_strict_v2_openfgl_${STAMP}"
LOCK_FILE="/tmp/fedsla_gpu_${GPU}.lock"
mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "GPU ${GPU} is locked by another FedSLA/FedSSP experiment: ${LOCK_FILE}" >&2
  exit 2
fi

{
  echo "timestamp=${STAMP}"
  echo "gpu=${GPU}"
  echo "seeds=${SEEDS}"
  echo "methods=${METHODS}"
  echo "rounds=${ROUNDS}"
  echo "graph_data_on_cpu=1"
  echo "cache_graph_batches=${CACHE_GRAPH_BATCHES}"
  echo "git_branch=$(git branch --show-current 2>/dev/null || true)"
  echo "git_commit=$(git rev-parse HEAD 2>/dev/null || true)"
  python --version
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
} > "${LOG_DIR}/metadata.txt"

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

archive_existing() {
  local out_dir="$1"
  [[ -e "${out_dir}" ]] || return 0
  local archive_root="${RESULT_ROOT}/_strictv2_archives/${STAMP}"
  mkdir -p "${archive_root}"
  mv "${out_dir}" "${archive_root}/"
}

run_one() {
  local exp="$1"
  local seed="$2"
  shift 2
  local split_file="${SPLIT_DIR}/bpn_seed${seed}.json"
  local out_dir="${RESULT_ROOT}/${exp}_seed_${seed}"
  local metrics="${out_dir}/metrics.csv"
  local log_file="${LOG_DIR}/${exp}_seed_${seed}.log"

  [[ -f "${split_file}" ]] || { echo "Missing split: ${split_file}" >&2; exit 1; }

  if is_complete "${metrics}" && [[ "${FORCE}" != "1" ]]; then
    echo "[SKIP COMPLETE] ${out_dir}"
    echo "${exp}_seed_${seed} SKIPPED_COMPLETE" >> "${LOG_DIR}/finished.txt"
    return 0
  fi
  if [[ -e "${out_dir}" ]]; then
    archive_existing "${out_dir}"
  fi

  echo "============================================================"
  echo "[START] ${exp} seed=${seed}"
  echo "split=${split_file}"
  echo "output=${out_dir}"
  echo "============================================================"

  set +e
  /usr/bin/time -f 'Elapsed: %E\nMaxRSS: %M KB' -o "${log_file}.time" \
    python run_exp.py \
      --exp "${exp}" \
      --seed "${seed}" \
      --split_file "${split_file}" \
      --result_root "${RESULT_ROOT}" \
      --use_cuda "${USE_CUDA}" \
      --gpuid "${GPU}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset BZR,PROTEINS,NCI1 \
      --simulation graph_fl_cross_domain \
      --clients 3 \
      --rounds "${ROUNDS}" \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --weight_decay 0.0005 \
      --global_epochs 5 \
      --agg_weight sample \
      --graph_data_on_cpu 1 \
      --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
      "$@" 2>&1 | tee "${log_file}"
  status="${PIPESTATUS[0]}"
  set -e

  if [[ "${status}" -ne 0 ]]; then
    echo "${exp}_seed_${seed} FAILED status=${status}" | tee -a "${LOG_DIR}/failed.txt"
    return "${status}"
  fi
  if ! is_complete "${metrics}"; then
    echo "${exp}_seed_${seed} INCOMPLETE" | tee -a "${LOG_DIR}/failed.txt"
    return 3
  fi
  echo "${exp}_seed_${seed} OK" | tee -a "${LOG_DIR}/finished.txt"
}

contains_method() {
  [[ " ${METHODS} " == *" $1 "* ]]
}

for seed in ${SEEDS}; do
  if contains_method fedavg; then
    run_one "strictv2_bpn_fedavg_gin_seed${seed}" "${seed}" \
      --algorithm fedavg --model gin
  fi

done

for seed in ${SEEDS}; do
  if contains_method fedprox; then
    run_one "strictv2_bpn_fedprox_gin_mu1e3_seed${seed}" "${seed}" \
      --algorithm fedprox --model gin --fedprox_mu 0.001
  fi

done

for seed in ${SEEDS}; do
  if contains_method global_cheb; then
    run_one "strictv2_bpn_global_cheb_k7_seed${seed}" "${seed}" \
      --algorithm fedsla --model global_cheb \
      --cheb_k 7 --adapter_epochs 0 \
      --spectral_update_agg 0 --supa_beta 0 --supa_adaptive_beta 0
  fi

done

for seed in ${SEEDS}; do
  if contains_method alpha0; then
    run_one "strictv2_bpn_fedsla_alpha0_k7_r1_seed${seed}" "${seed}" \
      --algorithm fedsla --model fedsla_cheb \
      --cheb_k 7 --rank 1 --adapter_alpha 0 \
      --adapter_epochs 0 \
      --spectral_update_agg 0 --supa_beta 0 --supa_adaptive_beta 0
  fi

done

for seed in ${SEEDS}; do
  if contains_method supa; then
    run_one "strictv2_bpn_fedsla_supa_v2_center_adapt_beta01_tau05_seed${seed}" "${seed}" \
      --algorithm fedsla --model fedsla_cheb \
      --cheb_k 7 --rank 1 --adapter_alpha 0 \
      --adapter_epochs 0 \
      --spectral_update_agg 1 \
      --supa_beta 0.1 \
      --supa_tau 0.5 \
      --supa_start_round 1 \
      --supa_layers conv2 \
      --supa_normalize l1 \
      --supa_include_sample_weight 1 \
      --supa_center_fingerprint 1 \
      --supa_adaptive_beta 1 \
      --supa_min_beta 0 \
      --supa_mask_self 0 \
      --supa_conf_threshold 0
  fi

done

echo "Strict-v2 BPN OpenFGL experiments finished. Logs: ${LOG_DIR}"