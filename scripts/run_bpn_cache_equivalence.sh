#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
ROUNDS="${ROUNDS:-3}"
SEED="${SEED:-0}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
LOG_ROOT="${LOG_ROOT:-./logs}"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/bpn_cache_equivalence_${STAMP}"
LOCK_FILE="/tmp/fedsla_gpu_${GPU}.lock"
mkdir -p "${LOG_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "GPU ${GPU} is locked by another FedSLA/FedSSP experiment: ${LOCK_FILE}" >&2
  exit 2
fi

SPLIT_FILE="${SPLIT_DIR}/bpn_seed${SEED}.json"
[[ -f "${SPLIT_FILE}" ]] || { echo "Missing split file: ${SPLIT_FILE}" >&2; exit 1; }

COMMON=(
  --seed "${SEED}"
  --split_file "${SPLIT_FILE}"
  --result_root "${RESULT_ROOT}"
  --use_cuda 1
  --gpuid "${GPU}"
  --scenario graph_fl
  --task graph_cls
  --dataset BZR,PROTEINS,NCI1
  --simulation graph_fl_cross_domain
  --clients 3
  --algorithm fedavg
  --model gin
  --rounds "${ROUNDS}"
  --hid_dim 64
  --num_layers 2
  --dropout 0.5
  --batch_size 32
  --local_lr 0.001
  --weight_decay 0.0005
  --global_epochs 5
  --agg_weight sample
  --graph_data_on_cpu 1
)

run_mode() {
  local mode="$1"
  local cache_flag="$2"
  local exp="cachecheck_bpn_fedavg_${mode}_seed${SEED}"
  local out_dir="${RESULT_ROOT}/${exp}_seed_${SEED}"
  local log_file="${LOG_DIR}/${exp}.log"
  rm -rf "${out_dir}"
  echo "[START] ${exp} cache_graph_batches=${cache_flag}"
  /usr/bin/time -f 'Elapsed: %E\nMaxRSS: %M KB' -o "${log_file}.time" \
    python run_exp.py \
      --exp "${exp}" \
      "${COMMON[@]}" \
      --cache_graph_batches "${cache_flag}" \
      2>&1 | tee "${log_file}"
}

run_mode cache_on 1
run_mode cache_off 0

python scripts/compare_bpn_cache_equivalence.py \
  --on "${RESULT_ROOT}/cachecheck_bpn_fedavg_cache_on_seed${SEED}_seed_${SEED}/metrics.csv" \
  --off "${RESULT_ROOT}/cachecheck_bpn_fedavg_cache_off_seed${SEED}_seed_${SEED}/metrics.csv" \
  --tol "${TOL:-1e-5}"

echo "Cache equivalence check finished. Logs: ${LOG_DIR}"