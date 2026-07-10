#!/usr/bin/env bash
set -uo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
SEEDS="${SEEDS:-0 1 2}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
RESULT_ROOT="${RESULT_ROOT:-./results}"

LOG_DIR="logs/bpn_strict_openfgl_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"

run_one () {
  local EXP="$1"
  local SEED="$2"
  shift 2

  local SPLIT_FILE="${SPLIT_DIR}/bpn_seed${SEED}.json"
  local LOG_FILE="${LOG_DIR}/${EXP}_seed_${SEED}.log"
  local OUT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"

  if [[ ! -f "${SPLIT_FILE}" ]]; then
    echo "Missing split file: ${SPLIT_FILE}"
    exit 1
  fi

  if [[ -f "${OUT_DIR}/metrics.csv" && "${FORCE:-0}" != "1" ]]; then
    echo "[SKIP] ${OUT_DIR}/metrics.csv exists. Set FORCE=1 to rerun."
    echo "${EXP}_seed_${SEED} SKIPPED" | tee -a "${LOG_DIR}/finished.txt"
    return 0
  fi

  echo ""
  echo "------------------------------------------------------------"
  echo "[START] ${EXP} seed=${SEED}"
  echo "Split: ${SPLIT_FILE}"
  echo "Output: ${OUT_DIR}"
  echo "------------------------------------------------------------"

  python run_exp.py \
    --exp "${EXP}" \
    --seed "${SEED}" \
    --split_file "${SPLIT_FILE}" \
    --result_root "${RESULT_ROOT}" \
    --use_cuda "${USE_CUDA}" \
    --gpuid "${GPU}" \
    "$@" 2>&1 | tee "${LOG_FILE}"

  status="${PIPESTATUS[0]}"
  if [[ "${status}" -ne 0 ]]; then
    echo "${EXP}_seed_${SEED} FAILED status=${status}" | tee -a "${LOG_DIR}/failed.txt"
  else
    echo "${EXP}_seed_${SEED} OK" | tee -a "${LOG_DIR}/finished.txt"
  fi
}

echo "============================================================"
echo "Strict BPN OpenFGL methods"
echo "GPU=${GPU}"
echo "SEEDS=${SEEDS}"
echo "SPLIT_DIR=${SPLIT_DIR}"
echo "RESULT_ROOT=${RESULT_ROOT}"
echo "LOG_DIR=${LOG_DIR}"
echo "============================================================"

for seed in ${SEEDS}; do
  run_one "strict_bpn_fedavg_gin_seed${seed}" "${seed}" \
    --scenario graph_fl \
    --task graph_cls \
    --dataset BZR,PROTEINS,NCI1 \
    --simulation graph_fl_cross_domain \
    --clients 3 \
    --algorithm fedavg \
    --model gin \
    --rounds 100 \
    --hid_dim 64 \
    --num_layers 2 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 0.0005 \
    --global_epochs 5 \
    --agg_weight sample
done

for seed in ${SEEDS}; do
  run_one "strict_bpn_fedprox_gin_mu1e3_seed${seed}" "${seed}" \
    --scenario graph_fl \
    --task graph_cls \
    --dataset BZR,PROTEINS,NCI1 \
    --simulation graph_fl_cross_domain \
    --clients 3 \
    --algorithm fedprox \
    --model gin \
    --rounds 100 \
    --hid_dim 64 \
    --num_layers 2 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 0.0005 \
    --global_epochs 5 \
    --fedprox_mu 0.001 \
    --agg_weight sample
done

for seed in ${SEEDS}; do
  run_one "strict_bpn_global_cheb_k7_seed${seed}" "${seed}" \
    --scenario graph_fl \
    --task graph_cls \
    --dataset BZR,PROTEINS,NCI1 \
    --simulation graph_fl_cross_domain \
    --clients 3 \
    --algorithm fedsla \
    --model fedsla_cheb \
    --rounds 100 \
    --hid_dim 64 \
    --num_layers 2 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 0.0005 \
    --cheb_k 7 \
    --rank 1 \
    --adapter_alpha 0 \
    --adapter_epochs 0 \
    --global_epochs 5 \
    --supa_beta 0 \
    --supa_adaptive_beta 0 \
    --agg_weight sample
done

for seed in ${SEEDS}; do
  run_one "strict_bpn_fedsla_alpha0_k7_r1_seed${seed}" "${seed}" \
    --scenario graph_fl \
    --task graph_cls \
    --dataset BZR,PROTEINS,NCI1 \
    --simulation graph_fl_cross_domain \
    --clients 3 \
    --algorithm fedsla \
    --model fedsla_cheb \
    --rounds 100 \
    --hid_dim 64 \
    --num_layers 2 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 0.0005 \
    --cheb_k 7 \
    --rank 1 \
    --adapter_alpha 0 \
    --adapter_epochs 0 \
    --global_epochs 5 \
    --supa_beta 0 \
    --supa_adaptive_beta 0 \
    --agg_weight sample
done

for seed in ${SEEDS}; do
  run_one "strict_bpn_fedsla_supa_v2_center_adapt_beta01_tau05_seed${seed}" "${seed}" \
    --scenario graph_fl \
    --task graph_cls \
    --dataset BZR,PROTEINS,NCI1 \
    --simulation graph_fl_cross_domain \
    --clients 3 \
    --algorithm fedsla \
    --model fedsla_cheb \
    --rounds 100 \
    --hid_dim 64 \
    --num_layers 2 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 0.0005 \
    --cheb_k 7 \
    --rank 1 \
    --adapter_alpha 0 \
    --adapter_epochs 0 \
    --global_epochs 5 \
    --supa_beta 0.1 \
    --supa_tau 0.5 \
    --supa_center_fingerprint 1 \
    --supa_adaptive_beta 1 \
    --supa_min_beta 0 \
    --supa_mask_self 0 \
    --agg_weight sample
done

echo ""
echo "Strict BPN OpenFGL methods finished."
echo "Logs: ${LOG_DIR}"