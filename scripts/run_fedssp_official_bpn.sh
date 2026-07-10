#!/usr/bin/env bash
set -uo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
DATAPATH="${DATAPATH:-./data}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
LOG_DIR="logs/fedssp_official_bpn_$(date +%Y%m%d_%H%M%S)"

mkdir -p "${LOG_DIR}"

echo "FedSSP official-aligned BPN"
echo "GPU=${GPU}"
echo "SEEDS=${SEEDS}"
echo "DATAPATH=${DATAPATH}"
echo "RESULT_ROOT=${RESULT_ROOT}"
echo "LOG_DIR=${LOG_DIR}"

for seed in ${SEEDS}; do
  echo ""
  echo "============================================================"
  echo "Running FedSSP official-aligned seed ${seed}"
  echo "============================================================"

  python third_party/FedSSP_official/run_fedssp_bpn_paper.py \
    --exp fair_bpn_fedssp_official_aligned \
    --seed "${seed}" \
    --split_seed 123 \
    --datapath "${DATAPATH}" \
    --result_root "${RESULT_ROOT}" \
    --datasets BZR,PROTEINS,NCI1 \
    --train_ratio 0.6 \
    --val_ratio 0.2 \
    --test_ratio 0.2 \
    --num_rounds 100 \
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
    --device cuda:${GPU} \
    2>&1 | tee "${LOG_DIR}/fedssp_seed${seed}.log"

  status="${PIPESTATUS[0]}"
  if [[ "${status}" -ne 0 ]]; then
    echo "seed ${seed} FAILED with status ${status}" | tee -a "${LOG_DIR}/failed.txt"
  else
    echo "seed ${seed} OK" | tee -a "${LOG_DIR}/finished.txt"
  fi
done

echo ""
echo "All FedSSP official-aligned BPN runs finished."
echo "Logs: ${LOG_DIR}"