#!/usr/bin/env bash
set -uo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
DATAPATH="${DATAPATH:-./data}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"

LOG_DIR="logs/fedssp_strict_bpn_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"

echo "============================================================"
echo "FedSSP strict BPN experiments"
echo "GPU=${GPU}"
echo "SEEDS=${SEEDS}"
echo "DATAPATH=${DATAPATH}"
echo "RESULT_ROOT=${RESULT_ROOT}"
echo "SPLIT_DIR=${SPLIT_DIR}"
echo "LOG_DIR=${LOG_DIR}"
echo "============================================================"

for seed in ${SEEDS}; do
  SPLIT_FILE="${SPLIT_DIR}/bpn_seed${seed}.json"
  EXP="fair_bpn_fedssp_official_strict_seed${seed}"
  OUT_DIR="${RESULT_ROOT}/${EXP}_seed_${seed}"

  if [[ ! -f "${SPLIT_FILE}" ]]; then
    echo "Missing split file: ${SPLIT_FILE}"
    exit 1
  fi

  if [[ -f "${OUT_DIR}/metrics.csv" && "${FORCE:-0}" != "1" ]]; then
    echo "[SKIP] ${OUT_DIR}/metrics.csv exists. Set FORCE=1 to rerun."
    echo "${EXP}_seed_${seed} SKIPPED" | tee -a "${LOG_DIR}/finished.txt"
    continue
  fi

  echo ""
  echo "------------------------------------------------------------"
  echo "Running FedSSP strict seed ${seed}"
  echo "Split: ${SPLIT_FILE}"
  echo "Output: ${OUT_DIR}"
  echo "------------------------------------------------------------"

  python third_party/FedSSP_official/run_fedssp_bpn_strict.py \
    --exp "${EXP}" \
    --seed "${seed}" \
    --split_file "${SPLIT_FILE}" \
    --datapath "${DATAPATH}" \
    --result_root "${RESULT_ROOT}" \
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
    2>&1 | tee "${LOG_DIR}/fedssp_strict_seed${seed}.log"

  status="${PIPESTATUS[0]}"
  if [[ "${status}" -ne 0 ]]; then
    echo "${EXP}_seed_${seed} FAILED status=${status}" | tee -a "${LOG_DIR}/failed.txt"
  else
    echo "${EXP}_seed_${seed} OK" | tee -a "${LOG_DIR}/finished.txt"
  fi
done

echo ""
echo "FedSSP strict BPN finished."
echo "Log dir: ${LOG_DIR}"