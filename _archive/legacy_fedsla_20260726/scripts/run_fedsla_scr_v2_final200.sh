#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedsla_scr_v2_final200_v1}"

run_group() {
  local scenario="$1"
  local structure_temperature="$2"
  local topk="$3"
  local seeds="$4"

  echo
  echo "============================================================"
  echo "FedSLA-SCR-v2 final200"
  echo "scenario=${scenario}"
  echo "mix=0.5 structure_temperature=${structure_temperature} topk=${topk}"
  echo "task_power=1 task_ema=0.8 adaptive_task_temperature"
  echo "seeds=${seeds}"
  echo "============================================================"

  for seed in ${seeds}; do
    GPU="${GPU}" \
    SCENARIO="${scenario}" \
    SEED="${seed}" \
    ROUNDS=200 \
    SCR_MIX=0.5 \
    SPECTRAL_TEMP="${structure_temperature}" \
    SPECTRAL_TOPK="${topk}" \
    TASK_POWER=1 \
    TASK_EMA=0.8 \
    TASK_TEMP_SCALE=1 \
    GATE_ENABLED=1 \
    GATE_WARMUP=5 \
    GATE_BOOTSTRAP_SAMPLES=1000 \
    PREFIX="${PREFIX}" \
    FORCE="${FORCE}" \
    bash scripts/run_fedsla_scr_v2_one.sh
  done
}

run_group mix6 0.02 3 "0 1 2 3 4"
run_group mix10 0.05 5 "0 1 2"

echo
printf '%s\n' "[DONE] FedSLA-SCR-v2 final200: 8 runs"
