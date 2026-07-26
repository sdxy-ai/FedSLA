#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedsla_scr_v2_fast_screen_v1}"

run_group() {
  local scenario="$1"
  local rounds="$2"
  local structure_temperature="$3"
  local topk="$4"

  echo
  echo "============================================================"
  echo "FedSLA-SCR-v2 fast screen"
  echo "scenario=${scenario} rounds=${rounds}"
  echo "mix=0.5 structure_temperature=${structure_temperature} topk=${topk}"
  echo "task_power=1 task_ema=0.8 task_temperature=adaptive-median"
  echo "seeds=0 1 2"
  echo "============================================================"

  for seed in 0 1 2; do
    GPU="${GPU}" \
    SCENARIO="${scenario}" \
    SEED="${seed}" \
    ROUNDS="${rounds}" \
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

# Existing v1 evidence shows Mix6 converges early; Mix10 needs a longer screen.
run_group mix6 80 0.02 3
run_group mix10 120 0.05 5

echo
printf '%s\n' "[DONE] FedSLA-SCR-v2 fast screen: 6 runs"
