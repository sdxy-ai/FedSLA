#!/usr/bin/env bash
set -euo pipefail

run_group() {
  local scenario="$1"
  local mix="$2"
  local temperature="$3"
  local topk="$4"
  local gate="$5"
  local seeds="$6"

  echo
  echo "============================================================"
  echo "scenario=${scenario}"
  echo "mix=${mix} temperature=${temperature} topk=${topk}"
  echo "gate=${gate} seeds=${seeds}"
  echo "============================================================"

  for seed in ${seeds}; do
    GPU=0 \
    SCENARIO="${scenario}" \
    SEED="${seed}" \
    ROUNDS=200 \
    SCR_MIX="${mix}" \
    SPECTRAL_TEMP="${temperature}" \
    SPECTRAL_TOPK="${topk}" \
    SPECTRAL_DEGREE=16 \
    SPECTRAL_BANDS=8 \
    SPECTRAL_PROBES=8 \
    GATE_ENABLED="${gate}" \
    GATE_WARMUP=5 \
    GATE_DELTA=0.05 \
    GATE_MIN_GAIN=0 \
    GATE_F1_TOLERANCE=0 \
    GATE_BOOTSTRAP_SAMPLES=1000 \
    PREFIX=fedsla_scr_final200_v1 \
    FORCE=0 \
    bash scripts/run_fedsla_scr_one.sh
  done
}

# Mix6: 2 methods × 5 seeds = 10
run_group mix6 0.5 0.02 3 1 "0 1 2 3 4"
run_group mix6 0.5 0.02 3 0 "0 1 2 3 4"

# Mix10: 2 methods × 3 seeds = 6
run_group mix10 0.5 0.05 5 1 "0 1 2"
run_group mix10 0.5 0.05 5 0 "0 1 2"

echo
echo "[DONE] FedSLA-SCR final200"
