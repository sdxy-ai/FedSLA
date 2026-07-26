#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"; SCENARIO="${SCENARIO:-mix6}"; SEEDS="${SEEDS:-0}"; ROUNDS="${ROUNDS:-60}"
CONFIGS="${CONFIGS:-0:0.05:3:1 0.25:0.05:3:1 0.5:0.05:3:1 1:0.05:3:1}"; PREFIX="${PREFIX:-fedsla_scr_sweep_v1}"; FORCE="${FORCE:-0}"
for spec in ${CONFIGS}; do IFS=':' read -r mix temp topk gate <<< "${spec}"; for seed in ${SEEDS}; do
 GPU="${GPU}" SCENARIO="${SCENARIO}" SEED="${seed}" ROUNDS="${ROUNDS}" SCR_MIX="${mix}" SPECTRAL_TEMP="${temp}" SPECTRAL_TOPK="${topk}" GATE_ENABLED="${gate}" PREFIX="${PREFIX}" FORCE="${FORCE}" bash scripts/run_fedsla_scr_one.sh
done; done
