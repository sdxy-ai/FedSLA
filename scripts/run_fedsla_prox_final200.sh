#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedsla_prox_final200_v1}"

for seed in 0 1 2 3 4; do
  GPU="${GPU}" SCENARIO=mix6 SEED="${seed}" ROUNDS=200 PROX_MU=10 \
    PREFIX="${PREFIX}" FORCE="${FORCE}" bash scripts/run_fedsla_prox_one.sh
done
for seed in 0 1 2; do
  GPU="${GPU}" SCENARIO=mix10 SEED="${seed}" ROUNDS=200 PROX_MU=0.1 \
    PREFIX="${PREFIX}" FORCE="${FORCE}" bash scripts/run_fedsla_prox_one.sh
done
