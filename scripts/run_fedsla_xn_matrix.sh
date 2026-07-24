#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIOS="${SCENARIOS:-mix6}"
METHODS="${METHODS:-local shared always rc oracle}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-100}"
PREFIX="${PREFIX:-xn_final_v1}"
FORCE="${FORCE:-0}"

for scenario in ${SCENARIOS}; do
  for seed in ${SEEDS}; do
    for method in ${METHODS}; do
      GPU="${GPU}" \
      SCENARIO="${scenario}" \
      METHOD="${method}" \
      SEED="${seed}" \
      ROUNDS="${ROUNDS}" \
      FORCE="${FORCE}" \
      PREFIX="${PREFIX}" \
      bash scripts/run_fedsla_xn_one.sh
    done
  done
done

echo "[DONE] scenarios=${SCENARIOS} methods=${METHODS} seeds=${SEEDS}"
