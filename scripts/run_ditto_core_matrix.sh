#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIOS="${SCENARIOS:-mix6}"
SEEDS="${SEEDS:-0}"
LAMBDAS="${LAMBDAS:-0.01}"
ROUNDS="${ROUNDS:-200}"
PREFIX="${PREFIX:-ditto_core_v1}"
FORCE="${FORCE:-0}"

for scenario in ${SCENARIOS}; do
  for lambda_value in ${LAMBDAS}; do
    for seed in ${SEEDS}; do
      GPU="${GPU}" \
      SCENARIO="${scenario}" \
      SEED="${seed}" \
      ROUNDS="${ROUNDS}" \
      DITTO_LAMBDA="${lambda_value}" \
      PREFIX="${PREFIX}" \
      FORCE="${FORCE}" \
      bash scripts/run_ditto_core_one.sh
    done
  done
done

echo "[DONE] scenarios=${SCENARIOS} lambdas=${LAMBDAS} seeds=${SEEDS}"
