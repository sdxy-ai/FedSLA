#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIOS="${SCENARIOS:-twitch6 mix6}"
METHODS="${METHODS:-local shared oracle rc}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-xn_audit}"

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
