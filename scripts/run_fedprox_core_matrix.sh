#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIOS="${SCENARIOS:-mix6}"
SEEDS="${SEEDS:-0}"
MUS="${MUS:-0.01}"
ROUNDS="${ROUNDS:-200}"
PREFIX="${PREFIX:-fedprox_core_v1}"
FORCE="${FORCE:-0}"

for scenario in ${SCENARIOS}; do
  for mu in ${MUS}; do
    for seed in ${SEEDS}; do
      GPU="${GPU}" \
      SCENARIO="${scenario}" \
      SEED="${seed}" \
      ROUNDS="${ROUNDS}" \
      FEDPROX_MU="${mu}" \
      PREFIX="${PREFIX}" \
      FORCE="${FORCE}" \
      bash scripts/run_fedprox_core_one.sh
    done
  done
done

echo "[DONE] scenarios=${SCENARIOS} mus=${MUS} seeds=${SEEDS}"
