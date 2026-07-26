#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIOS="${SCENARIOS:-mix6}"
SEEDS="${SEEDS:-0}"
ALPHAS="${ALPHAS:-0.8}"
LAMBDAS="${LAMBDAS:-0.01}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-pfedgraph_core_v1}"
FORCE="${FORCE:-0}"
SIMILARITY_SOURCE="${SIMILARITY_SOURCE:-delta_initial}"

for scenario in ${SCENARIOS}; do
  for alpha in ${ALPHAS}; do
    for lambda_value in ${LAMBDAS}; do
      for seed in ${SEEDS}; do
        GPU="${GPU}" \
        SCENARIO="${scenario}" \
        SEED="${seed}" \
        ROUNDS="${ROUNDS}" \
        GRAPH_ALPHA="${alpha}" \
        GRAPH_LAMBDA="${lambda_value}" \
        SIMILARITY_SOURCE="${SIMILARITY_SOURCE}" \
        PREFIX="${PREFIX}" \
        FORCE="${FORCE}" \
        bash scripts/run_pfedgraph_core_one.sh
      done
    done
  done
done

echo "[DONE] scenarios=${SCENARIOS} alphas=${ALPHAS} lambdas=${LAMBDAS} seeds=${SEEDS}"
