#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:-mix6}"
SEEDS="${SEEDS:-0}"
ROUNDS="${ROUNDS:-60}"
CONFIGS="${CONFIGS:-0:0 0.4:0.001 3.2:1}"
PREFIX="${PREFIX:-fedsla_xn_graph_candidates_v1}"
FORCE="${FORCE:-0}"
SIMILARITY_SOURCE="${SIMILARITY_SOURCE:-delta_initial}"

for pair in ${CONFIGS}; do
  alpha="${pair%%:*}"
  lambda_value="${pair#*:}"
  [[ "${alpha}" != "${pair}" && "${lambda_value}" != "${pair}" ]] || {
    echo "[FATAL] Bad pair '${pair}', expected alpha:lambda" >&2
    exit 2
  }
  for seed in ${SEEDS}; do
    GPU="${GPU}" SCENARIO="${SCENARIO}" SEED="${seed}" ROUNDS="${ROUNDS}" \
    GRAPH_ALPHA="${alpha}" GRAPH_LAMBDA="${lambda_value}" \
    SIMILARITY_SOURCE="${SIMILARITY_SOURCE}" ADAPTER_ENABLED=1 \
    ADAPTER_RANK=1 ADAPTER_GAMMA=1 PREFIX="${PREFIX}" FORCE="${FORCE}" \
    bash scripts/run_fedsla_xn_graph_one.sh
  done
done

echo "[DONE] scenario=${SCENARIO} configs=${CONFIGS} seeds=${SEEDS}"
