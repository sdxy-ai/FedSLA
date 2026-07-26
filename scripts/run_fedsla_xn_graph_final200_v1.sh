#!/usr/bin/env bash
set -euo pipefail

echo "===== mix6 alpha=3.2 lambda=1 ====="
for seed in 0 1 2 3 4; do
  GPU=0 \
  SCENARIO=mix6 \
  SEED="${seed}" \
  ROUNDS=200 \
  GRAPH_ALPHA=3.2 \
  GRAPH_LAMBDA=1 \
  ADAPTER_ENABLED=1 \
  ADAPTER_RANK=1 \
  ADAPTER_GAMMA=1 \
  SIMILARITY_SOURCE=delta_initial \
  PREFIX=fedsla_xn_graph_final200_v1 \
  FORCE=0 \
  bash scripts/run_fedsla_xn_graph_one.sh
done

echo "===== mix6 alpha=0.4 lambda=0 ====="
for seed in 0 1 2 3 4; do
  GPU=0 \
  SCENARIO=mix6 \
  SEED="${seed}" \
  ROUNDS=200 \
  GRAPH_ALPHA=0.4 \
  GRAPH_LAMBDA=0 \
  ADAPTER_ENABLED=1 \
  ADAPTER_RANK=1 \
  ADAPTER_GAMMA=1 \
  SIMILARITY_SOURCE=delta_initial \
  PREFIX=fedsla_xn_graph_final200_v1 \
  FORCE=0 \
  bash scripts/run_fedsla_xn_graph_one.sh
done

echo "===== mix10 alpha=0.1 lambda=0.1 ====="
for seed in 0 1 2; do
  GPU=0 \
  SCENARIO=mix10 \
  SEED="${seed}" \
  ROUNDS=200 \
  GRAPH_ALPHA=0.1 \
  GRAPH_LAMBDA=0.1 \
  ADAPTER_ENABLED=1 \
  ADAPTER_RANK=1 \
  ADAPTER_GAMMA=1 \
  SIMILARITY_SOURCE=delta_initial \
  PREFIX=fedsla_xn_graph_final200_v1 \
  FORCE=0 \
  bash scripts/run_fedsla_xn_graph_one.sh
done

echo "===== mix10 alpha=0.1 lambda=0 ====="
for seed in 0 1 2; do
  GPU=0 \
  SCENARIO=mix10 \
  SEED="${seed}" \
  ROUNDS=200 \
  GRAPH_ALPHA=0.1 \
  GRAPH_LAMBDA=0 \
  ADAPTER_ENABLED=1 \
  ADAPTER_RANK=1 \
  ADAPTER_GAMMA=1 \
  SIMILARITY_SOURCE=delta_initial \
  PREFIX=fedsla_xn_graph_final200_v1 \
  FORCE=0 \
  bash scripts/run_fedsla_xn_graph_one.sh
done

