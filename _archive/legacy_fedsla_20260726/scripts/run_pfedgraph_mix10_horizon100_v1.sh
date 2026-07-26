#!/usr/bin/env bash
set -euo pipefail

run_pair() {
  local alpha="$1"
  local lambda_value="$2"

  echo
  echo "============================================================"
  echo "Mix10 alpha=${alpha} lambda=${lambda_value}"
  echo "============================================================"

  GPU=0 \
  SCENARIO=mix10 \
  SEED=0 \
  ROUNDS=100 \
  GRAPH_ALPHA="${alpha}" \
  GRAPH_LAMBDA="${lambda_value}" \
  SIMILARITY_SOURCE=delta_initial \
  PREFIX=pfedgraph_mix10_horizon100_v1 \
  FORCE=0 \
  bash scripts/run_pfedgraph_core_one.sh
}

run_pair 0.4 0
run_pair 0 0.1
run_pair 0.4 0.001
run_pair 0 0
run_pair 0.1 0
run_pair 1.6 0

echo
echo "[DONE] Mix10 100-round candidate audit"
