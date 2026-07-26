#!/usr/bin/env bash
set -euo pipefail

run_config() {
  local scenario="$1"
  local alpha="$2"
  local lambda_value="$3"
  local seeds="$4"

  echo
  echo "============================================================"
  echo "${scenario}: alpha=${alpha}, lambda=${lambda_value}"
  echo "seeds=${seeds}"
  echo "============================================================"

  for seed in ${seeds}; do
    GPU=0 \
    SCENARIO="${scenario}" \
    SEED="${seed}" \
    ROUNDS=200 \
    GRAPH_ALPHA="${alpha}" \
    GRAPH_LAMBDA="${lambda_value}" \
    SIMILARITY_SOURCE=delta_initial \
    PREFIX=pfedgraph_final200_select_v1 \
    FORCE=0 \
    bash scripts/run_pfedgraph_core_one.sh
  done
}

run_config mix6  0.4 0.001 "0 1 2 3 4"
run_config mix6  3.2 1     "0 1 2 3 4"

run_config mix10 0   0.1   "0 1 2"
run_config mix10 0.1 0     "0 1 2"

echo
echo "[DONE] pFedGraph-Core final 200-round selection"
