#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"; FORCE="${FORCE:-0}"; PREFIX="${PREFIX:-fedsla_rank_ablation200_v1}"
for scenario in mix6 mix10; do
  if [[ "$scenario" == mix6 ]]; then mu=10; else mu=0.1; fi
  for rank in 2 4; do
    for seed in 0 1 2; do
      GPU="$GPU" SCENARIO="$scenario" SEED="$seed" ROUNDS=200 PROX_MU="$mu" ADAPTER_RANK="$rank" PREFIX="$PREFIX" FORCE="$FORCE" \
        bash scripts/run_fedsla_prox_rank_one.sh
    done
  done
done
echo '[DONE] 12 rank-ablation runs'
