#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"; FORCE="${FORCE:-0}"; PREFIX="${PREFIX:-fedsla_twitch_final200_v1}"; TWITCH_MU="${TWITCH_MU:?Set TWITCH_MU from screen analysis}"
for seed in 0 1 2; do
 GPU="$GPU" SCENARIO=twitch6 SEED="$seed" ROUNDS=200 PROX_MU="$TWITCH_MU" ADAPTER_RANK=1 PREFIX="$PREFIX" FORCE="$FORCE" bash scripts/run_fedsla_prox_rank_one.sh
done
echo '[DONE] 3 Twitch6 final runs'
