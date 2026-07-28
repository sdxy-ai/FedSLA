#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"; FORCE="${FORCE:-0}"; PREFIX="${PREFIX:-fedsla_twitch_mu_screen_v1}"
for mu in 0.1 1 10; do
 GPU="$GPU" SCENARIO=twitch6 SEED=0 ROUNDS=100 PROX_MU="$mu" ADAPTER_RANK=1 PREFIX="$PREFIX" FORCE="$FORCE" bash scripts/run_fedsla_prox_rank_one.sh
done
echo '[DONE] 3 Twitch6 mu-screen runs'
