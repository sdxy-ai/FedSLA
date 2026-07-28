#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"; SCENARIO="${SCENARIO:?}"; SEED="${SEED:-0}"; ROUNDS="${ROUNDS:-200}"; PROX_MU="${PROX_MU:?}"; ADAPTER_RANK="${ADAPTER_RANK:?}"
PREFIX="${PREFIX:-fedsla_prox_rank_v1}"; FORCE="${FORCE:-0}"
tag(){ printf '%s' "$1"|sed 's/-/m/g;s/\./p/g'; }
EXP="${PREFIX}_${SCENARIO}_rank${ADAPTER_RANK}_mu$(tag "$PROX_MU")_${ROUNDS}r_seed_${SEED}"
python scripts/run_fedsla_prox_rank.py --exp-name "$EXP" --result-root ./results --data-root ./data/fedsla_xn \
 --scenario "$SCENARIO" --seed "$SEED" --rounds "$ROUNDS" --use-cuda 1 --gpu "$GPU" --force "$FORCE" \
 --hidden-dim 64 --num-layers 2 --order-count 5 --dropout .5 --local-epochs 5 --local-lr .01 --weight-decay .0005 \
 --adapter-rank "$ADAPTER_RANK" --adapter-epochs 2 --adapter-lr .01 --adapter-weight-decay .0001 --adapter-train-gamma 1 --prox-mu "$PROX_MU"
