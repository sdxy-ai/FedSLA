#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:?SCENARIO is required}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-30}"
PROX_MU="${PROX_MU:?PROX_MU is required}"
PREFIX="${PREFIX:-fedsla_prox_v1}"
FORCE="${FORCE:-0}"

tag() { printf '%s' "$1" | sed 's/-/m/g; s/\./p/g'; }
MU_TAG="$(tag "${PROX_MU}")"
EXP_NAME="${PREFIX}_${SCENARIO}_mu${MU_TAG}_${ROUNDS}r_seed_${SEED}"

python scripts/run_fedsla_prox.py \
  --exp-name "${EXP_NAME}" \
  --result-root ./results \
  --data-root ./data/fedsla_xn \
  --scenario "${SCENARIO}" \
  --seed "${SEED}" \
  --rounds "${ROUNDS}" \
  --use-cuda 1 \
  --gpu "${GPU}" \
  --force "${FORCE}" \
  --hidden-dim 64 \
  --num-layers 2 \
  --order-count 5 \
  --dropout 0.5 \
  --local-epochs 5 \
  --local-lr 0.01 \
  --weight-decay 0.0005 \
  --adapter-rank 1 \
  --adapter-epochs 2 \
  --adapter-lr 0.01 \
  --adapter-weight-decay 0.0001 \
  --adapter-train-gamma 1 \
  --prox-mu "${PROX_MU}"
