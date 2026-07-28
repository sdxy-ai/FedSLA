#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:?Set SCENARIO=mix6 or mix10}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-200}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedssp_xn_final200_v1}"
EIGEN_RANK="${EIGEN_RANK:-64}"
EDGE_CHUNK_SIZE="${EDGE_CHUNK_SIZE:-65536}"
SPECTRUM_MODE="${SPECTRUM_MODE:-balanced}"
GAIN_ACTIVATION="${GAIN_ACTIVATION:-none}"

EXP_NAME="${PREFIX}_${SCENARIO}_q${EIGEN_RANK}_${SPECTRUM_MODE}_${GAIN_ACTIVATION}_${ROUNDS}r_seed_${SEED}"

python scripts/run_fedssp_xn.py \
  --exp-name "${EXP_NAME}" \
  --scenario "${SCENARIO}" \
  --seed "${SEED}" \
  --rounds "${ROUNDS}" \
  --use-cuda 1 \
  --gpu "${GPU}" \
  --force "${FORCE}" \
  --hidden-dim 64 \
  --num-layers 2 \
  --heads 4 \
  --dropout 0.5 \
  --eigen-rank "${EIGEN_RANK}" \
  --edge-chunk-size "${EDGE_CHUNK_SIZE}" \
  --spectrum-mode "${SPECTRUM_MODE}" \
  --gain-activation "${GAIN_ACTIVATION}" \
  --local-epochs 5 \
  --local-lr 0.001 \
  --weight-decay 0.0005 \
  --tau-weight 100 \
  --momentum 0.5
