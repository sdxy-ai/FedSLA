#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:?Set SCENARIO=mix6 or mix10}"
TAU_WEIGHT="${TAU_WEIGHT:?Set TAU_WEIGHT, e.g. 1 or 10}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-100}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedssp_xn_tau_screen_v1}"
EIGEN_RANK="${EIGEN_RANK:-64}"
EDGE_CHUNK_SIZE="${EDGE_CHUNK_SIZE:-65536}"
SPECTRUM_MODE="${SPECTRUM_MODE:-balanced}"
GAIN_ACTIVATION="${GAIN_ACTIVATION:-none}"

TAU_TAG="$(python - "${TAU_WEIGHT}" <<'PY'
import sys
x = float(sys.argv[1])
if x.is_integer():
    print(str(int(x)))
else:
    print((f"{x:g}").replace("-", "m").replace(".", "p"))
PY
)"

EXP_NAME="${PREFIX}_${SCENARIO}_tau${TAU_TAG}_q${EIGEN_RANK}_${SPECTRUM_MODE}_${GAIN_ACTIVATION}_${ROUNDS}r_seed_${SEED}"

echo "[FedSSP-XN tau screen] scenario=${SCENARIO} tau=${TAU_WEIGHT} seed=${SEED} rounds=${ROUNDS}"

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
  --tau-weight "${TAU_WEIGHT}" \
  --momentum 0.5
