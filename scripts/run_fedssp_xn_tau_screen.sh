#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedssp_xn_tau_screen_v1}"
ROUNDS="${ROUNDS:-100}"
EIGEN_RANK="${EIGEN_RANK:-64}"
EDGE_CHUNK_SIZE="${EDGE_CHUNK_SIZE:-65536}"

# tau=100 is reused from the already completed fidelity-v2 200-round runs.
# Only four new 100-round runs are needed: two scenarios x tau in {1, 10}.
for scenario in mix6 mix10; do
  for tau in 1 10; do
    env \
      GPU="${GPU}" \
      FORCE="${FORCE}" \
      PREFIX="${PREFIX}" \
      SCENARIO="${scenario}" \
      TAU_WEIGHT="${tau}" \
      SEED=0 \
      ROUNDS="${ROUNDS}" \
      EIGEN_RANK="${EIGEN_RANK}" \
      EDGE_CHUNK_SIZE="${EDGE_CHUNK_SIZE}" \
      SPECTRUM_MODE=balanced \
      GAIN_ACTIVATION=none \
      bash scripts/run_fedssp_xn_tau_screen_one.sh
  done
done
