#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
PREFIX="${PREFIX:-fedssp_xn_final200_v1}"
EIGEN_RANK="${EIGEN_RANK:-64}"
EDGE_CHUNK_SIZE="${EDGE_CHUNK_SIZE:-65536}"
SPECTRUM_MODE="${SPECTRUM_MODE:-balanced}"
GAIN_ACTIVATION="${GAIN_ACTIVATION:-none}"

run_one() {
  local scenario="$1"
  local seed="$2"
  echo "=== FedSSP-XN scenario=${scenario} seed=${seed} ==="
  env \
    GPU="${GPU}" \
    FORCE="${FORCE}" \
    PREFIX="${PREFIX}" \
    EIGEN_RANK="${EIGEN_RANK}" \
    EDGE_CHUNK_SIZE="${EDGE_CHUNK_SIZE}" \
    SPECTRUM_MODE="${SPECTRUM_MODE}" \
    GAIN_ACTIVATION="${GAIN_ACTIVATION}" \
    SCENARIO="${scenario}" \
    SEED="${seed}" \
    ROUNDS=200 \
    bash scripts/run_fedssp_xn_one.sh
}

for seed in 0 1 2 3 4; do
  run_one mix6 "${seed}"
done
for seed in 0 1 2; do
  run_one mix10 "${seed}"
done

echo "[FEDSSP-XN FINAL200 MATRIX DONE]"
