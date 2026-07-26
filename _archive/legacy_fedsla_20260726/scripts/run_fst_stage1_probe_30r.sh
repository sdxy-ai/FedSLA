#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"

for DATASET in ${DATASETS}; do
  for SEED in ${SEEDS}; do
    GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" SEED="${SEED}" \
    ROUNDS="${ROUNDS}" FORCE="${FORCE}" PREFIX="fst_stage1_probe" \
    FST_MODE=probe FST_WARMUP_ROUNDS=10 FST_PROBE_EVERY=5 \
    FST_PAIR_PROBE=1 FST_DEBUG_SEND_ALL_PROFILES=1 \
    FST_TOPK=3 FST_TEMPERATURE=0.5 FST_ROUTE_EMA=0.9 \
    FST_MAX_STRENGTH=0.10 FST_LCB_Z=1.0 FST_GAIN_MARGIN=0.001 \
    bash scripts/run_hytg_sp_gin_fst.sh
  done
done
