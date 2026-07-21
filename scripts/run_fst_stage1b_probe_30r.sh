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
    GPU="${GPU}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    SEED="${SEED}" \
    ROUNDS="${ROUNDS}" \
    FORCE="${FORCE}" \
    PREFIX=fst_stage1b_probe \
    FST_MODE=probe \
    FST_WARMUP_ROUNDS=10 \
    FST_PROBE_EVERY=5 \
    FST_PAIR_PROBE=1 \
    FST_PAIR_PROBE_MAX_SOURCES=0 \
    FST_DIAGNOSTIC_GAMMA=0.20 \
    FST_PROBE_STRENGTH=1.0 \
    FST_PROBE_MIN_POINT_SCALE=0.50 \
    FST_PROBE_MAX_POINT_SCALE=2.00 \
    FST_MAX_STRENGTH=0.10 \
    FST_MIN_POINT_SCALE=0.75 \
    FST_MAX_POINT_SCALE=1.25 \
    FST_TOPK=3 \
    FST_TEMPERATURE=0.5 \
    FST_ROUTE_EMA=0.9 \
    FST_LCB_Z=1.0 \
    FST_GAIN_MARGIN=0.001 \
    bash scripts/run_hytg_sp_gin_fst.sh
  done
done
