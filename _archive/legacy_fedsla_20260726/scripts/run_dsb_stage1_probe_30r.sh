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
    PREFIX=dsb_stage1_probe \
    ALGORITHM=hytg_sp_gin_dsb \
    DSB_MODE=probe \
    DSB_WARMUP_ROUNDS="${DSB_WARMUP_ROUNDS:-10}" \
    DSB_PROBE_EVERY="${DSB_PROBE_EVERY:-5}" \
    DSB_DIAGNOSTIC_GAMMA="${DSB_DIAGNOSTIC_GAMMA:-0.20}" \
    DSB_BASIS_EMA="${DSB_BASIS_EMA:-0.9}" \
    DSB_LCB_Z="${DSB_LCB_Z:-1.0}" \
    DSB_GAIN_MARGIN="${DSB_GAIN_MARGIN:-0.0001}" \
    DSB_PAIR_PROBE=1 \
    DSB_PAIR_PROBE_MAX_SOURCES="${DSB_PAIR_PROBE_MAX_SOURCES:-0}" \
    DSB_UPLOAD_CHANNEL_LOADING_PROBE=1 \
    DSB_DEBUG_SEND_FACTOR_BANK=1 \
    bash scripts/run_hytg_sp_gin_dsb.sh
  done
done
