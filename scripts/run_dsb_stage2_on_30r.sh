#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"

for DATASET in ${DATASETS}; do
  for SEED in ${SEEDS}; do
    # Baseline under the exact same protocol.
    GPU="${GPU}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    SEED="${SEED}" \
    ROUNDS="${ROUNDS}" \
    FORCE="${FORCE}" \
    PREFIX=dsb_stage2_baseline \
    ALGORITHM=hytg_sp_gin \
    DSB_MODE=off \
    bash scripts/run_hytg_sp_gin_dsb.sh

    # Formal DSB: server sends only U_g; V_i remains private.
    GPU="${GPU}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    SEED="${SEED}" \
    ROUNDS="${ROUNDS}" \
    FORCE="${FORCE}" \
    PREFIX=dsb_stage2_on \
    ALGORITHM=hytg_sp_gin_dsb \
    DSB_MODE=on \
    DSB_WARMUP_ROUNDS="${DSB_WARMUP_ROUNDS:-10}" \
    DSB_PROBE_EVERY="${DSB_PROBE_EVERY:-5}" \
    DSB_BLEND_CANDIDATES="${DSB_BLEND_CANDIDATES:-0.25,0.5,0.75,1.0}" \
    DSB_BASIS_EMA="${DSB_BASIS_EMA:-0.9}" \
    DSB_LCB_Z="${DSB_LCB_Z:-1.0}" \
    DSB_GAIN_MARGIN="${DSB_GAIN_MARGIN:-0.0001}" \
    DSB_PAIR_PROBE=0 \
    DSB_UPLOAD_CHANNEL_LOADING_PROBE=0 \
    DSB_DEBUG_SEND_FACTOR_BANK=0 \
    bash scripts/run_hytg_sp_gin_dsb.sh
  done
done
