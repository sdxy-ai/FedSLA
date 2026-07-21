#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"

for DATASET in ${DATASETS}; do
  for SEED in ${SEEDS}; do
    GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
    SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    PREFIX=gsp_stage0_probe ALGORITHM=hytg_sp_gin_gsp \
    GSP_MODE=probe GSP_TAG=probe GSP_DIAGNOSTICS=1 \
    GSP_PROBE_WARMUP=10 GSP_PROBE_EVERY=5 \
    GSP_PROBE_GAMMA_MAX=0.2 \
    GSP_PROBE_GAMMA_CANDIDATES="0,0.25,0.5,1.0" \
    bash scripts/run_hytg_sp_gin_gsp.sh
  done
done
