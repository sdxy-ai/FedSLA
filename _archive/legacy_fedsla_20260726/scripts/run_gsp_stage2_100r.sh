#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
FORCE="${FORCE:-0}"

for DATASET in ${DATASETS}; do
  for SEED in ${SEEDS}; do
    GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
    SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    PREFIX=gsp_stage2_baseline ALGORITHM=hytg_sp_gin \
    GSP_MODE=off GSP_TAG=baseline \
    bash scripts/run_hytg_sp_gin_gsp.sh

    GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
    SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    PREFIX=gsp_stage2_spectral ALGORITHM=hytg_sp_gin_gsp \
    GSP_MODE=on GSP_TAG=spectral GSP_DIAGNOSTICS=0 \
    GSP_NUM_EXPERTS=3 GSP_ROUTER_MODE=spectral \
    GSP_EXPERT_RANK=1 GSP_EXPERT_STRENGTH=0.25 \
    GSP_ROUTER_HIDDEN=16 GSP_TEMPERATURE=0.5 \
    GSP_PROBE_WARMUP=10 GSP_PROBE_EVERY=10 \
    bash scripts/run_hytg_sp_gin_gsp.sh
  done
done
