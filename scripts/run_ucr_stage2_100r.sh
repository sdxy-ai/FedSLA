#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
FORCE="${FORCE:-0}"

for dataset in ${DATASETS}; do
  for seed in ${SEEDS}; do
    GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
    SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    PREFIX=ucr_stage2_baseline ALGORITHM=hytg_sp_gin \
    UCR_MODE=off \
    bash scripts/run_hytg_sp_gin_ucr.sh

    GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
    SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    PREFIX=ucr_stage2_full ALGORITHM=hytg_sp_gin_ucr \
    UCR_MODE=on UCR_TAG=full UCR_DECISION_RULE=lcb \
    UCR_TEMPORAL_ENABLED=1 \
    bash scripts/run_hytg_sp_gin_ucr.sh
  done
done
