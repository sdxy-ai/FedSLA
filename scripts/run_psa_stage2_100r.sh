#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
FORCE="${FORCE:-0}"
PSA_FINAL_PLACEMENT="${PSA_FINAL_PLACEMENT:-all}"

for DATASET in ${DATASETS}; do
  for SEED in ${SEEDS}; do
    GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
    SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    PREFIX=psa_stage2_readout ALGORITHM=hytg_sp_gin \
    ARM=readout PSA_MODE=off SPECTRAL_GAMMA_MAX=0.2 \
    bash scripts/run_hytg_sp_gin_psa.sh

    GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
    SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    PREFIX=psa_stage2_final ALGORITHM=hytg_sp_gin_psa \
    ARM="${PSA_FINAL_PLACEMENT}" PSA_MODE=on \
    PSA_PLACEMENT="${PSA_FINAL_PLACEMENT}" \
    PSA_ADAPTER_KIND=spectral PSA_ORDER=5 PSA_RANK=2 \
    PSA_MAX_RESIDUAL_RATIO=0.25 SPECTRAL_GAMMA_MAX=0.2 \
    PSA_DIAGNOSTICS=0 \
    bash scripts/run_hytg_sp_gin_psa.sh
  done
done
