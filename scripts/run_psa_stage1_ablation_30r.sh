#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
ARMS="${ARMS:-global readout layer1 layer2 all all_readout mlp_all}"

for DATASET in ${DATASETS}; do
  for SEED in ${SEEDS}; do
    for ARM in ${ARMS}; do
      case "${ARM}" in
        global)
          GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
          SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
          PREFIX=psa_stage1_global ALGORITHM=hytg_sp_gin \
          ARM=global PSA_MODE=off SPECTRAL_GAMMA_MAX=0 \
          bash scripts/run_hytg_sp_gin_psa.sh
          ;;
        readout)
          GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
          SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
          PREFIX=psa_stage1_readout ALGORITHM=hytg_sp_gin \
          ARM=readout PSA_MODE=off SPECTRAL_GAMMA_MAX=0.2 \
          bash scripts/run_hytg_sp_gin_psa.sh
          ;;
        layer1|layer2|all|all_readout)
          GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
          SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
          PREFIX="psa_stage1_${ARM}" ALGORITHM=hytg_sp_gin_psa \
          ARM="${ARM}" PSA_MODE=on PSA_PLACEMENT="${ARM}" \
          PSA_ADAPTER_KIND=spectral PSA_ORDER=5 PSA_RANK=2 \
          PSA_MAX_RESIDUAL_RATIO=0.25 SPECTRAL_GAMMA_MAX=0.2 \
          bash scripts/run_hytg_sp_gin_psa.sh
          ;;
        mlp_all)
          GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
          SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
          PREFIX=psa_stage1_mlp_all ALGORITHM=hytg_sp_gin_psa \
          ARM=mlp_all PSA_MODE=on PSA_PLACEMENT=mlp_all \
          PSA_ADAPTER_KIND=mlp PSA_RANK=1 \
          PSA_MAX_RESIDUAL_RATIO=0.25 SPECTRAL_GAMMA_MAX=0.2 \
          bash scripts/run_hytg_sp_gin_psa.sh
          ;;
        *)
          echo "[FATAL] Unknown arm: ${ARM}" >&2
          exit 2
          ;;
      esac
    done
  done
done
