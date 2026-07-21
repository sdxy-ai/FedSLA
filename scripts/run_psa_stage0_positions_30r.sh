#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS DD}"
SEEDS="${SEEDS:-0 1}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
ARMS="${ARMS:-global readout layer1 layer2 all}"

run_arm() {
  local arm="$1"
  local dataset="$2"
  local seed="$3"

  case "${arm}" in
    global)
      GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
      SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      PREFIX=psa_stage0_global ALGORITHM=hytg_sp_gin \
      ARM=global PSA_MODE=off SPECTRAL_GAMMA_MAX=0 \
      bash scripts/run_hytg_sp_gin_psa.sh
      ;;
    readout)
      GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
      SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      PREFIX=psa_stage0_readout ALGORITHM=hytg_sp_gin \
      ARM=readout PSA_MODE=off SPECTRAL_GAMMA_MAX=0.2 \
      bash scripts/run_hytg_sp_gin_psa.sh
      ;;
    layer1|layer2|all)
      GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
      SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      PREFIX="psa_stage0_${arm}" ALGORITHM=hytg_sp_gin_psa \
      ARM="${arm}" PSA_MODE=on PSA_PLACEMENT="${arm}" \
      PSA_ADAPTER_KIND=spectral PSA_ORDER=5 PSA_RANK=2 \
      PSA_MAX_RESIDUAL_RATIO=0.25 SPECTRAL_GAMMA_MAX=0.2 \
      PSA_DIAGNOSTIC_START=10 PSA_DIAGNOSTIC_EVERY=5 \
      bash scripts/run_hytg_sp_gin_psa.sh
      ;;
    *)
      echo "[FATAL] Unknown arm: ${arm}" >&2
      exit 2
      ;;
  esac
}

for DATASET in ${DATASETS}; do
  for SEED in ${SEEDS}; do
    for ARM in ${ARMS}; do
      run_arm "${ARM}" "${DATASET}" "${SEED}"
    done
  done
done
