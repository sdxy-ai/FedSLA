#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-100}"
FORCE="${FORCE:-0}"
SCENARIOS="${SCENARIOS:-sm7 cross10}"

SM7="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1"
CROSS10="${SM7},PROTEINS,DD,ENZYMES"

for SCENARIO in ${SCENARIOS}; do
  case "${SCENARIO}" in
    sm7)
      DATASETS_CSV="${SM7}"
      CLIENTS=7
      ;;
    cross10)
      DATASETS_CSV="${CROSS10}"
      CLIENTS=10
      ;;
    *)
      echo "[FATAL] Unknown scenario ${SCENARIO}" >&2
      exit 2
      ;;
  esac
  for SEED in ${SEEDS}; do
    GPU="${GPU}" DATASETS_CSV="${DATASETS_CSV}" \
    CLIENTS="${CLIENTS}" SEED="${SEED}" ROUNDS="${ROUNDS}" \
    FORCE="${FORCE}" PREFIX="fcr_stage2_${SCENARIO}_baseline" \
    ALGORITHM=hytg_sp_gin ARM=baseline \
    SPECTRAL_GAMMA_MAX=0.2 \
    bash scripts/run_hytg_sp_gin_crossdomain.sh

    GPU="${GPU}" DATASETS_CSV="${DATASETS_CSV}" \
    CLIENTS="${CLIENTS}" SEED="${SEED}" ROUNDS="${ROUNDS}" \
    FORCE="${FORCE}" PREFIX="fcr_stage2_${SCENARIO}_adaptive" \
    ALGORITHM=hytg_sp_gin_fcr ARM=adaptive \
    FCR_MODE=on FCR_POLICY=adaptive FCR_PRIVATE_SCALE=1.0 \
    SPECTRAL_GAMMA_MAX=0.2 \
    bash scripts/run_hytg_sp_gin_crossdomain.sh
  done
done
