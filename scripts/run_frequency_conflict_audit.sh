#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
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
    GPU="${GPU}" \
    DATASETS_CSV="${DATASETS_CSV}" \
    CLIENTS="${CLIENTS}" \
    SEED="${SEED}" \
    ROUNDS="${ROUNDS}" \
    FORCE="${FORCE}" \
    PREFIX="fca_${SCENARIO}" \
    ALGORITHM=hytg_sp_gin_fca \
    ARM=audit \
    FCA_MODE=on \
    FCA_START_ROUND="${FCA_START_ROUND:-5}" \
    FCA_EVERY="${FCA_EVERY:-5}" \
    FCA_DIAGNOSTIC_GAMMA="${FCA_DIAGNOSTIC_GAMMA:-0.2}" \
    SPECTRAL_GAMMA_MAX=0.2 \
    bash scripts/run_hytg_sp_gin_crossdomain.sh
  done
done
