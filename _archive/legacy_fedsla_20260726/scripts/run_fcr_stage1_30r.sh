#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
SCENARIOS="${SCENARIOS:-sm7 cross10}"
ARMS="${ARMS:-baseline uniform adaptive no_private}"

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
    for ARM in ${ARMS}; do
      case "${ARM}" in
        baseline)
          GPU="${GPU}" DATASETS_CSV="${DATASETS_CSV}" \
          CLIENTS="${CLIENTS}" SEED="${SEED}" ROUNDS="${ROUNDS}" \
          FORCE="${FORCE}" PREFIX="fcr_stage1_${SCENARIO}_baseline" \
          ALGORITHM=hytg_sp_gin ARM=baseline \
          SPECTRAL_GAMMA_MAX=0.2 \
          bash scripts/run_hytg_sp_gin_crossdomain.sh
          ;;
        uniform|adaptive)
          GPU="${GPU}" DATASETS_CSV="${DATASETS_CSV}" \
          CLIENTS="${CLIENTS}" SEED="${SEED}" ROUNDS="${ROUNDS}" \
          FORCE="${FORCE}" PREFIX="fcr_stage1_${SCENARIO}_${ARM}" \
          ALGORITHM=hytg_sp_gin_fcr ARM="${ARM}" \
          FCR_MODE=on FCR_POLICY="${ARM}" FCR_PRIVATE_SCALE=1.0 \
          SPECTRAL_GAMMA_MAX=0.2 \
          bash scripts/run_hytg_sp_gin_crossdomain.sh
          ;;
        no_private)
          GPU="${GPU}" DATASETS_CSV="${DATASETS_CSV}" \
          CLIENTS="${CLIENTS}" SEED="${SEED}" ROUNDS="${ROUNDS}" \
          FORCE="${FORCE}" PREFIX="fcr_stage1_${SCENARIO}_no_private" \
          ALGORITHM=hytg_sp_gin_fcr ARM=no_private \
          FCR_MODE=on FCR_POLICY=adaptive FCR_PRIVATE_SCALE=0.0 \
          SPECTRAL_GAMMA_MAX=0.2 \
          bash scripts/run_hytg_sp_gin_crossdomain.sh
          ;;
        *)
          echo "[FATAL] Unknown arm ${ARM}" >&2
          exit 2
          ;;
      esac
    done
  done
done
