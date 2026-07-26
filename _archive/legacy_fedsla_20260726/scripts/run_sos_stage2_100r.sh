#!/usr/bin/env bash
set -Eeuo pipefail
GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-100}"
FORCE="${FORCE:-0}"
SCENARIOS="${SCENARIOS:-sm7 cross10}"
for scenario in ${SCENARIOS}; do
  case "${scenario}" in
    sm7) datasets="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1"; clients=7 ;;
    cross10) datasets="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1,PROTEINS,DD,ENZYMES"; clients=10 ;;
    *) echo "[FATAL] Unknown scenario ${scenario}" >&2; exit 2 ;;
  esac
  for seed in ${SEEDS}; do
    GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
    PREFIX="sos_stage2_${scenario}" ALGORITHM=hytg_sp_gin ARM=full \
    SOS_MODE=off SPECTRAL_GAMMA_MAX=0.2 \
    bash scripts/run_hytg_sp_gin_sos_crossdomain.sh

    GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
    DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
    PREFIX="sos_stage2_${scenario}" ALGORITHM=hytg_sp_gin_sos ARM=sparse_order \
    SOS_MODE=select SOS_POLICY=client_sparse SOS_AUDIT_START_ROUND=10 SOS_AUDIT_EVERY=10 \
    SOS_MASK_PENALTY="${SOS_MASK_PENALTY:-0.0001}" SOS_CROSSFIT=1 \
    SPECTRAL_GAMMA_MAX=0.2 \
    bash scripts/run_hytg_sp_gin_sos_crossdomain.sh
  done
done
