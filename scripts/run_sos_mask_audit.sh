#!/usr/bin/env bash
set -Eeuo pipefail
GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
SCENARIOS="${SCENARIOS:-sm7 cross10}"

run_scenario() {
  local scenario="$1" seed="$2"
  local datasets clients
  case "${scenario}" in
    sm7)
      datasets="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1"; clients=7 ;;
    cross10)
      datasets="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1,PROTEINS,DD,ENZYMES"; clients=10 ;;
    *) echo "[FATAL] Unknown scenario ${scenario}" >&2; exit 2 ;;
  esac
  GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
  DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
  PREFIX="sos_audit_${scenario}" ALGORITHM=hytg_sp_gin_sos ARM=mask16 \
  SOS_MODE=audit SOS_POLICY=full SOS_CROSSFIT=1 \
  SOS_AUDIT_START_ROUND="${SOS_AUDIT_START_ROUND:-5}" \
  SOS_AUDIT_EVERY="${SOS_AUDIT_EVERY:-5}" \
  SOS_MASK_PENALTY="${SOS_MASK_PENALTY:-0.0001}" \
  SOS_PRACTICAL_EPSILON="${SOS_PRACTICAL_EPSILON:-0.0001}" \
  SPECTRAL_GAMMA_MAX="${SPECTRAL_GAMMA_MAX:-0.2}" \
  bash scripts/run_hytg_sp_gin_sos_crossdomain.sh
}

for scenario in ${SCENARIOS}; do
  for seed in ${SEEDS}; do
    run_scenario "${scenario}" "${seed}"
  done
done
