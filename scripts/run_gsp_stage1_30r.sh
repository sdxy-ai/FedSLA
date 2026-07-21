#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
ARMS="${ARMS:-baseline m1 uniform structure spectral}"

run_arm() {
  local arm="$1"
  local dataset="$2"
  local seed="$3"

  case "${arm}" in
    baseline)
      GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
      SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      PREFIX=gsp_stage1_baseline ALGORITHM=hytg_sp_gin \
      GSP_MODE=off GSP_TAG=baseline \
      bash scripts/run_hytg_sp_gin_gsp.sh
      ;;
    m1)
      GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
      SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      PREFIX=gsp_stage1_m1 ALGORITHM=hytg_sp_gin_gsp \
      GSP_MODE=on GSP_TAG=m1 GSP_DIAGNOSTICS=1 \
      GSP_NUM_EXPERTS=1 GSP_ROUTER_MODE=uniform \
      GSP_EXPERT_RANK=1 GSP_EXPERT_STRENGTH=0.25 \
      bash scripts/run_hytg_sp_gin_gsp.sh
      ;;
    uniform|structure|spectral)
      GPU="${GPU}" DATASET="${dataset}" CLIENTS="${CLIENTS}" \
      SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      PREFIX="gsp_stage1_${arm}" ALGORITHM=hytg_sp_gin_gsp \
      GSP_MODE=on GSP_TAG="${arm}" GSP_DIAGNOSTICS=1 \
      GSP_NUM_EXPERTS=3 GSP_ROUTER_MODE="${arm}" \
      GSP_EXPERT_RANK=1 GSP_EXPERT_STRENGTH=0.25 \
      GSP_ROUTER_HIDDEN=16 GSP_TEMPERATURE=0.5 \
      GSP_PROBE_WARMUP=10 GSP_PROBE_EVERY=5 \
      bash scripts/run_hytg_sp_gin_gsp.sh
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
