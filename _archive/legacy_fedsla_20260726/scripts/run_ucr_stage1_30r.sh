#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
ARMS="${ARMS:-naive lcb full}"

for dataset in ${DATASETS}; do
  for seed in ${SEEDS}; do
    for arm in ${ARMS}; do
      case "${arm}" in
        naive)
          rule=naive
          temporal=0
          ;;
        lcb)
          rule=lcb
          temporal=0
          ;;
        full)
          rule=lcb
          temporal=1
          ;;
        *)
          echo "[FATAL] Unknown ARM=${arm}" >&2
          exit 2
          ;;
      esac
      GPU="${GPU}" \
      DATASET="${dataset}" \
      CLIENTS="${CLIENTS}" \
      SEED="${seed}" \
      ROUNDS="${ROUNDS}" \
      FORCE="${FORCE}" \
      PREFIX="ucr_stage1_${arm}" \
      ALGORITHM=hytg_sp_gin_ucr \
      UCR_MODE=on \
      UCR_TAG="${arm}" \
      UCR_DECISION_RULE="${rule}" \
      UCR_TEMPORAL_ENABLED="${temporal}" \
      bash scripts/run_hytg_sp_gin_ucr.sh
    done
  done
done
