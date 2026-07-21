#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1}"
SOURCE_ROUNDS="${SOURCE_ROUNDS:-30}"
FORCE="${FORCE:-0}"
HOLDOUTS="${HOLDOUTS:-BZR NCI1 PROTEINS IMDB-BINARY}"
SHOTS_LIST="${SHOTS_LIST:-5}"
ARMS="${ARMS:-zero_adapter random_adapter average_adapter nearest_adapter oracle_source}"
RESULT_ROOT="${RESULT_ROOT:-./results}"

bundle_path() {
  local holdout="$1"
  local seed="$2"
  local safe
  safe="$(printf '%s' "${holdout}" | tr '[:upper:]' '[:lower:]' | tr '_' '-')"
  printf '%s/csa_source_holdout_%s_%sr_seed_%s/coldstart_source_bundle.pt' \
    "${RESULT_ROOT}" "${safe}" "${SOURCE_ROUNDS}" "${seed}"
}

for HOLDOUT in ${HOLDOUTS}; do
  for SEED in ${SEEDS}; do
    BUNDLE="$(bundle_path "${HOLDOUT}" "${SEED}")"
    [[ -f "${BUNDLE}" ]] || {
      echo "[FATAL] Missing source bundle: ${BUNDLE}" >&2
      exit 2
    }
    for SHOTS in ${SHOTS_LIST}; do
      for ARM in ${ARMS}; do
        GPU="${GPU}" \
        HOLDOUT="${HOLDOUT}" \
        BUNDLE="${BUNDLE}" \
        ARM="${ARM}" \
        SHOTS="${SHOTS}" \
        SEED="${SEED}" \
        FORCE="${FORCE}" \
        PREFIX=csa_transfer \
        CSA_BASE_EPOCHS="${TRANSFER_BASE_EPOCHS:-30}" \
        CSA_ADAPTER_EPOCHS="${TRANSFER_ADAPTER_EPOCHS:-5}" \
        CSA_USE_VAL_GAMMA=0 \
        CSA_FIXED_GAMMA="${TRANSFER_GAMMA:-0.2}" \
        CSA_TRAIN_HEAD_DURING_ADAPTER="${TRANSFER_TRAIN_HEAD_DURING_ADAPTER:-0}" \
        bash scripts/run_csa_target.sh
      done
    done
  done
done
