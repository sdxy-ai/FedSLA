#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1}"
SOURCE_ROUNDS="${SOURCE_ROUNDS:-30}"
FORCE="${FORCE:-0}"
HOLDOUTS="${HOLDOUTS:-BZR NCI1 PROTEINS IMDB-BINARY}"
ARMS="${ARMS:-global_head oracle_adapter}"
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
    for ARM in ${ARMS}; do
      case "${ARM}" in
        global_head)
          ADAPTER_EPOCHS=0
          ;;
        oracle_adapter)
          ADAPTER_EPOCHS="${HEADROOM_ADAPTER_EPOCHS:-30}"
          ;;
        *)
          echo "[FATAL] Unknown headroom arm ${ARM}" >&2
          exit 3
          ;;
      esac
      GPU="${GPU}" \
      HOLDOUT="${HOLDOUT}" \
      BUNDLE="${BUNDLE}" \
      ARM="${ARM}" \
      SHOTS=all \
      SEED="${SEED}" \
      FORCE="${FORCE}" \
      PREFIX=csa_headroom \
      CSA_BASE_EPOCHS="${HEADROOM_BASE_EPOCHS:-30}" \
      CSA_ADAPTER_EPOCHS="${ADAPTER_EPOCHS}" \
      CSA_USE_VAL_GAMMA=1 \
      CSA_TRAIN_HEAD_DURING_ADAPTER="${HEADROOM_TRAIN_HEAD_DURING_ADAPTER:-0}" \
      bash scripts/run_csa_target.sh
    done
  done
done
