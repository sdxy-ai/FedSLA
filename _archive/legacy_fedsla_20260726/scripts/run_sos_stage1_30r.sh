#!/usr/bin/env bash
set -Eeuo pipefail
GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
SCENARIOS="${SCENARIOS:-sm7 cross10}"
ARMS="${ARMS:-global full client_gate global_sparse sparse_order}"
MASK_FILE="${MASK_FILE:-results/sos_mask_audit_analysis/sos_global_masks.csv}"

mask_for() {
  local scenario="$1"
  python - "${MASK_FILE}" "${scenario}" <<'PY'
import sys
import pandas as pd
path, scenario = sys.argv[1:3]
frame = pd.read_csv(path)
row = frame[frame["scenario"] == scenario]
if row.empty:
    raise SystemExit(f"No global mask for {scenario}")
print(int(row.iloc[0]["global_mask_id"]))
PY
}

run_arm() {
  local scenario="$1" seed="$2" arm="$3"
  local datasets clients global_mask
  case "${scenario}" in
    sm7) datasets="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1"; clients=7 ;;
    cross10) datasets="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1,PROTEINS,DD,ENZYMES"; clients=10 ;;
    *) echo "[FATAL] Unknown scenario ${scenario}" >&2; exit 2 ;;
  esac
  global_mask="$(mask_for "${scenario}")"
  case "${arm}" in
    global)
      GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
      PREFIX="sos_stage1_${scenario}" ALGORITHM=hytg_sp_gin ARM=global \
      SOS_MODE=off SPECTRAL_GAMMA_MAX=0 \
      bash scripts/run_hytg_sp_gin_sos_crossdomain.sh ;;
    full)
      GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
      PREFIX="sos_stage1_${scenario}" ALGORITHM=hytg_sp_gin ARM=full \
      SOS_MODE=off SPECTRAL_GAMMA_MAX=0.2 \
      bash scripts/run_hytg_sp_gin_sos_crossdomain.sh ;;
    client_gate)
      GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
      PREFIX="sos_stage1_${scenario}" ALGORITHM=hytg_sp_gin_sos ARM=client_gate \
      SOS_MODE=select SOS_POLICY=client_gate SOS_AUDIT_START_ROUND=999999 \
      SOS_MASK_PENALTY=0 SPECTRAL_GAMMA_MAX=0.2 \
      bash scripts/run_hytg_sp_gin_sos_crossdomain.sh ;;
    global_sparse)
      GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
      PREFIX="sos_stage1_${scenario}" ALGORITHM=hytg_sp_gin_sos ARM=global_sparse \
      SOS_MODE=select SOS_POLICY=global_sparse SOS_GLOBAL_MASK_ID="${global_mask}" \
      SOS_AUDIT_START_ROUND=999999 SOS_MASK_PENALTY=0 SPECTRAL_GAMMA_MAX=0.2 \
      bash scripts/run_hytg_sp_gin_sos_crossdomain.sh ;;
    sparse_order)
      GPU="${GPU}" SEED="${seed}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
      DATASETS_CSV="${datasets}" CLIENTS="${clients}" \
      PREFIX="sos_stage1_${scenario}" ALGORITHM=hytg_sp_gin_sos ARM=sparse_order \
      SOS_MODE=select SOS_POLICY=client_sparse SOS_AUDIT_START_ROUND=5 SOS_AUDIT_EVERY=5 \
      SOS_MASK_PENALTY="${SOS_MASK_PENALTY:-0.0001}" SOS_CROSSFIT=1 \
      SPECTRAL_GAMMA_MAX=0.2 \
      bash scripts/run_hytg_sp_gin_sos_crossdomain.sh ;;
    *) echo "[FATAL] Unknown arm ${arm}" >&2; exit 2 ;;
  esac
}

for scenario in ${SCENARIOS}; do
  for seed in ${SEEDS}; do
    for arm in ${ARMS}; do
      run_arm "${scenario}" "${seed}" "${arm}"
    done
  done
done
