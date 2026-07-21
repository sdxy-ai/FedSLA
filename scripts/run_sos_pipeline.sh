#!/usr/bin/env bash
set -Eeuo pipefail
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
PHASE="${PHASE:-audit}"
GPU="${GPU:-0}"
FORCE="${FORCE:-0}"

preflight() {
  for path in \
    openfgl/flcore/hytg_sp_gin_sos/model.py \
    openfgl/flcore/hytg_sp_gin_sos/client.py \
    openfgl/flcore/hytg_sp_gin_sos/server.py \
    scripts/analyze_sos_mask_audit.py \
    scripts/analyze_sos_results.py
  do
    [[ -f "${path}" ]] || { echo "[FATAL] Missing ${path}" >&2; exit 2; }
  done
  python scripts/ensure_sos_registration.py
  python -m py_compile \
    openfgl/flcore/hytg_sp_gin_sos/*.py \
    scripts/ensure_sos_registration.py \
    scripts/analyze_sos_mask_audit.py \
    scripts/analyze_sos_results.py
  for script in \
    scripts/run_hytg_sp_gin_sos_crossdomain.sh \
    scripts/run_sos_identity_smoke.sh \
    scripts/run_sos_mechanism_smoke.sh \
    scripts/run_sos_mask_audit.sh \
    scripts/run_sos_stage1_30r.sh \
    scripts/run_sos_stage2_100r.sh
  do
    bash -n "${script}"
  done
  PYTHONPATH="$PWD:${PYTHONPATH:-}" python tests/test_sos_utils.py
  python - <<'PY'
from openfgl.flcore.hytg_sp_gin_sos.client import HyTGSPGINSOSClient
from openfgl.flcore.hytg_sp_gin_sos.server import HyTGSPGINSOSServer
from openfgl.flcore.hytg_sp_gin_sos.model import GraphSparseOrderSpectralGIN
print("[PASS] SOS imports")
PY
}

smoke() {
  GPU="${GPU}" FORCE=1 bash scripts/run_sos_identity_smoke.sh
  GPU="${GPU}" FORCE=1 bash scripts/run_sos_mechanism_smoke.sh
}

run_audit() {
  GPU="${GPU}" FORCE="${FORCE}" bash scripts/run_sos_mask_audit.sh
  rm -rf results/sos_mask_audit_analysis
  python scripts/analyze_sos_mask_audit.py \
    'results/sos_audit_*' \
    --output-dir results/sos_mask_audit_analysis
  column -s, -t results/sos_mask_audit_analysis/sos_mask_audit_go_nogo.csv
}

run_stage1() {
  decision="$(python - <<'PY'
import pandas as pd
print(pd.read_csv("results/sos_mask_audit_analysis/sos_mask_audit_go_nogo.csv").iloc[0]["decision"])
PY
)"
  if [[ "${decision}" != "PROCEED_SOS_STAGE1" ]]; then
    echo "[STOP] SOS audit decision=${decision}"
    exit 0
  fi
  GPU="${GPU}" FORCE="${FORCE}" bash scripts/run_sos_stage1_30r.sh
  rm -rf results/sos_stage1_analysis
  python scripts/analyze_sos_results.py \
    'results/sos_stage1_*' \
    --output-dir results/sos_stage1_analysis \
    --stage stage1
  column -s, -t results/sos_stage1_analysis/sos_go_nogo.csv
}

run_stage2() {
  decision="$(python - <<'PY'
import pandas as pd
print(pd.read_csv("results/sos_stage1_analysis/sos_go_nogo.csv").iloc[0]["decision"])
PY
)"
  if [[ "${decision}" != "PROCEED_SOS_TO_100R" ]]; then
    echo "[STOP] Stage1 decision=${decision}"
    exit 0
  fi
  GPU="${GPU}" FORCE="${FORCE}" bash scripts/run_sos_stage2_100r.sh
  rm -rf results/sos_stage2_analysis
  python scripts/analyze_sos_results.py \
    'results/sos_stage2_*' \
    --output-dir results/sos_stage2_analysis \
    --stage stage2
}

preflight
case "${PHASE}" in
  check) ;;
  smoke) smoke ;;
  audit) run_audit ;;
  stage1) run_stage1 ;;
  stage2) run_stage2 ;;
  auto) smoke; run_audit; run_stage1; run_stage2 ;;
  *) echo "[FATAL] PHASE must be check, smoke, audit, stage1, stage2, auto" >&2; exit 2 ;;
esac
