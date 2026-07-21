#!/usr/bin/env bash
set -Eeuo pipefail

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

PHASE="${PHASE:-audit}"
GPU="${GPU:-0}"
FORCE="${FORCE:-0}"

preflight() {
  for path in \
    openfgl/flcore/hytg_sp_gin_fca/client.py \
    openfgl/flcore/hytg_sp_gin_fca/server.py \
    openfgl/flcore/hytg_sp_gin_fcr/model.py \
    openfgl/flcore/hytg_sp_gin_fcr/client.py \
    openfgl/flcore/hytg_sp_gin_fcr/server.py
  do
    [[ -f "${path}" ]] || {
      echo "[FATAL] Missing ${path}" >&2
      exit 2
    }
  done

  python scripts/ensure_fcr_registration.py

  python -m py_compile \
    openfgl/flcore/hytg_sp_gin_fca/*.py \
    openfgl/flcore/hytg_sp_gin_fcr/*.py \
    scripts/ensure_fcr_registration.py \
    scripts/analyze_frequency_conflict.py \
    scripts/analyze_fcr_results.py

  for script in \
    scripts/run_hytg_sp_gin_crossdomain.sh \
    scripts/run_frequency_conflict_audit.sh \
    scripts/run_fcr_stage1_30r.sh \
    scripts/run_fcr_stage2_100r.sh
  do
    bash -n "${script}"
  done

  PYTHONPATH="$PWD:${PYTHONPATH:-}" \
    python tests/test_fcr_utils.py

  python - <<'PY'
from openfgl.flcore.hytg_sp_gin_fca.client import HyTGSPGINFCAClient
from openfgl.flcore.hytg_sp_gin_fca.server import HyTGSPGINFCAServer
from openfgl.flcore.hytg_sp_gin_fcr.client import HyTGSPGINFCRClient
from openfgl.flcore.hytg_sp_gin_fcr.server import HyTGSPGINFCRServer
print("[PASS] FCA/FCR imports")
PY
}

run_audit() {
  GPU="${GPU}" FORCE="${FORCE}" \
    bash scripts/run_frequency_conflict_audit.sh

  rm -rf results/fca_analysis
  python scripts/analyze_frequency_conflict.py \
    'results/fca_*' \
    --output-dir results/fca_analysis
  column -s, -t results/fca_analysis/fca_go_nogo.csv
}

run_stage1() {
  decision="$(
    python - <<'PY'
import pandas as pd
print(pd.read_csv("results/fca_analysis/fca_go_nogo.csv").iloc[0]["decision"])
PY
  )"
  if [[ "${decision}" != "PROCEED_FCR_IMPLEMENTATION" ]]; then
    echo "[STOP] FCA decision=${decision}"
    exit 0
  fi

  GPU="${GPU}" FORCE="${FORCE}" \
    bash scripts/run_fcr_stage1_30r.sh

  rm -rf results/fcr_stage1_analysis
  python scripts/analyze_fcr_results.py \
    'results/fcr_stage1_*' \
    --output-dir results/fcr_stage1_analysis
  column -s, -t results/fcr_stage1_analysis/fcr_go_nogo.csv
}

run_stage2() {
  decision="$(
    python - <<'PY'
import pandas as pd
print(pd.read_csv("results/fcr_stage1_analysis/fcr_go_nogo.csv").iloc[0]["decision"])
PY
  )"
  if [[ "${decision}" != "PROCEED_FCR_TO_100R" ]]; then
    echo "[STOP] Stage1 decision=${decision}"
    exit 0
  fi

  GPU="${GPU}" FORCE="${FORCE}" \
    bash scripts/run_fcr_stage2_100r.sh

  rm -rf results/fcr_stage2_analysis
  python scripts/analyze_fcr_results.py \
    'results/fcr_stage2_*' \
    --output-dir results/fcr_stage2_analysis
}

preflight

case "${PHASE}" in
  check) ;;
  audit) run_audit ;;
  stage1) run_stage1 ;;
  stage2) run_stage2 ;;
  auto)
    run_audit
    run_stage1
    run_stage2
    ;;
  *)
    echo "[FATAL] PHASE must be check, audit, stage1, stage2, auto" >&2
    exit 2
    ;;
esac
