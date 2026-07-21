#!/usr/bin/env bash
set -Eeuo pipefail

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

PHASE="${PHASE:-check}"
GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
HOLDOUTS="${HOLDOUTS:-BZR NCI1 PROTEINS IMDB-BINARY}"
SEEDS="${SEEDS:-0 1}"
SOURCE_ROUNDS="${SOURCE_ROUNDS:-30}"

fail() {
  echo "[FATAL] $*" >&2
  exit 2
}

preflight() {
  [[ -d openfgl/flcore/hytg_sp_gin ]] || fail "Run from OpenFGL repository root"
  [[ -d openfgl/flcore/hytg_sp_gin_csa ]] || fail "Missing hytg_sp_gin_csa code"
  python scripts/ensure_csa_registration.py

  python -m py_compile \
    openfgl/flcore/hytg_sp_gin_csa/*.py \
    scripts/ensure_csa_registration.py \
    scripts/check_coldstart_bundle.py \
    scripts/analyze_coldstart_headroom.py \
    scripts/analyze_nearest_adapter_transfer.py \
    tests/test_csa_utils.py \
    tests/test_csa_source_contract.py \
    tests/test_csa_analyzers.py

  for script in \
    scripts/run_csa_source.sh \
    scripts/run_csa_target.sh \
    scripts/run_csa_sources.sh \
    scripts/run_coldstart_headroom_audit.sh \
    scripts/run_nearest_adapter_audit.sh \
    scripts/run_coldstart_audit_pipeline.sh
  do
    bash -n "${script}"
  done

  PYTHONPATH="$PWD:${PYTHONPATH:-}" \
    python tests/test_csa_utils.py
  PYTHONPATH="$PWD:${PYTHONPATH:-}" \
    python tests/test_csa_source_contract.py
  PYTHONPATH="$PWD:${PYTHONPATH:-}" \
    python tests/test_csa_analyzers.py

  python - <<'PY'
import inspect
from openfgl.utils import basic_utils

client = inspect.getsource(basic_utils.load_client)
server = inspect.getsource(basic_utils.load_server)
for token in (
    "HyTGSPGINCSASourceClient",
    "HyTGSPGINCSATargetClient",
):
    assert token in client, token
for token in (
    "HyTGSPGINCSASourceServer",
    "HyTGSPGINCSATargetServer",
):
    assert token in server, token
print("[PASS] CSA registration and imports")
PY
}

run_sources() {
  GPU="${GPU}" \
  HOLDOUTS="${HOLDOUTS}" \
  SEEDS="${SEEDS}" \
  ROUNDS="${SOURCE_ROUNDS}" \
  FORCE="${FORCE}" \
  bash scripts/run_csa_sources.sh
}

run_headroom() {
  GPU="${GPU}" \
  HOLDOUTS="${HOLDOUTS}" \
  SEEDS="${SEEDS}" \
  SOURCE_ROUNDS="${SOURCE_ROUNDS}" \
  FORCE="${FORCE}" \
  bash scripts/run_coldstart_headroom_audit.sh

  rm -rf results/csa_headroom_analysis
  python scripts/analyze_coldstart_headroom.py \
    'results/csa_headroom_*' \
    --output-dir results/csa_headroom_analysis
}

headroom_passed() {
  [[ -f results/csa_headroom_analysis/csa_headroom_go_nogo.csv ]] || return 1
  grep -q '^PROCEED_NEAREST_ADAPTER_AUDIT,' \
    results/csa_headroom_analysis/csa_headroom_go_nogo.csv
}

run_transfer() {
  if [[ "${FORCE_TRANSFER:-0}" != "1" ]] && ! headroom_passed; then
    echo "[STOP] Headroom audit did not pass."
    echo "Set FORCE_TRANSFER=1 only for diagnostic execution."
    exit 0
  fi

  GPU="${GPU}" \
  HOLDOUTS="${HOLDOUTS}" \
  SEEDS="${SEEDS}" \
  SOURCE_ROUNDS="${SOURCE_ROUNDS}" \
  SHOTS_LIST="${SHOTS_LIST:-5}" \
  FORCE="${FORCE}" \
  bash scripts/run_nearest_adapter_audit.sh

  rm -rf results/csa_transfer_analysis
  python scripts/analyze_nearest_adapter_transfer.py \
    'results/csa_transfer_*' \
    --output-dir results/csa_transfer_analysis \
    --primary-shots "${PRIMARY_SHOTS:-5}"
}

echo "================================================================"
echo "Cold-start spectral audit pipeline"
echo "phase=${PHASE} gpu=${GPU}"
echo "holdouts=${HOLDOUTS}"
echo "seeds=${SEEDS} source_rounds=${SOURCE_ROUNDS}"
echo "================================================================"

case "${PHASE}" in
  check)
    preflight
    ;;
  source)
    preflight
    run_sources
    ;;
  headroom)
    preflight
    run_headroom
    ;;
  transfer)
    preflight
    run_transfer
    ;;
  auto)
    preflight
    run_sources
    run_headroom
    if headroom_passed; then
      run_transfer
    else
      echo "[STOP] Cold-start headroom is insufficient."
    fi
    ;;
  *)
    fail "Unknown PHASE=${PHASE}"
    ;;
esac

echo "[DONE] phase=${PHASE}"
