#!/usr/bin/env bash
set -euo pipefail

PHASE="${PHASE:-check}"
GPU="${GPU:-0}"

case "${PHASE}" in
    check)
        python scripts/ensure_sra_registration.py

        PYTHONPATH="$PWD:${PYTHONPATH:-}" \
        python - <<'PY'
from openfgl.flcore.hytg_sp_gin_sra import (
    HyTGSPGINSRAClient,
    HyTGSPGINSRAServer,
)
print("[PASS] SRA imports")
PY

        PYTHONPATH="$PWD:${PYTHONPATH:-}" \
        python tests/test_sra_corruption.py

        PYTHONPATH="$PWD:${PYTHONPATH:-}" \
        python tests/test_sra_source_contract.py

        PYTHONPATH="$PWD:${PYTHONPATH:-}" \
        python tests/test_sra_analyzer.py
        ;;
    smoke)
        GPU="${GPU}" \
        FORCE="${FORCE:-1}" \
        bash scripts/run_sra_smoke.sh
        ;;
    audit)
        GPU="${GPU}" \
        SCENARIOS="${SCENARIOS:-sm7 cross10}" \
        SEEDS="${SEEDS:-0 1}" \
        ROUNDS="${ROUNDS:-30}" \
        PATTERNS="${PATTERNS:-uniform mixed}" \
        RATES="${RATES:-0.30}" \
        RESTORE_FRACTIONS="${RESTORE_FRACTIONS:-0 0.25 0.50 0.75 1.0}" \
        FORCE="${FORCE:-0}" \
        bash scripts/run_sra_headroom.sh
        ;;
    analyze)
        rm -rf results/sra_audit_analysis
        python scripts/analyze_sra_headroom.py \
          'results/sra_audit_*' \
          --output-dir results/sra_audit_analysis \
          --primary-rate "${PRIMARY_RATE:-0.30}"
        ;;
    *)
        echo "[FATAL] PHASE must be check|smoke|audit|analyze" >&2
        exit 1
        ;;
esac

echo "[DONE] phase=${PHASE}"
