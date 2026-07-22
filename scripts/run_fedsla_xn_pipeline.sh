#!/usr/bin/env bash
set -euo pipefail

PHASE="${PHASE:-check}"

case "${PHASE}" in
  check)
    python -m py_compile \
      openfgl/flcore/fedsla_xn/*.py \
      scripts/run_fedsla_xn.py \
      scripts/analyze_fedsla_xn.py
    PYTHONPATH="$PWD:${PYTHONPATH:-}" python tests/test_fedsla_xn_model.py
    PYTHONPATH="$PWD:${PYTHONPATH:-}" python tests/test_fedsla_xn_split.py
    python tests/test_fedsla_xn_analyzer.py
    echo "[DONE] phase=check"
    ;;
  smoke)
    GPU="${GPU:-0}" \
    SCENARIO="${SCENARIO:-webkb3}" \
    METHOD=shared \
    SEED="${SEED:-0}" \
    ROUNDS="${ROUNDS:-2}" \
    FORCE="${FORCE:-1}" \
    PREFIX=xn_smoke \
    bash scripts/run_fedsla_xn_one.sh

    GPU="${GPU:-0}" \
    SCENARIO="${SCENARIO:-webkb3}" \
    METHOD=oracle \
    SEED="${SEED:-0}" \
    ROUNDS="${ROUNDS:-2}" \
    FORCE="${FORCE:-1}" \
    PREFIX=xn_smoke \
    bash scripts/run_fedsla_xn_one.sh
    ;;
  audit)
    bash scripts/run_fedsla_xn_audit.sh
    ;;
  analyze)
    rm -rf results/xn_audit_analysis
    python scripts/analyze_fedsla_xn.py \
      'results/xn_audit_*' \
      --output-dir results/xn_audit_analysis \
      --min-shared-vs-local 0.02 \
      --min-overall-headroom 0.03 \
      --min-hetero-headroom 0.05 \
      --min-positive-client-rate 0.70 \
      --min-predictive-spearman 0.40 \
      --min-rc-recovery-fraction 0.60 \
      --max-rc-negative-transfer-rate 0.05
    ;;
  *)
    echo "[FATAL] unknown PHASE=${PHASE}" >&2
    exit 2
    ;;
esac
