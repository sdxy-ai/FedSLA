#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-3}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-topo10_gate30_v1}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-2}"
FORCE="${FORCE:-0}"

run_variant() {
  local gate="$1"

  echo
  echo "################################################################"
  echo "# BSCR 30-round confirmation: gate=${gate}"
  echo "################################################################"

  FORCE="${FORCE}" \
  GPU="${GPU}" \
  DATASET="${DATASET}" \
  CLIENTS="${CLIENTS}" \
  ROUNDS="${ROUNDS}" \
  SEEDS="${SEED}" \
  PREFIX="${PREFIX}" \
  AGREEMENT_GATE="${gate}" \
  WARMUP_ROUNDS="${WARMUP_ROUNDS}" \
  bash scripts/run_bscr_dev.sh \
    2>&1 | tee "${PREFIX}_gate${gate}_${ROUNDS}r_seed${SEED}.log"
}

run_variant 1
run_variant 0

gate_on_dir="results/${PREFIX}_${DATASET,,}_bscr_gate1_${ROUNDS}r_seed_${SEED}"
gate_off_dir="results/${PREFIX}_${DATASET,,}_bscr_gate0_${ROUNDS}r_seed_${SEED}"

echo
echo "################################################################"
echo "# Validation-only gate decision"
echo "################################################################"

python scripts/analyze_bscr_gate_decision.py \
  --gate-on-dir "${gate_on_dir}" \
  --gate-off-dir "${gate_off_dir}" \
  --rounds "${ROUNDS}" \
  --clients "${CLIENTS}" \
  --last 10 \
  --output-dir "results/analysis_${PREFIX}_${DATASET,,}_${ROUNDS}r"

echo
echo "################################################################"
echo "# Per-round validation trajectory comparison"
echo "################################################################"

python scripts/analyze_bscr_gate_curves.py \
  --gate-on-dir "${gate_on_dir}" \
  --gate-off-dir "${gate_off_dir}" \
  --rounds "${ROUNDS}" \
  --clients "${CLIENTS}" \
  --last-window 10 \
  --output-dir "results/analysis_${PREFIX}_${DATASET,,}_${ROUNDS}r"

echo
echo "[DONE]"
echo "GateOn : ${gate_on_dir}"
echo "GateOff: ${gate_off_dir}"
echo "Analysis: results/analysis_${PREFIX}_${DATASET,,}_${ROUNDS}r"