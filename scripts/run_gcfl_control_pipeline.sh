#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

GPU="${GPU:-0}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
FORCE="${FORCE:-0}"

echo "[1/5] Run GCFL+ No-Split"
GPU="${GPU}" \
DATASETS="${DATASETS}" \
CLIENTS="${CLIENTS}" \
ROUNDS="${ROUNDS}" \
SEEDS="${SEEDS}" \
PREFIX=decisionv1nosplit \
FORCE="${FORCE}" \
bash scripts/run_gcfl_plus_nosplit_strict.sh

echo "[2/5] Validate No-Split outputs"
DATASETS="${DATASETS}" \
CLIENTS="${CLIENTS}" \
ROUNDS="${ROUNDS}" \
SEEDS="${SEEDS}" \
PREFIX=decisionv1nosplit \
bash scripts/check_gcfl_plus_nosplit_strict.sh

echo "[3/5] Audit pre-split trajectory identity"
python scripts/audit_gcfl_presplit_identity.py \
  --result-root ./results \
  --datasets ${DATASETS} \
  --seeds ${SEEDS} \
  --rounds "${ROUNDS}" \
  --full-prefix decisionv1 \
  --nosplit-prefix decisionv1nosplit

echo "[4/5] Analyze raw/5/10-round validation selection"
python scripts/analyze_smoothed_val_selection_robustness.py \
  --result-root ./results \
  --datasets ${DATASETS} \
  --seeds ${SEEDS} \
  --rounds "${ROUNDS}" \
  --windows 1 5 10 \
  --full-prefix decisionv1 \
  --nosplit-prefix decisionv1nosplit

echo "[5/5] Attribute GCFL+ gains and decide next algorithm"
python scripts/analyze_gcfl_split_attribution.py \
  --result-root ./results \
  --selection-file \
  results/analysis_smoothed_val_selection_robustness/per_seed_smoothed_selection.csv \
  --full-prefix decisionv1 \
  --rounds "${ROUNDS}"

echo
echo "Generated bundles:"
echo "  results/gcfl_nosplit_presplit_identity_bundle.zip"
echo "  results/smoothed_val_selection_robustness_bundle.zip"
echo "  results/gcfl_split_attribution_bundle.zip"
