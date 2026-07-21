#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-2}"
FORCE="${FORCE:-1}"

DATASETS_CSV="BZR,PROTEINS,NCI1"
CLIENTS=3

for SPEC in \
  "clean 0 0" \
  "uniform 0.30 0" \
  "uniform 0.30 0.50"
do
    read -r PATTERN RATE RESTORE <<<"${SPEC}"

    GPU="${GPU}" \
    SCENARIO_TAG=smoke3 \
    DATASETS_CSV="${DATASETS_CSV}" \
    CLIENTS="${CLIENTS}" \
    SEED="${SEED}" \
    ROUNDS="${ROUNDS}" \
    PATTERN="${PATTERN}" \
    CORRUPTION_RATE="${RATE}" \
    RESTORE_FRACTION="${RESTORE}" \
    FORCE="${FORCE}" \
    PREFIX=sra_smoke \
    bash scripts/run_sra_crossdomain.sh
done

python scripts/analyze_sra_headroom.py \
  'results/sra_smoke_*' \
  --output-dir results/sra_smoke_analysis \
  --primary-rate 0.30 \
  --allow-single-scenario

echo "[DONE] SRA smoke"
