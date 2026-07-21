#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
HOLDOUTS="${HOLDOUTS:-BZR NCI1 PROTEINS IMDB-BINARY}"
POOL_CSV="${POOL_CSV:-MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1,PROTEINS,DD,ENZYMES,IMDB-BINARY,IMDB-MULTI}"

source_csv_without() {
  local holdout="$1"
  python - "${POOL_CSV}" "${holdout}" <<'PY'
import sys
pool = [item.strip() for item in sys.argv[1].split(",") if item.strip()]
holdout = sys.argv[2].strip().lower()
sources = [item for item in pool if item.lower() != holdout]
if len(sources) == len(pool):
    raise SystemExit(f"Holdout {sys.argv[2]} not found in pool")
if not sources:
    raise SystemExit("Source pool is empty")
print(",".join(sources))
print(len(sources))
PY
}

for HOLDOUT in ${HOLDOUTS}; do
  mapfile -t INFO < <(source_csv_without "${HOLDOUT}")
  SOURCE_DATASETS_CSV="${INFO[0]}"
  CLIENTS="${INFO[1]}"
  for SEED in ${SEEDS}; do
    GPU="${GPU}" \
    HOLDOUT="${HOLDOUT}" \
    SOURCE_DATASETS_CSV="${SOURCE_DATASETS_CSV}" \
    CLIENTS="${CLIENTS}" \
    SEED="${SEED}" \
    ROUNDS="${ROUNDS}" \
    FORCE="${FORCE}" \
    bash scripts/run_csa_source.sh
  done
done
