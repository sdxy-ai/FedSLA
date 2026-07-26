#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ROUNDS="${ROUNDS:-100}"
DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
SEEDS="${SEEDS:-0 1 2}"

for DATASET in ${DATASETS}
do
  DATASET_LOWER="$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')"

  for METHOD in alpha0 graph_spectral_readout
  do
    PREFIX="topo10_hytg_sp_gin_v20_${METHOD}_100r"

    for SEED in ${SEEDS}
    do
      DIR="results/${PREFIX}_${DATASET_LOWER}_hytg_sp_gin_${ROUNDS}r_seed_${SEED}"
      LOG="${PREFIX}_${DATASET_LOWER}_seed${SEED}.log"

      echo
      echo "================================================================================"
      echo "dataset=${DATASET} method=${METHOD} seed=${SEED}"
      echo "================================================================================"

      if [[ ! -d "${DIR}" ]]; then
        echo "[MISSING DIR] ${DIR}"
        continue
      fi

      for FILE in metrics.csv client_metrics.csv hytg_clusters.jsonl
      do
        if [[ -f "${DIR}/${FILE}" ]]; then
          wc -l "${DIR}/${FILE}"
        else
          echo "[MISSING FILE] ${DIR}/${FILE}"
        fi
      done

      python - "${DIR}" "${ROUNDS}" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

directory = Path(sys.argv[1])
expected_rounds = int(sys.argv[2])

metrics_path = directory / "metrics.csv"
client_path = directory / "client_metrics.csv"
jsonl_path = directory / "hytg_clusters.jsonl"

status = "PASS"
details = []

if not metrics_path.is_file():
    status = "FAIL"
    details.append("missing metrics.csv")
else:
    frame = pd.read_csv(metrics_path)
    round_col = (
        "current_round"
        if "current_round" in frame.columns
        else "round"
        if "round" in frame.columns
        else None
    )
    if round_col is None:
        status = "FAIL"
        details.append("missing round column")
    else:
        rounds = pd.to_numeric(
            frame[round_col],
            errors="coerce",
        ).dropna().astype(int)
        details.append(
            f"metric_rows={len(frame)} "
            f"unique_rounds={rounds.nunique()} "
            f"round_min={rounds.min() if len(rounds) else 'NA'} "
            f"round_max={rounds.max() if len(rounds) else 'NA'}"
        )
        if rounds.nunique() < expected_rounds:
            status = "FAIL"

if client_path.is_file():
    client_frame = pd.read_csv(client_path)
    details.append(
        f"client_rows={len(client_frame)}"
    )

if jsonl_path.is_file():
    lines = [
        line
        for line in jsonl_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    details.append(
        f"json_snapshots={len(lines)}"
    )
    if len(lines) < expected_rounds:
        status = "FAIL"

print(f"[{status}] " + " | ".join(details))
PY

      if [[ -f "${LOG}" ]]; then
        grep -niE \
        'Traceback|RuntimeError|ValueError|KeyError|AttributeError|TypeError|ZeroDivisionError|(^|[^a-zA-Z])(nan|inf)([^a-zA-Z]|$)' \
        "${LOG}" \
        || true
      else
        echo "[MISSING LOG] ${LOG}"
      fi
    done
  done
done
