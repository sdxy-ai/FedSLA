#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
PREFIX="${PREFIX:-decisionv1}"

for dataset in ${DATASETS}; do
    lower="$(printf '%s' "${dataset}" | tr '[:upper:]' '[:lower:]')"

    for seed in ${SEEDS}; do
        dir="results/topo${CLIENTS}_${PREFIX}_${lower}_gcfl_plus_${ROUNDS}r_seed_${seed}"
        echo
        echo "================================================================================"
        echo "dataset=${dataset} seed=${seed}"
        echo "dir=${dir}"
        echo "================================================================================"

        python - "${dir}" "${ROUNDS}" "${CLIENTS}" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

directory = Path(sys.argv[1])
expected_rounds = int(sys.argv[2])
expected_clients = int(sys.argv[3])

metrics_path = directory / "metrics.csv"
clients_path = directory / "client_metrics.csv"
clusters_path = directory / "gcfl_clusters.jsonl"

errors = []
details = []

if not directory.is_dir():
    errors.append("missing result directory")

if not metrics_path.is_file():
    errors.append("missing metrics.csv")
else:
    frame = pd.read_csv(metrics_path)
    round_col = next(
        (
            name
            for name in ("current_round", "curr_round", "round")
            if name in frame.columns
        ),
        None,
    )
    if round_col is None:
        errors.append("metrics missing round column")
    else:
        rounds = pd.to_numeric(
            frame[round_col],
            errors="coerce",
        ).dropna().astype(int)
        details.append(
            f"metrics_rows={len(frame)} "
            f"unique_rounds={rounds.nunique()} "
            f"range={rounds.min() if len(rounds) else 'NA'}.."
            f"{rounds.max() if len(rounds) else 'NA'}"
        )
        if rounds.nunique() < expected_rounds:
            errors.append("metrics has too few rounds")

if not clients_path.is_file():
    errors.append("missing client_metrics.csv")
else:
    frame = pd.read_csv(clients_path)
    round_col = next(
        (
            name
            for name in ("current_round", "curr_round", "round")
            if name in frame.columns
        ),
        None,
    )
    client_col = next(
        (
            name
            for name in ("client_id", "client", "client_idx", "cid")
            if name in frame.columns
        ),
        None,
    )
    if round_col is None or client_col is None:
        errors.append("client metrics missing round/client column")
    else:
        rounds = pd.to_numeric(
            frame[round_col],
            errors="coerce",
        ).dropna().astype(int)
        clients = pd.to_numeric(
            frame[client_col],
            errors="coerce",
        ).dropna().astype(int)
        duplicates = int(
            frame.duplicated([round_col, client_col]).sum()
        )
        details.append(
            f"client_rows={len(frame)} "
            f"unique_rounds={rounds.nunique()} "
            f"unique_clients={clients.nunique()} "
            f"duplicates={duplicates}"
        )
        if rounds.nunique() < expected_rounds:
            errors.append("client metrics has too few rounds")
        if clients.nunique() != expected_clients:
            errors.append("unexpected client count")
        if duplicates:
            errors.append("duplicate round-client rows")

if clusters_path.is_file():
    records = [
        json.loads(line)
        for line in clusters_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    details.append(f"cluster_snapshots={len(records)}")
else:
    details.append("cluster_snapshots=MISSING")

print("[PASS]" if not errors else "[FAIL]")
for detail in details:
    print("  ", detail)
for error in errors:
    print("  ERROR:", error)

raise SystemExit(1 if errors else 0)
PY
    done
done
