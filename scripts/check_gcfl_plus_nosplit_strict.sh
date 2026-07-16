#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

DATASETS="${DATASETS:-PROTEINS NCI1 DD}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-100}"
SEEDS="${SEEDS:-0 1 2}"
PREFIX="${PREFIX:-decisionv1nosplit}"

python - \
    "${DATASETS}" \
    "${CLIENTS}" \
    "${ROUNDS}" \
    "${SEEDS}" \
    "${PREFIX}" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


datasets = sys.argv[1].split()
clients = int(sys.argv[2])
rounds_expected = int(sys.argv[3])
seeds = [int(value) for value in sys.argv[4].split()]
prefix = sys.argv[5]

failed = False

for dataset_name in datasets:
    dataset = dataset_name.lower()

    for seed in seeds:
        directory = Path(
            f"results/topo{clients}_{prefix}_{dataset}_"
            f"gcfl_plus_{rounds_expected}r_seed_{seed}"
        )
        metrics_path = directory / "metrics.csv"
        client_path = directory / "client_metrics.csv"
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
                values = pd.to_numeric(
                    frame[round_col],
                    errors="coerce",
                ).dropna().astype(int)
                details.append(
                    f"metrics={len(frame)} rows, "
                    f"{values.nunique()} unique rounds"
                )
                if values.nunique() < rounds_expected:
                    errors.append("incomplete metrics")

        if not client_path.is_file():
            errors.append("missing client_metrics.csv")
        else:
            frame = pd.read_csv(client_path)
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
                duplicate_count = int(
                    frame.duplicated([round_col, client_col]).sum()
                )
                unique_clients = int(
                    pd.to_numeric(
                        frame[client_col],
                        errors="coerce",
                    ).dropna().nunique()
                )
                details.append(
                    f"client_rows={len(frame)}, clients={unique_clients}, "
                    f"duplicates={duplicate_count}"
                )
                if unique_clients != clients:
                    errors.append("wrong client count")
                if duplicate_count:
                    errors.append("duplicate client-round records")

        if not clusters_path.is_file():
            errors.append("missing gcfl_clusters.jsonl")
        else:
            records = [
                json.loads(line)
                for line in clusters_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]
            details.append(f"cluster_snapshots={len(records)}")
            if len(records) < rounds_expected:
                errors.append("incomplete cluster snapshots")

            for record in records:
                clusters = record.get(
                    "cluster_indices",
                    record.get("clusters", []),
                )
                events = record.get("split_events", [])
                split_happened = bool(
                    record.get("split_happened", False)
                )
                if len(clusters) != 1:
                    errors.append(
                        f"round {record.get('round')}: "
                        f"cluster_count={len(clusters)}"
                    )
                    break
                flattened = sorted(
                    int(value)
                    for group in clusters
                    for value in group
                )
                if flattened != list(range(clients)):
                    errors.append(
                        f"round {record.get('round')}: "
                        "single cluster does not contain all clients"
                    )
                    break
                if events or split_happened:
                    errors.append(
                        f"round {record.get('round')}: split event recorded"
                    )
                    break

        state = "PASS" if not errors else "FAIL"
        print("=" * 100)
        print(
            f"[{state}] dataset={dataset_name} seed={seed} "
            f"dir={directory}"
        )
        for detail in details:
            print("  ", detail)
        for error in errors:
            print("  ERROR:", error)

        if errors:
            failed = True

raise SystemExit(1 if failed else 0)
PY
