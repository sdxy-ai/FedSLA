#!/usr/bin/env python3
"""Select FedProx mu using validation metrics only."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Tuple


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def discover(patterns: Iterable[str]) -> List[Path]:
    found = set()
    for pattern in patterns:
        for raw in glob.glob(pattern, recursive=True):
            path = Path(raw)
            if path.is_dir():
                found.add(path.resolve())
    return sorted(found)


def selected_round(
    metrics: List[Dict[str, str]],
) -> Tuple[int, float, float]:
    if not metrics:
        raise RuntimeError("metrics.csv is empty")
    ranked = sorted(
        metrics,
        key=lambda row: (
            -float(row["mean_val_macro_f1"]),
            int(row["round"]),
        ),
    )
    best = ranked[0]
    return (
        int(best["round"]),
        float(best["mean_val_macro_f1"]),
        float(best["mean_test_macro_f1"]),
    )


def safe_std(values: List[float]) -> float:
    return float(stdev(values)) if len(values) >= 2 else 0.0


def write_csv(
    path: Path,
    rows: List[Dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No rows to write")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "patterns",
        nargs="+",
        help="Quoted glob patterns for FedProx result directories.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/fedprox_mu_sweep_analysis",
    )
    args = parser.parse_args()

    run_dirs = discover(args.patterns)
    if not run_dirs:
        raise SystemExit("No result directories matched")

    run_rows: List[Dict[str, object]] = []
    for run_dir in run_dirs:
        config_path = run_dir / "config.json"
        metrics_path = run_dir / "metrics.csv"
        complete_path = run_dir / "run_complete.json"
        if not (
            config_path.is_file()
            and metrics_path.is_file()
            and complete_path.is_file()
        ):
            continue
        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )
        if config.get("method") != "fedprox":
            continue
        round_index, val_f1, test_f1 = selected_round(
            read_csv(metrics_path)
        )
        run_rows.append(
            {
                "run_dir": str(run_dir),
                "scenario": str(config["scenario"]),
                "seed": int(config["seed"]),
                "fedprox_mu": float(config["fedprox_mu"]),
                "selected_round": int(round_index),
                "selected_val_macro_f1": float(val_f1),
                "endpoint_test_macro_f1": float(test_f1),
            }
        )

    if not run_rows:
        raise SystemExit("No complete FedProx runs found")

    grouped: Dict[Tuple[str, float], List[Dict[str, object]]] = (
        defaultdict(list)
    )
    for row in run_rows:
        grouped[
            (str(row["scenario"]), float(row["fedprox_mu"]))
        ].append(row)

    summary_rows: List[Dict[str, object]] = []
    for (scenario, mu), rows in sorted(grouped.items()):
        val_values = [
            float(row["selected_val_macro_f1"])
            for row in rows
        ]
        test_values = [
            float(row["endpoint_test_macro_f1"])
            for row in rows
        ]
        rounds = [
            float(row["selected_round"])
            for row in rows
        ]
        summary_rows.append(
            {
                "scenario": scenario,
                "fedprox_mu": mu,
                "seed_count": len(rows),
                "mean_selected_val_macro_f1": mean(val_values),
                "std_selected_val_macro_f1": safe_std(val_values),
                "mean_endpoint_test_macro_f1_diagnostic": mean(
                    test_values
                ),
                "std_endpoint_test_macro_f1_diagnostic": safe_std(
                    test_values
                ),
                "mean_selected_round": mean(rounds),
            }
        )

    selected_rows: List[Dict[str, object]] = []
    by_scenario: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        by_scenario[str(row["scenario"])].append(row)
    for scenario, rows in sorted(by_scenario.items()):
        selected = sorted(
            rows,
            key=lambda row: (
                -float(row["mean_selected_val_macro_f1"]),
                float(row["fedprox_mu"]),
            ),
        )[0]
        selected_rows.append(
            {
                "scenario": scenario,
                "selected_fedprox_mu": float(
                    selected["fedprox_mu"]
                ),
                "selection_metric": "mean_selected_val_macro_f1",
                "mean_selected_val_macro_f1": float(
                    selected["mean_selected_val_macro_f1"]
                ),
                "seed_count": int(selected["seed_count"]),
            }
        )

    output_dir = Path(args.output_dir)
    write_csv(output_dir / "fedprox_mu_sweep_runs.csv", run_rows)
    write_csv(
        output_dir / "fedprox_mu_sweep_summary.csv",
        summary_rows,
    )
    write_csv(
        output_dir / "fedprox_mu_selected.csv",
        selected_rows,
    )

    print("\n=== FEDPROX MU SWEEP ===")
    for row in summary_rows:
        marker = ""
        for selected in selected_rows:
            if (
                selected["scenario"] == row["scenario"]
                and float(selected["selected_fedprox_mu"])
                == float(row["fedprox_mu"])
            ):
                marker = "  <-- selected by validation"
        print(
            f"{row['scenario']:8s} "
            f"mu={float(row['fedprox_mu']):.6g} "
            f"n={int(row['seed_count'])} "
            f"val={float(row['mean_selected_val_macro_f1']):.6f} "
            f"test(diag)={float(row['mean_endpoint_test_macro_f1_diagnostic']):.6f}"
            f"{marker}"
        )
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    main()
