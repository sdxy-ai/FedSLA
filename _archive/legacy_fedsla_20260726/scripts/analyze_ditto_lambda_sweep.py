#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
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


def select_round(rows: List[Dict[str, str]]) -> Dict[str, str]:
    return sorted(
        rows,
        key=lambda row: (
            -float(row["mean_val_macro_f1"]),
            int(row["round"]),
        ),
    )[0]


def safe_std(values: List[float]) -> float:
    return float(stdev(values)) if len(values) >= 2 else 0.0


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        default="results/ditto_lambda_sweep_analysis",
    )
    args = parser.parse_args()

    run_rows = []
    for run_dir in discover(args.patterns):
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
        if config.get("method") != "ditto":
            continue
        best = select_round(read_csv(metrics_path))
        run_rows.append(
            {
                "run_dir": str(run_dir),
                "scenario": str(config["scenario"]),
                "seed": int(config["seed"]),
                "ditto_lambda": float(config["ditto_lambda"]),
                "selected_round": int(best["round"]),
                "selected_val_macro_f1": float(
                    best["mean_val_macro_f1"]
                ),
                "endpoint_test_macro_f1_diagnostic": float(
                    best["mean_test_macro_f1"]
                ),
            }
        )
    if not run_rows:
        raise SystemExit("No complete Ditto runs found")

    grouped: Dict[
        Tuple[str, float],
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in run_rows:
        grouped[
            (str(row["scenario"]), float(row["ditto_lambda"]))
        ].append(row)

    summary_rows = []
    for (scenario, lambda_value), rows in sorted(grouped.items()):
        vals = [
            float(row["selected_val_macro_f1"])
            for row in rows
        ]
        tests = [
            float(row["endpoint_test_macro_f1_diagnostic"])
            for row in rows
        ]
        rounds = [
            float(row["selected_round"]) for row in rows
        ]
        summary_rows.append(
            {
                "scenario": scenario,
                "ditto_lambda": lambda_value,
                "seed_count": len(rows),
                "mean_selected_val_macro_f1": mean(vals),
                "std_selected_val_macro_f1": safe_std(vals),
                "mean_endpoint_test_macro_f1_diagnostic": mean(
                    tests
                ),
                "std_endpoint_test_macro_f1_diagnostic": safe_std(
                    tests
                ),
                "mean_selected_round": mean(rounds),
            }
        )

    selected_rows = []
    scenarios: Dict[str, List[Dict[str, object]]] = (
        defaultdict(list)
    )
    for row in summary_rows:
        scenarios[str(row["scenario"])].append(row)
    for scenario, rows in sorted(scenarios.items()):
        best = sorted(
            rows,
            key=lambda row: (
                -float(row["mean_selected_val_macro_f1"]),
                float(row["ditto_lambda"]),
            ),
        )[0]
        selected_rows.append(
            {
                "scenario": scenario,
                "selected_ditto_lambda": float(
                    best["ditto_lambda"]
                ),
                "selection_metric": "mean_selected_val_macro_f1",
                "mean_selected_val_macro_f1": float(
                    best["mean_selected_val_macro_f1"]
                ),
                "seed_count": int(best["seed_count"]),
            }
        )

    output = Path(args.output_dir)
    write_csv(output / "ditto_lambda_runs.csv", run_rows)
    write_csv(output / "ditto_lambda_summary.csv", summary_rows)
    write_csv(output / "ditto_lambda_selected.csv", selected_rows)

    print("\n=== DITTO LAMBDA SWEEP ===")
    for row in summary_rows:
        selected = any(
            item["scenario"] == row["scenario"]
            and float(item["selected_ditto_lambda"])
            == float(row["ditto_lambda"])
            for item in selected_rows
        )
        print(
            f"{row['scenario']:8s} "
            f"lambda={float(row['ditto_lambda']):.6g} "
            f"n={int(row['seed_count'])} "
            f"val={float(row['mean_selected_val_macro_f1']):.6f} "
            f"test(diag)="
            f"{float(row['mean_endpoint_test_macro_f1_diagnostic']):.6f}"
            + ("  <-- selected" if selected else "")
        )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
