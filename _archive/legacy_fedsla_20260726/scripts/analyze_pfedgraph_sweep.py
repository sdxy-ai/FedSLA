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
    result = set()
    for pattern in patterns:
        for raw in glob.glob(pattern, recursive=True):
            path = Path(raw)
            if path.is_dir():
                result.add(path.resolve())
    return sorted(result)


def safe_std(values: List[float]) -> float:
    return float(stdev(values)) if len(values) >= 2 else 0.0


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def select_round(
    metrics: List[Dict[str, str]],
) -> Dict[str, str]:
    return sorted(
        metrics,
        key=lambda row: (
            -float(row["mean_val_macro_f1"]),
            int(row["round"]),
        ),
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        default="results/pfedgraph_sweep_analysis",
    )
    args = parser.parse_args()

    run_rows: List[Dict[str, object]] = []
    seen = set()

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
        if config.get("method") != "pfedgraph":
            continue
        key = (
            str(config["scenario"]),
            int(config["seed"]),
            float(config["graph_alpha"]),
            float(config["graph_lambda"]),
            str(config["similarity_source"]),
        )
        if key in seen:
            raise RuntimeError(
                f"Duplicate pFedGraph run for {key}"
            )
        seen.add(key)

        best = select_round(read_csv(metrics_path))
        run_rows.append(
            {
                "run_dir": str(run_dir),
                "scenario": key[0],
                "seed": key[1],
                "graph_alpha": key[2],
                "graph_lambda": key[3],
                "similarity_source": key[4],
                "selected_round": int(best["round"]),
                "selected_val_macro_f1": float(
                    best["mean_val_macro_f1"]
                ),
                "endpoint_test_macro_f1_diagnostic": float(
                    best["mean_test_macro_f1"]
                ),
                "worst_test_macro_f1_diagnostic": float(
                    best["worst_test_macro_f1"]
                ),
                "mean_self_weight_at_selected": float(
                    best["mean_self_weight"]
                ),
                "mean_effective_neighbors_at_selected": float(
                    best["mean_effective_neighbors"]
                ),
                "mean_route_entropy_at_selected": float(
                    best["mean_route_entropy"]
                ),
                "mean_route_l1_change_at_selected": float(
                    best["mean_route_l1_change"]
                ),
            }
        )

    if not run_rows:
        raise SystemExit("No complete pFedGraph runs found")

    grouped: Dict[
        Tuple[str, float, float, str],
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in run_rows:
        grouped[
            (
                str(row["scenario"]),
                float(row["graph_alpha"]),
                float(row["graph_lambda"]),
                str(row["similarity_source"]),
            )
        ].append(row)

    summary_rows: List[Dict[str, object]] = []
    for key, rows in sorted(grouped.items()):
        vals = [
            float(row["selected_val_macro_f1"])
            for row in rows
        ]
        tests = [
            float(
                row[
                    "endpoint_test_macro_f1_diagnostic"
                ]
            )
            for row in rows
        ]
        summary_rows.append(
            {
                "scenario": key[0],
                "graph_alpha": key[1],
                "graph_lambda": key[2],
                "similarity_source": key[3],
                "seed_count": len(rows),
                "mean_selected_val_macro_f1": mean(vals),
                "std_selected_val_macro_f1": safe_std(vals),
                "mean_endpoint_test_macro_f1_diagnostic": mean(
                    tests
                ),
                "std_endpoint_test_macro_f1_diagnostic": (
                    safe_std(tests)
                ),
                "mean_selected_round": mean(
                    float(row["selected_round"])
                    for row in rows
                ),
                "mean_self_weight_at_selected": mean(
                    float(
                        row[
                            "mean_self_weight_at_selected"
                        ]
                    )
                    for row in rows
                ),
                "mean_effective_neighbors_at_selected": mean(
                    float(
                        row[
                            "mean_effective_neighbors_at_selected"
                        ]
                    )
                    for row in rows
                ),
                "mean_route_entropy_at_selected": mean(
                    float(
                        row[
                            "mean_route_entropy_at_selected"
                        ]
                    )
                    for row in rows
                ),
            }
        )

    by_scenario: Dict[str, List[Dict[str, object]]] = (
        defaultdict(list)
    )
    for row in summary_rows:
        by_scenario[str(row["scenario"])].append(row)

    selected_rows: List[Dict[str, object]] = []
    for scenario, rows in sorted(by_scenario.items()):
        best = sorted(
            rows,
            key=lambda row: (
                -float(
                    row["mean_selected_val_macro_f1"]
                ),
                float(row["graph_lambda"]),
                float(row["graph_alpha"]),
                str(row["similarity_source"]),
            ),
        )[0]
        selected_rows.append(
            {
                "scenario": scenario,
                "selected_graph_alpha": float(
                    best["graph_alpha"]
                ),
                "selected_graph_lambda": float(
                    best["graph_lambda"]
                ),
                "selected_similarity_source": str(
                    best["similarity_source"]
                ),
                "selection_metric": (
                    "mean_selected_val_macro_f1"
                ),
                "mean_selected_val_macro_f1": float(
                    best["mean_selected_val_macro_f1"]
                ),
                "seed_count": int(best["seed_count"]),
            }
        )

    output = Path(args.output_dir)
    write_csv(
        output / "pfedgraph_sweep_runs.csv",
        run_rows,
    )
    write_csv(
        output / "pfedgraph_sweep_summary.csv",
        summary_rows,
    )
    write_csv(
        output / "pfedgraph_selected.csv",
        selected_rows,
    )

    print("\n=== PFEDGRAPH SWEEP ===")
    selected_keys = {
        (
            row["scenario"],
            row["selected_graph_alpha"],
            row["selected_graph_lambda"],
            row["selected_similarity_source"],
        )
        for row in selected_rows
    }
    for row in summary_rows:
        key = (
            row["scenario"],
            row["graph_alpha"],
            row["graph_lambda"],
            row["similarity_source"],
        )
        print(
            f"{str(row['scenario']):8s} "
            f"alpha={float(row['graph_alpha']):.6g} "
            f"lambda={float(row['graph_lambda']):.6g} "
            f"n={int(row['seed_count'])} "
            f"val="
            f"{float(row['mean_selected_val_macro_f1']):.6f} "
            f"test(diag)="
            f"{float(row['mean_endpoint_test_macro_f1_diagnostic']):.6f} "
            f"self="
            f"{float(row['mean_self_weight_at_selected']):.3f} "
            f"neff="
            f"{float(row['mean_effective_neighbors_at_selected']):.2f}"
            + (
                "  <-- selected"
                if key in selected_keys
                else ""
            )
        )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
