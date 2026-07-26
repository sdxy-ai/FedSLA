#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List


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


def select_round(metrics: List[Dict[str, str]]) -> int:
    best = sorted(
        metrics,
        key=lambda row: (
            -float(row["mean_val_macro_f1"]),
            int(row["round"]),
        ),
    )[0]
    return int(best["round"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        default="results/pfedgraph_route_analysis",
    )
    args = parser.parse_args()

    edge_rows: List[Dict[str, object]] = []
    target_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for run_dir in discover(args.patterns):
        required = [
            run_dir / "config.json",
            run_dir / "metrics.csv",
            run_dir / "collaboration_graph.csv",
            run_dir / "run_complete.json",
        ]
        if not all(path.is_file() for path in required):
            continue
        config = json.loads(
            required[0].read_text(encoding="utf-8")
        )
        if config.get("method") != "pfedgraph":
            continue

        metrics = read_csv(required[1])
        selected_round = select_round(metrics)
        edges = [
            row
            for row in read_csv(required[2])
            if int(row["round"]) == selected_round
        ]
        if not edges:
            raise RuntimeError(
                f"No route rows at selected round: {run_dir}"
            )

        grouped: Dict[int, List[Dict[str, str]]] = {}
        for row in edges:
            target = int(row["target_client_id"])
            grouped.setdefault(target, []).append(row)
            edge_rows.append(
                {
                    "run_dir": str(run_dir),
                    "scenario": config["scenario"],
                    "seed": config["seed"],
                    "graph_alpha": config["graph_alpha"],
                    "graph_lambda": config["graph_lambda"],
                    "selected_round": selected_round,
                    **row,
                }
            )

        run_target_rows: List[Dict[str, object]] = []
        for target, rows in sorted(grouped.items()):
            weights = [float(row["weight"]) for row in rows]
            similarities = [
                float(row["similarity"]) for row in rows
            ]
            positive = [
                value for value in weights if value > 1e-12
            ]
            entropy = -sum(
                value * math.log(max(value, 1e-12))
                for value in positive
            )
            normalized_entropy = (
                entropy / math.log(len(weights))
                if len(weights) > 1
                else 0.0
            )
            effective = 1.0 / max(
                sum(value * value for value in weights),
                1e-12,
            )
            self_weight = next(
                float(row["weight"])
                for row in rows
                if int(row["is_self"]) == 1
            )
            same_regime_mass = sum(
                float(row["weight"])
                for row in rows
                if int(row["same_homophily_regime"]) == 1
            )
            top = max(rows, key=lambda row: float(row["weight"]))
            result = {
                "run_dir": str(run_dir),
                "scenario": config["scenario"],
                "seed": config["seed"],
                "graph_alpha": config["graph_alpha"],
                "graph_lambda": config["graph_lambda"],
                "selected_round": selected_round,
                "target_client_id": target,
                "target_dataset": rows[0]["target_dataset"],
                "target_homophily": float(
                    rows[0]["target_homophily"]
                ),
                "self_weight": self_weight,
                "off_diagonal_mass": 1.0 - self_weight,
                "max_weight": max(weights),
                "normalized_entropy": normalized_entropy,
                "effective_neighbors": effective,
                "positive_edge_count": sum(
                    value > 1e-12 for value in weights
                ),
                "weighted_similarity": sum(
                    weight * similarity
                    for weight, similarity in zip(
                        weights,
                        similarities,
                    )
                ),
                "same_homophily_regime_mass": same_regime_mass,
                "top_source_client_id": int(
                    top["source_client_id"]
                ),
                "top_source_dataset": top["source_dataset"],
                "top_source_weight": float(top["weight"]),
            }
            target_rows.append(result)
            run_target_rows.append(result)

        summary_rows.append(
            {
                "run_dir": str(run_dir),
                "scenario": config["scenario"],
                "seed": config["seed"],
                "graph_alpha": config["graph_alpha"],
                "graph_lambda": config["graph_lambda"],
                "selected_round": selected_round,
                "mean_self_weight": mean(
                    float(row["self_weight"])
                    for row in run_target_rows
                ),
                "mean_off_diagonal_mass": mean(
                    float(row["off_diagonal_mass"])
                    for row in run_target_rows
                ),
                "mean_route_entropy": mean(
                    float(row["normalized_entropy"])
                    for row in run_target_rows
                ),
                "mean_effective_neighbors": mean(
                    float(row["effective_neighbors"])
                    for row in run_target_rows
                ),
                "mean_positive_edge_count": mean(
                    float(row["positive_edge_count"])
                    for row in run_target_rows
                ),
                "mean_weighted_similarity": mean(
                    float(row["weighted_similarity"])
                    for row in run_target_rows
                ),
                "mean_same_homophily_regime_mass": mean(
                    float(
                        row[
                            "same_homophily_regime_mass"
                        ]
                    )
                    for row in run_target_rows
                ),
            }
        )

    if not summary_rows:
        raise SystemExit("No complete pFedGraph runs found")

    output = Path(args.output_dir)
    write_csv(
        output / "pfedgraph_route_summary.csv",
        summary_rows,
    )
    write_csv(
        output / "pfedgraph_route_targets.csv",
        target_rows,
    )
    write_csv(
        output / "pfedgraph_route_edges.csv",
        edge_rows,
    )

    print("\n=== PFEDGRAPH ROUTES AT SELECTED ROUND ===")
    for row in summary_rows:
        print(
            f"{str(row['scenario']):8s} "
            f"seed={int(row['seed'])} "
            f"alpha={float(row['graph_alpha']):.6g} "
            f"lambda={float(row['graph_lambda']):.6g} "
            f"round={int(row['selected_round'])} "
            f"self={float(row['mean_self_weight']):.3f} "
            f"neff={float(row['mean_effective_neighbors']):.2f} "
            f"same-regime="
            f"{float(row['mean_same_homophily_regime_mass']):.3f}"
        )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
