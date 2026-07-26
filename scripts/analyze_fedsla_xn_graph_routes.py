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


SUPPORTED_METHODS = {
    "fedsla_xn_graph",
    "pfedgraph",
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        return list(csv.DictReader(handle))


def discover(patterns: Iterable[str]) -> List[Path]:
    result = set()
    for pattern in patterns:
        for raw in glob.glob(pattern, recursive=True):
            path = Path(raw)
            if (
                path.is_dir()
                and (path / "config.json").is_file()
                and (path / "metrics.csv").is_file()
                and (
                    path / "collaboration_graph.csv"
                ).is_file()
                and (
                    path / "run_complete.json"
                ).is_file()
            ):
                result.add(path.resolve())
    return sorted(result)


def write_csv(
    path: Path,
    rows: List[Dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def select_round(
    metrics: List[Dict[str, str]],
) -> int:
    best = sorted(
        metrics,
        key=lambda row: (
            -float(row["mean_val_macro_f1"]),
            int(row["round"]),
        ),
    )[0]
    return int(best["round"])


def config_value(
    config: Dict[str, object],
    key: str,
    default: object,
) -> object:
    value = config.get(key, default)
    return default if value is None else value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        default=(
            "results/"
            "fedsla_xn_graph_route_analysis"
        ),
    )
    parser.add_argument(
        "--methods",
        default="fedsla_xn_graph",
        help=(
            "Comma-separated methods. "
            "Supported: fedsla_xn_graph,pfedgraph"
        ),
    )
    args = parser.parse_args()

    requested_methods = {
        token.strip()
        for token in args.methods.split(",")
        if token.strip()
    }
    unsupported = (
        requested_methods - SUPPORTED_METHODS
    )
    if unsupported:
        raise ValueError(
            f"Unsupported methods: {sorted(unsupported)}"
        )

    edge_rows: List[Dict[str, object]] = []
    target_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for run_dir in discover(args.patterns):
        config_path = run_dir / "config.json"
        metrics_path = run_dir / "metrics.csv"
        routes_path = (
            run_dir / "collaboration_graph.csv"
        )

        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )
        method = str(config.get("method", ""))
        if method not in requested_methods:
            continue

        metrics = read_csv(metrics_path)
        selected_round = select_round(metrics)
        edges = [
            row
            for row in read_csv(routes_path)
            if int(row["round"]) == selected_round
        ]
        if not edges:
            raise RuntimeError(
                "No collaboration rows at selected "
                f"round={selected_round}: {run_dir}"
            )

        grouped: Dict[
            int,
            List[Dict[str, str]],
        ] = {}
        for row in edges:
            target = int(row["target_client_id"])
            grouped.setdefault(target, []).append(
                row
            )
            edge_rows.append(
                {
                    "run_dir": str(run_dir),
                    "method": method,
                    "scenario": config["scenario"],
                    "seed": config["seed"],
                    "graph_alpha": config[
                        "graph_alpha"
                    ],
                    "graph_lambda": config[
                        "graph_lambda"
                    ],
                    "adapter_rank": config_value(
                        config,
                        "adapter_rank",
                        0,
                    ),
                    "adapter_gamma": config_value(
                        config,
                        "adapter_gamma",
                        0.0,
                    ),
                    "selected_round": selected_round,
                    **row,
                }
            )

        run_target_rows: List[
            Dict[str, object]
        ] = []
        for target, rows in sorted(
            grouped.items()
        ):
            weights = [
                float(row["weight"]) for row in rows
            ]
            similarities = [
                float(row["similarity"])
                for row in rows
            ]
            positive = [
                value
                for value in weights
                if value > 1e-12
            ]
            entropy = -sum(
                value
                * math.log(max(value, 1e-12))
                for value in positive
            )
            normalized_entropy = (
                entropy / math.log(len(weights))
                if len(weights) > 1
                else 0.0
            )
            effective = 1.0 / max(
                sum(
                    value * value
                    for value in weights
                ),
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
                if int(
                    row[
                        "same_homophily_regime"
                    ]
                )
                == 1
            )
            top = max(
                rows,
                key=lambda row: float(
                    row["weight"]
                ),
            )
            result = {
                "run_dir": str(run_dir),
                "method": method,
                "scenario": config["scenario"],
                "seed": config["seed"],
                "graph_alpha": config[
                    "graph_alpha"
                ],
                "graph_lambda": config[
                    "graph_lambda"
                ],
                "adapter_rank": config_value(
                    config,
                    "adapter_rank",
                    0,
                ),
                "adapter_gamma": config_value(
                    config,
                    "adapter_gamma",
                    0.0,
                ),
                "selected_round": selected_round,
                "target_client_id": target,
                "target_dataset": rows[0][
                    "target_dataset"
                ],
                "target_homophily": float(
                    rows[0]["target_homophily"]
                ),
                "self_weight": self_weight,
                "off_diagonal_mass": (
                    1.0 - self_weight
                ),
                "max_weight": max(weights),
                "normalized_entropy": (
                    normalized_entropy
                ),
                "effective_neighbors": effective,
                "positive_edge_count": sum(
                    value > 1e-12
                    for value in weights
                ),
                "weighted_similarity": sum(
                    weight * similarity
                    for weight, similarity in zip(
                        weights,
                        similarities,
                    )
                ),
                "same_homophily_regime_mass": (
                    same_regime_mass
                ),
                "top_source_client_id": int(
                    top["source_client_id"]
                ),
                "top_source_dataset": top[
                    "source_dataset"
                ],
                "top_source_weight": float(
                    top["weight"]
                ),
            }
            target_rows.append(result)
            run_target_rows.append(result)

        summary_rows.append(
            {
                "run_dir": str(run_dir),
                "method": method,
                "scenario": config["scenario"],
                "seed": config["seed"],
                "graph_alpha": config[
                    "graph_alpha"
                ],
                "graph_lambda": config[
                    "graph_lambda"
                ],
                "adapter_rank": config_value(
                    config,
                    "adapter_rank",
                    0,
                ),
                "adapter_gamma": config_value(
                    config,
                    "adapter_gamma",
                    0.0,
                ),
                "selected_round": selected_round,
                "mean_self_weight": mean(
                    float(row["self_weight"])
                    for row in run_target_rows
                ),
                "mean_off_diagonal_mass": mean(
                    float(
                        row[
                            "off_diagonal_mass"
                        ]
                    )
                    for row in run_target_rows
                ),
                "mean_route_entropy": mean(
                    float(
                        row[
                            "normalized_entropy"
                        ]
                    )
                    for row in run_target_rows
                ),
                "mean_effective_neighbors": mean(
                    float(
                        row[
                            "effective_neighbors"
                        ]
                    )
                    for row in run_target_rows
                ),
                "mean_positive_edge_count": mean(
                    float(
                        row[
                            "positive_edge_count"
                        ]
                    )
                    for row in run_target_rows
                ),
                "mean_weighted_similarity": mean(
                    float(
                        row[
                            "weighted_similarity"
                        ]
                    )
                    for row in run_target_rows
                ),
                (
                    "mean_same_homophily_"
                    "regime_mass"
                ): mean(
                    float(
                        row[
                            (
                                "same_homophily_"
                                "regime_mass"
                            )
                        ]
                    )
                    for row in run_target_rows
                ),
            }
        )

    if not summary_rows:
        raise SystemExit(
            "No complete collaboration-graph runs "
            f"found for methods="
            f"{sorted(requested_methods)}"
        )

    output = Path(args.output_dir)
    write_csv(
        output
        / "fedsla_xn_graph_route_summary.csv",
        summary_rows,
    )
    write_csv(
        output
        / "fedsla_xn_graph_route_targets.csv",
        target_rows,
    )
    write_csv(
        output
        / "fedsla_xn_graph_route_edges.csv",
        edge_rows,
    )

    print(
        "\n=== COLLABORATION ROUTES "
        "AT VALIDATION-SELECTED ROUND ==="
    )
    for row in summary_rows:
        print(
            f"{str(row['scenario']):8s} "
            f"seed={int(row['seed'])} "
            f"alpha="
            f"{float(row['graph_alpha']):.6g} "
            f"lambda="
            f"{float(row['graph_lambda']):.6g} "
            f"round="
            f"{int(row['selected_round'])} "
            f"self="
            f"{float(row['mean_self_weight']):.3f} "
            f"neff="
            f"{float(row['mean_effective_neighbors']):.2f} "
            f"same-regime="
            f"{float(row['mean_same_homophily_regime_mass']):.3f}"
        )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
