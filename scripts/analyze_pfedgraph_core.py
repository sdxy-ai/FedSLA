#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def discover(patterns: Sequence[str]) -> List[Path]:
    result = set()
    for pattern in patterns:
        for raw in glob.glob(pattern, recursive=True):
            path = Path(raw)
            if path.is_dir():
                result.add(path.resolve())
    return sorted(result)


def safe_std(values: List[float]) -> float:
    return float(stdev(values)) if len(values) >= 2 else 0.0


def positive_int(
    row: Mapping[str, str],
    *fields: str,
) -> int:
    for field in fields:
        raw = row.get(field, "")
        try:
            value = int(float(raw))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0


def load_run(path: Path) -> Dict[str, object]:
    config = json.loads(
        (path / "config.json").read_text(encoding="utf-8")
    )
    metrics = read_csv(path / "metrics.csv")
    clients = read_csv(path / "client_metrics.csv")
    if not metrics or not clients:
        raise RuntimeError(f"Empty run: {path}")
    best = sorted(
        metrics,
        key=lambda row: (
            -float(row["mean_val_macro_f1"]),
            int(row["round"]),
        ),
    )[0]
    selected_round = int(best["round"])
    endpoint = [
        row
        for row in clients
        if int(row["round"]) == selected_round
    ]
    if not endpoint:
        raise RuntimeError(f"No endpoint clients: {path}")

    method = str(config.get("method", endpoint[0]["method"]))
    core_params = positive_int(
        endpoint[0],
        "shared_core_params",
        "upload_params",
    )
    return {
        "run_dir": str(path),
        "scenario": str(config["scenario"]),
        "seed": int(config["seed"]),
        "method": method,
        "graph_alpha": (
            float(config["graph_alpha"])
            if "graph_alpha" in config
            else None
        ),
        "graph_lambda": (
            float(config["graph_lambda"])
            if "graph_lambda" in config
            else None
        ),
        "similarity_source": (
            str(config["similarity_source"])
            if "similarity_source" in config
            else ""
        ),
        "selected_round": selected_round,
        "selected_val_macro_f1": float(
            best["mean_val_macro_f1"]
        ),
        "endpoint_test_macro_f1": mean(
            float(row["test_macro_f1"]) for row in endpoint
        ),
        "worst_test_macro_f1": min(
            float(row["test_macro_f1"]) for row in endpoint
        ),
        "mean_self_weight": (
            float(best["mean_self_weight"])
            if "mean_self_weight" in best
            else float("nan")
        ),
        "mean_effective_neighbors": (
            float(best["mean_effective_neighbors"])
            if "mean_effective_neighbors" in best
            else float("nan")
        ),
        "personalized_core_params": positive_int(
            endpoint[0],
            "personalized_core_params",
        ),
        "shared_core_params": core_params,
        "clients": endpoint,
    }


def unique_index(
    runs: List[Dict[str, object]],
    label: str,
) -> Dict[Tuple[str, int], Dict[str, object]]:
    result = {}
    for run in runs:
        key = (str(run["scenario"]), int(run["seed"]))
        if key in result:
            raise RuntimeError(f"Duplicate {label} run: {key}")
        result[key] = run
    return result


def cluster_bootstrap(
    rows: List[Dict[str, object]],
    samples: int,
    seed: int,
) -> Tuple[float, float]:
    groups: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        groups[int(row["seed"])].append(float(row["gain"]))
    ids = sorted(groups)
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples)
    for index in range(samples):
        selected = rng.choice(ids, size=len(ids), replace=True)
        values: List[float] = []
        for group_id in selected:
            values.extend(groups[int(group_id)])
        estimates[index] = np.mean(values)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pfedgraph", nargs="+", required=True)
    parser.add_argument("--shared", nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        default="results/pfedgraph_core_final_analysis",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260724)
    args = parser.parse_args()

    pfedgraph_runs = [
        load_run(path) for path in discover(args.pfedgraph)
    ]
    shared_runs = [
        load_run(path) for path in discover(args.shared)
    ]
    pfedgraph_runs = [
        run
        for run in pfedgraph_runs
        if run["method"] == "pfedgraph"
    ]
    shared_runs = [
        run for run in shared_runs if run["method"] == "shared"
    ]
    if not pfedgraph_runs or not shared_runs:
        raise SystemExit("Missing pFedGraph or Shared runs")

    scenario_hparams: Dict[str, set] = defaultdict(set)
    scenario_core_params: Dict[str, set] = defaultdict(set)
    for run in pfedgraph_runs:
        scenario = str(run["scenario"])
        scenario_hparams[scenario].add(
            (
                float(run["graph_alpha"]),
                float(run["graph_lambda"]),
                str(run["similarity_source"]),
            )
        )
        if int(run["shared_core_params"]) > 0:
            scenario_core_params[scenario].add(
                int(run["shared_core_params"])
            )
    invalid = {
        scenario: sorted(values)
        for scenario, values in scenario_hparams.items()
        if len(values) != 1
    }
    if invalid:
        raise RuntimeError(
            "Pass exactly one selected pFedGraph setting "
            f"per scenario: {invalid}"
        )

    for run in shared_runs:
        if int(run["shared_core_params"]) <= 0:
            values = scenario_core_params[str(run["scenario"])]
            if len(values) != 1:
                raise RuntimeError(
                    "Cannot infer Shared-Cheb core params"
                )
            run["shared_core_params"] = next(iter(values))

    pfedgraph_index = unique_index(
        pfedgraph_runs,
        "pFedGraph",
    )
    shared_index = unique_index(shared_runs, "Shared")
    if set(pfedgraph_index) != set(shared_index):
        raise RuntimeError(
            "pFedGraph and Shared scenario/seed keys differ"
        )

    endpoint_rows: List[Dict[str, object]] = []
    client_rows: List[Dict[str, object]] = []
    seed_rows: List[Dict[str, object]] = []

    for key in sorted(pfedgraph_index):
        run = pfedgraph_index[key]
        shared = shared_index[key]
        for item in (run, shared):
            endpoint_rows.append(
                {
                    "scenario": item["scenario"],
                    "method": item["method"],
                    "seed": item["seed"],
                    "graph_alpha": (
                        item["graph_alpha"]
                        if item["method"] == "pfedgraph"
                        else ""
                    ),
                    "graph_lambda": (
                        item["graph_lambda"]
                        if item["method"] == "pfedgraph"
                        else ""
                    ),
                    "similarity_source": (
                        item["similarity_source"]
                        if item["method"] == "pfedgraph"
                        else ""
                    ),
                    "selected_round": item["selected_round"],
                    "selected_val_macro_f1": item[
                        "selected_val_macro_f1"
                    ],
                    "endpoint_test_macro_f1": item[
                        "endpoint_test_macro_f1"
                    ],
                    "worst_test_macro_f1": item[
                        "worst_test_macro_f1"
                    ],
                    "mean_self_weight": item[
                        "mean_self_weight"
                    ],
                    "mean_effective_neighbors": item[
                        "mean_effective_neighbors"
                    ],
                    "personalized_core_params": item[
                        "personalized_core_params"
                    ],
                    "shared_core_params": item[
                        "shared_core_params"
                    ],
                    "run_dir": item["run_dir"],
                }
            )

        seed_rows.append(
            {
                "scenario": key[0],
                "seed": key[1],
                "graph_alpha": run["graph_alpha"],
                "graph_lambda": run["graph_lambda"],
                "pfedgraph_endpoint_test_macro_f1": run[
                    "endpoint_test_macro_f1"
                ],
                "shared_endpoint_test_macro_f1": shared[
                    "endpoint_test_macro_f1"
                ],
                "endpoint_gain": float(
                    run["endpoint_test_macro_f1"]
                ) - float(shared["endpoint_test_macro_f1"]),
                "pfedgraph_worst_test_macro_f1": run[
                    "worst_test_macro_f1"
                ],
                "shared_worst_test_macro_f1": shared[
                    "worst_test_macro_f1"
                ],
                "worst_client_macro_f1_gain": float(
                    run["worst_test_macro_f1"]
                ) - float(shared["worst_test_macro_f1"]),
            }
        )

        left_clients = {
            int(row["client_id"]): row
            for row in run["clients"]
        }
        right_clients = {
            int(row["client_id"]): row
            for row in shared["clients"]
        }
        if set(left_clients) != set(right_clients):
            raise RuntimeError(f"Client mismatch: {key}")
        for client_id in sorted(left_clients):
            left = float(
                left_clients[client_id]["test_macro_f1"]
            )
            right = float(
                right_clients[client_id]["test_macro_f1"]
            )
            client_rows.append(
                {
                    "scenario": key[0],
                    "seed": key[1],
                    "client_id": client_id,
                    "dataset": left_clients[client_id][
                        "dataset"
                    ],
                    "graph_alpha": run["graph_alpha"],
                    "graph_lambda": run["graph_lambda"],
                    "pfedgraph_test_macro_f1": left,
                    "shared_test_macro_f1": right,
                    "gain": left - right,
                }
            )

    summary_groups: Dict[
        Tuple[str, str],
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in endpoint_rows:
        summary_groups[
            (str(row["scenario"]), str(row["method"]))
        ].append(row)

    summary_rows: List[Dict[str, object]] = []
    for key, rows in sorted(summary_groups.items()):
        endpoints = [
            float(row["endpoint_test_macro_f1"])
            for row in rows
        ]
        worst = [
            float(row["worst_test_macro_f1"])
            for row in rows
        ]
        summary_rows.append(
            {
                "scenario": key[0],
                "method": key[1],
                "seed_count": len(rows),
                "mean_endpoint_test_macro_f1": mean(
                    endpoints
                ),
                "std_endpoint_test_macro_f1": safe_std(
                    endpoints
                ),
                "mean_worst_test_macro_f1": mean(worst),
                "std_worst_test_macro_f1": safe_std(worst),
                "mean_selected_round": mean(
                    float(row["selected_round"])
                    for row in rows
                ),
                "mean_self_weight": mean(
                    float(row["mean_self_weight"])
                    for row in rows
                    if not np.isnan(
                        float(row["mean_self_weight"])
                    )
                )
                if key[1] == "pfedgraph"
                else float("nan"),
                "mean_effective_neighbors": mean(
                    float(
                        row["mean_effective_neighbors"]
                    )
                    for row in rows
                    if not np.isnan(
                        float(
                            row[
                                "mean_effective_neighbors"
                            ]
                        )
                    )
                )
                if key[1] == "pfedgraph"
                else float("nan"),
                "personalized_core_params": int(
                    rows[0]["personalized_core_params"]
                ),
                "shared_core_params": int(
                    rows[0]["shared_core_params"]
                ),
            }
        )

    comparison_rows: List[Dict[str, object]] = []
    by_scenario: Dict[str, List[Dict[str, object]]] = (
        defaultdict(list)
    )
    seed_by_scenario: Dict[
        str,
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in client_rows:
        by_scenario[str(row["scenario"])].append(row)
    for row in seed_rows:
        seed_by_scenario[str(row["scenario"])].append(row)

    for scenario, rows in sorted(by_scenario.items()):
        gains = [float(row["gain"]) for row in rows]
        low, high = cluster_bootstrap(
            rows,
            args.bootstrap_samples,
            args.bootstrap_seed,
        )
        seeds = seed_by_scenario[scenario]
        endpoint_gains = [
            float(row["endpoint_gain"]) for row in seeds
        ]
        worst_gains = [
            float(row["worst_client_macro_f1_gain"])
            for row in seeds
        ]
        seed_groups: Dict[int, List[float]] = defaultdict(list)
        for row in rows:
            seed_groups[int(row["seed"])].append(
                float(row["gain"])
            )
        comparison_rows.append(
            {
                "scenario": scenario,
                "comparison": "pFedGraph-Core - Shared-Cheb",
                "observation_count": len(rows),
                "seed_count": len(seeds),
                "mean_gain": mean(gains),
                "median_gain": median(gains),
                "positive_client_seed_rate": mean(
                    1.0 if value > 0.0 else 0.0
                    for value in gains
                ),
                "nonnegative_client_seed_rate": mean(
                    1.0 if value >= 0.0 else 0.0
                    for value in gains
                ),
                "positive_seed_count": sum(
                    value > 0.0 for value in endpoint_gains
                ),
                "cluster_bootstrap_ci95_low": low,
                "cluster_bootstrap_ci95_high": high,
                "mean_seed_endpoint_gain": mean(
                    endpoint_gains
                ),
                "std_seed_endpoint_gain": safe_std(
                    endpoint_gains
                ),
                "mean_worst_client_macro_f1_gain": mean(
                    worst_gains
                ),
                "std_worst_client_macro_f1_gain": safe_std(
                    worst_gains
                ),
                "positive_worst_client_seed_count": sum(
                    value > 0.0 for value in worst_gains
                ),
                "mean_per_seed_min_client_gain": mean(
                    min(values)
                    for values in seed_groups.values()
                ),
                "minimum_client_seed_gain": min(gains),
            }
        )

    output = Path(args.output_dir)
    write_csv(
        output / "pfedgraph_core_run_endpoints.csv",
        endpoint_rows,
    )
    write_csv(
        output / "pfedgraph_core_method_summary.csv",
        summary_rows,
    )
    write_csv(
        output / "pfedgraph_core_seed_paired.csv",
        seed_rows,
    )
    write_csv(
        output / "pfedgraph_core_client_paired.csv",
        client_rows,
    )
    write_csv(
        output / "pfedgraph_core_paired_comparison.csv",
        comparison_rows,
    )

    print("\n=== METHOD SUMMARY ===")
    for row in summary_rows:
        print(
            f"{row['scenario']:8s} "
            f"{row['method']:10s} "
            f"n={int(row['seed_count'])} "
            f"endpoint="
            f"{float(row['mean_endpoint_test_macro_f1']):.6f} "
            f"worst="
            f"{float(row['mean_worst_test_macro_f1']):.6f} "
            f"personal="
            f"{int(row['personalized_core_params'])}"
        )
    print("\n=== PAIRED COMPARISON ===")
    for row in comparison_rows:
        print(
            f"{row['scenario']:8s} "
            f"mean={float(row['mean_gain']):+.6f} "
            f"worst_metric="
            f"{float(row['mean_worst_client_macro_f1_gain']):+.6f} "
            f"positive="
            f"{float(row['positive_client_seed_rate']):.3f} "
            f"CI95=["
            f"{float(row['cluster_bootstrap_ci95_low']):+.6f}, "
            f"{float(row['cluster_bootstrap_ci95_high']):+.6f}]"
        )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
