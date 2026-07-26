#!/usr/bin/env python3
"""Final Ditto-Core vs Shared-Cheb analysis (v2)."""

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
    found = set()
    for pattern in patterns:
        for raw in glob.glob(pattern, recursive=True):
            path = Path(raw)
            if path.is_dir():
                found.add(path.resolve())
    return sorted(found)


def read_positive_int(
    row: Mapping[str, str],
    *fields: str,
) -> int:
    for field in fields:
        raw = row.get(field, "")
        if raw not in ("", None):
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
        row for row in clients
        if int(row["round"]) == selected_round
    ]
    if not endpoint:
        raise RuntimeError(f"No endpoint clients: {path}")

    shared_core_params = read_positive_int(
        endpoint[0],
        "shared_core_params",
        "upload_params",
    )
    if shared_core_params <= 0:
        shared_core_params = read_positive_int(
            best,
            "shared_core_params",
            "round_upload_params",
        )

    return {
        "run_dir": str(path),
        "scenario": str(config["scenario"]),
        "seed": int(config["seed"]),
        "method": str(config.get("method", endpoint[0]["method"])),
        "ditto_lambda": (
            float(config["ditto_lambda"])
            if "ditto_lambda" in config
            else None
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
        "personalized_core_params": read_positive_int(
            endpoint[0],
            "personalized_core_params",
        ),
        "shared_core_params": int(shared_core_params),
        "clients": endpoint,
    }


def safe_std(values: List[float]) -> float:
    return float(stdev(values)) if len(values) >= 2 else 0.0


def bootstrap(
    rows: List[Dict[str, object]],
    samples: int,
    seed: int,
) -> Tuple[float, float]:
    groups: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        groups[int(row["seed"])].append(float(row["gain"]))
    ids = sorted(groups)
    rng = np.random.default_rng(seed)
    values = np.empty(samples)
    for index in range(samples):
        sampled = rng.choice(ids, size=len(ids), replace=True)
        gains: List[float] = []
        for group_id in sampled:
            gains.extend(groups[int(group_id)])
        values[index] = np.mean(gains)
    low, high = np.quantile(values, [0.025, 0.975])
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


def unique_index(
    runs: List[Dict[str, object]],
    label: str,
) -> Dict[Tuple[str, int], Dict[str, object]]:
    result: Dict[Tuple[str, int], Dict[str, object]] = {}
    for run in runs:
        key = (str(run["scenario"]), int(run["seed"]))
        if key in result:
            raise RuntimeError(f"Duplicate {label} run: {key}")
        result[key] = run
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ditto", nargs="+", required=True)
    parser.add_argument("--shared", nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        default="results/ditto_core_final_analysis_v2",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260724)
    args = parser.parse_args()

    ditto_runs = [
        load_run(path) for path in discover(args.ditto)
    ]
    shared_runs = [
        load_run(path) for path in discover(args.shared)
    ]
    ditto_runs = [
        run for run in ditto_runs if run["method"] == "ditto"
    ]
    shared_runs = [
        run for run in shared_runs if run["method"] == "shared"
    ]
    if not ditto_runs or not shared_runs:
        raise SystemExit("Missing Ditto or Shared runs")

    scenario_lambdas: Dict[str, set] = defaultdict(set)
    scenario_core_params: Dict[str, set] = defaultdict(set)
    for run in ditto_runs:
        scenario = str(run["scenario"])
        scenario_lambdas[scenario].add(
            float(run["ditto_lambda"])
        )
        if int(run["shared_core_params"]) > 0:
            scenario_core_params[scenario].add(
                int(run["shared_core_params"])
            )

    invalid = {
        scenario: sorted(values)
        for scenario, values in scenario_lambdas.items()
        if len(values) != 1
    }
    if invalid:
        raise RuntimeError(
            "Exactly one selected Ditto lambda is required per scenario: "
            f"{invalid}"
        )

    for run in shared_runs:
        if int(run["shared_core_params"]) <= 0:
            values = scenario_core_params.get(str(run["scenario"]), set())
            if len(values) != 1:
                raise RuntimeError(
                    "Cannot infer Shared-Cheb core parameter count for "
                    f"{run['scenario']}"
                )
            run["shared_core_params"] = next(iter(values))

    ditto_index = unique_index(ditto_runs, "Ditto")
    shared_index = unique_index(shared_runs, "Shared")
    if set(ditto_index) != set(shared_index):
        raise RuntimeError("Ditto and Shared scenario/seed keys differ")

    endpoint_rows: List[Dict[str, object]] = []
    paired_rows: List[Dict[str, object]] = []
    seed_pair_rows: List[Dict[str, object]] = []

    for key in sorted(ditto_index):
        run = ditto_index[key]
        shared = shared_index[key]

        endpoint_rows.extend(
            [
                {
                    "scenario": run["scenario"],
                    "method": "ditto",
                    "seed": run["seed"],
                    "ditto_lambda": run["ditto_lambda"],
                    "selected_round": run["selected_round"],
                    "selected_val_macro_f1": run[
                        "selected_val_macro_f1"
                    ],
                    "endpoint_test_macro_f1": run[
                        "endpoint_test_macro_f1"
                    ],
                    "worst_test_macro_f1": run[
                        "worst_test_macro_f1"
                    ],
                    "personalized_core_params": run[
                        "personalized_core_params"
                    ],
                    "shared_core_params": run[
                        "shared_core_params"
                    ],
                    "run_dir": run["run_dir"],
                },
                {
                    "scenario": shared["scenario"],
                    "method": "shared",
                    "seed": shared["seed"],
                    "ditto_lambda": "",
                    "selected_round": shared["selected_round"],
                    "selected_val_macro_f1": shared[
                        "selected_val_macro_f1"
                    ],
                    "endpoint_test_macro_f1": shared[
                        "endpoint_test_macro_f1"
                    ],
                    "worst_test_macro_f1": shared[
                        "worst_test_macro_f1"
                    ],
                    "personalized_core_params": 0,
                    "shared_core_params": shared[
                        "shared_core_params"
                    ],
                    "run_dir": shared["run_dir"],
                },
            ]
        )

        seed_pair_rows.append(
            {
                "scenario": key[0],
                "seed": key[1],
                "ditto_lambda": run["ditto_lambda"],
                "ditto_endpoint_test_macro_f1": run[
                    "endpoint_test_macro_f1"
                ],
                "shared_endpoint_test_macro_f1": shared[
                    "endpoint_test_macro_f1"
                ],
                "endpoint_gain": float(
                    run["endpoint_test_macro_f1"]
                ) - float(shared["endpoint_test_macro_f1"]),
                "ditto_worst_test_macro_f1": run[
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

        shared_clients = {
            int(row["client_id"]): row
            for row in shared["clients"]
        }
        ditto_clients = {
            int(row["client_id"]): row
            for row in run["clients"]
        }
        if set(shared_clients) != set(ditto_clients):
            raise RuntimeError(f"Client mismatch: {key}")
        for client_id in sorted(shared_clients):
            left = float(
                ditto_clients[client_id]["test_macro_f1"]
            )
            right = float(
                shared_clients[client_id]["test_macro_f1"]
            )
            paired_rows.append(
                {
                    "scenario": key[0],
                    "seed": key[1],
                    "client_id": client_id,
                    "dataset": ditto_clients[client_id]["dataset"],
                    "ditto_lambda": run["ditto_lambda"],
                    "ditto_test_macro_f1": left,
                    "shared_test_macro_f1": right,
                    "gain": left - right,
                }
            )

    summary_rows: List[Dict[str, object]] = []
    grouped: Dict[
        Tuple[str, str],
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in endpoint_rows:
        grouped[
            (str(row["scenario"]), str(row["method"]))
        ].append(row)

    for (scenario, method), rows in sorted(grouped.items()):
        endpoint = [
            float(row["endpoint_test_macro_f1"])
            for row in rows
        ]
        worst = [
            float(row["worst_test_macro_f1"])
            for row in rows
        ]
        summary_rows.append(
            {
                "scenario": scenario,
                "method": method,
                "seed_count": len(rows),
                "mean_endpoint_test_macro_f1": mean(endpoint),
                "std_endpoint_test_macro_f1": safe_std(endpoint),
                "mean_worst_test_macro_f1": mean(worst),
                "std_worst_test_macro_f1": safe_std(worst),
                "mean_selected_round": mean(
                    float(row["selected_round"])
                    for row in rows
                ),
                "personalized_core_params": int(
                    rows[0]["personalized_core_params"]
                ),
                "shared_core_params": int(
                    rows[0]["shared_core_params"]
                ),
            }
        )

    comparison_rows: List[Dict[str, object]] = []
    by_scenario: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    seed_by_scenario: Dict[
        str,
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in paired_rows:
        by_scenario[str(row["scenario"])].append(row)
    for row in seed_pair_rows:
        seed_by_scenario[str(row["scenario"])].append(row)

    for scenario, rows in sorted(by_scenario.items()):
        gains = [float(row["gain"]) for row in rows]
        low, high = bootstrap(
            rows,
            args.bootstrap_samples,
            args.bootstrap_seed,
        )
        seed_groups: Dict[int, List[float]] = defaultdict(list)
        for row in rows:
            seed_groups[int(row["seed"])].append(
                float(row["gain"])
            )
        per_seed_min_client_gain = {
            seed: min(values)
            for seed, values in seed_groups.items()
        }
        paired_seed_rows = seed_by_scenario[scenario]
        endpoint_gains = [
            float(row["endpoint_gain"])
            for row in paired_seed_rows
        ]
        worst_metric_gains = [
            float(row["worst_client_macro_f1_gain"])
            for row in paired_seed_rows
        ]

        comparison_rows.append(
            {
                "scenario": scenario,
                "comparison": "Ditto-Core - Shared-Cheb",
                "observation_count": len(rows),
                "seed_count": len(seed_groups),
                "mean_gain": mean(gains),
                "median_gain": median(gains),
                "positive_client_seed_rate": mean(
                    1.0 if value > 0 else 0.0
                    for value in gains
                ),
                "nonnegative_client_seed_rate": mean(
                    1.0 if value >= 0 else 0.0
                    for value in gains
                ),
                "positive_seed_count": sum(
                    1 for value in endpoint_gains if value > 0.0
                ),
                "cluster_bootstrap_ci95_low": low,
                "cluster_bootstrap_ci95_high": high,
                "mean_seed_endpoint_gain": mean(endpoint_gains),
                "std_seed_endpoint_gain": safe_std(endpoint_gains),
                "mean_worst_client_macro_f1_gain": mean(
                    worst_metric_gains
                ),
                "std_worst_client_macro_f1_gain": safe_std(
                    worst_metric_gains
                ),
                "positive_worst_client_seed_count": sum(
                    1 for value in worst_metric_gains if value > 0.0
                ),
                "mean_per_seed_min_client_gain": mean(
                    per_seed_min_client_gain.values()
                ),
                "minimum_client_seed_gain": min(gains),
            }
        )

    output = Path(args.output_dir)
    write_csv(
        output / "ditto_core_run_endpoints.csv",
        endpoint_rows,
    )
    write_csv(
        output / "ditto_core_method_summary.csv",
        summary_rows,
    )
    write_csv(
        output / "ditto_core_seed_paired.csv",
        seed_pair_rows,
    )
    write_csv(
        output / "ditto_core_client_paired.csv",
        paired_rows,
    )
    write_csv(
        output / "ditto_core_paired_comparison.csv",
        comparison_rows,
    )

    print("\n=== METHOD SUMMARY ===")
    for row in summary_rows:
        print(
            f"{row['scenario']:8s} {row['method']:8s} "
            f"n={int(row['seed_count'])} "
            f"endpoint={float(row['mean_endpoint_test_macro_f1']):.6f} "
            f"worst={float(row['mean_worst_test_macro_f1']):.6f} "
            f"personal={int(row['personalized_core_params'])} "
            f"core={int(row['shared_core_params'])}"
        )
    print("\n=== PAIRED COMPARISON ===")
    for row in comparison_rows:
        print(
            f"{row['scenario']:8s} "
            f"mean={float(row['mean_gain']):+.6f} "
            f"worst_metric="
            f"{float(row['mean_worst_client_macro_f1_gain']):+.6f} "
            f"positive={float(row['positive_client_seed_rate']):.3f} "
            f"CI95=[{float(row['cluster_bootstrap_ci95_low']):+.6f}, "
            f"{float(row['cluster_bootstrap_ci95_high']):+.6f}]"
        )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
