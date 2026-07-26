#!/usr/bin/env python3
"""Final FedProx-Core vs Shared-Cheb endpoint and paired analysis (v2).

Fixes relative to v1:
1. Shared-Cheb runs are grouped by (scenario, method), not by a NaN mu key.
2. Shared-Cheb shared-core parameter count is inferred from the matched
   FedProx-Core architecture when the legacy Shared logs store zero/missing.
3. Reports the actual paired gain in worst-client Macro-F1 per seed.
4. Separately reports the minimum individual client gain to avoid ambiguity.
"""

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


def load_run(run_dir: Path) -> Dict[str, object]:
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.csv"
    client_path = run_dir / "client_metrics.csv"
    if not (
        config_path.is_file()
        and metrics_path.is_file()
        and client_path.is_file()
    ):
        raise RuntimeError(f"Incomplete run: {run_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = read_csv(metrics_path)
    clients = read_csv(client_path)
    if not metrics or not clients:
        raise RuntimeError(f"Empty metrics/client rows: {run_dir}")

    best = sorted(
        metrics,
        key=lambda row: (
            -float(row["mean_val_macro_f1"]),
            int(row["round"]),
        ),
    )[0]
    selected_round = int(best["round"])
    endpoint_clients = [
        row
        for row in clients
        if int(row["round"]) == selected_round
    ]
    if not endpoint_clients:
        raise RuntimeError(
            f"No client rows at selected round {selected_round}: {run_dir}"
        )

    method = str(config.get("method", endpoint_clients[0]["method"]))
    shared_core_params = read_positive_int(
        endpoint_clients[0],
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
        "run_dir": str(run_dir),
        "scenario": str(config["scenario"]),
        "seed": int(config["seed"]),
        "method": method,
        "fedprox_mu": (
            float(config["fedprox_mu"])
            if "fedprox_mu" in config
            else None
        ),
        "selected_round": selected_round,
        "selected_val_macro_f1": float(best["mean_val_macro_f1"]),
        "endpoint_test_macro_f1": mean(
            float(row["test_macro_f1"])
            for row in endpoint_clients
        ),
        "worst_test_macro_f1": min(
            float(row["test_macro_f1"])
            for row in endpoint_clients
        ),
        "shared_core_params": int(shared_core_params),
        "clients": endpoint_clients,
    }


def safe_std(values: List[float]) -> float:
    return float(stdev(values)) if len(values) >= 2 else 0.0


def cluster_bootstrap_ci(
    rows: List[Dict[str, object]],
    *,
    samples: int,
    seed: int,
) -> Tuple[float, float]:
    clusters: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        clusters[int(row["seed"])].append(float(row["gain"]))
    cluster_ids = sorted(clusters)
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.choice(
            cluster_ids,
            size=len(cluster_ids),
            replace=True,
        )
        values: List[float] = []
        for cluster_id in sampled:
            values.extend(clusters[int(cluster_id)])
        estimates[index] = float(np.mean(values))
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


def unique_index(
    runs: List[Dict[str, object]],
    label: str,
) -> Dict[Tuple[str, int], Dict[str, object]]:
    index: Dict[Tuple[str, int], Dict[str, object]] = {}
    for run in runs:
        key = (str(run["scenario"]), int(run["seed"]))
        if key in index:
            raise RuntimeError(
                f"Duplicate {label} run for {key}; pass narrower globs"
            )
        index[key] = run
    return index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fedprox", nargs="+", required=True)
    parser.add_argument("--shared", nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        default="results/fedprox_core_final_analysis_v2",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260724)
    args = parser.parse_args()

    fedprox_runs = [
        load_run(path) for path in discover(args.fedprox)
    ]
    shared_runs = [
        load_run(path) for path in discover(args.shared)
    ]
    fedprox_runs = [
        run for run in fedprox_runs if run["method"] == "fedprox"
    ]
    shared_runs = [
        run for run in shared_runs if run["method"] == "shared"
    ]
    if not fedprox_runs or not shared_runs:
        raise SystemExit("Missing FedProx or Shared runs")

    scenario_mus: Dict[str, set] = defaultdict(set)
    scenario_core_params: Dict[str, set] = defaultdict(set)
    for run in fedprox_runs:
        scenario = str(run["scenario"])
        scenario_mus[scenario].add(float(run["fedprox_mu"]))
        if int(run["shared_core_params"]) > 0:
            scenario_core_params[scenario].add(
                int(run["shared_core_params"])
            )

    invalid_mus = {
        scenario: sorted(values)
        for scenario, values in scenario_mus.items()
        if len(values) != 1
    }
    if invalid_mus:
        raise RuntimeError(
            "Exactly one selected FedProx mu is required per scenario: "
            f"{invalid_mus}"
        )
    invalid_params = {
        scenario: sorted(values)
        for scenario, values in scenario_core_params.items()
        if len(values) != 1
    }
    if invalid_params:
        raise RuntimeError(
            f"Inconsistent shared-core parameter counts: {invalid_params}"
        )

    # Legacy Shared-Cheb logs may store zero for this field. The architecture is
    # identical, so infer from the selected FedProx run in the same scenario.
    for run in shared_runs:
        if int(run["shared_core_params"]) <= 0:
            values = scenario_core_params.get(str(run["scenario"]), set())
            if len(values) != 1:
                raise RuntimeError(
                    "Cannot infer Shared-Cheb core parameter count for "
                    f"{run['scenario']}"
                )
            run["shared_core_params"] = next(iter(values))

    shared_index = unique_index(shared_runs, "Shared-Cheb")
    fedprox_index = unique_index(fedprox_runs, "FedProx")

    if set(fedprox_index) != set(shared_index):
        raise RuntimeError(
            "FedProx and Shared scenario/seed keys differ: "
            f"fedprox_only={sorted(set(fedprox_index)-set(shared_index))}, "
            f"shared_only={sorted(set(shared_index)-set(fedprox_index))}"
        )

    method_rows: List[Dict[str, object]] = []
    for run in shared_runs + fedprox_runs:
        method_rows.append(
            {
                "scenario": run["scenario"],
                "method": run["method"],
                "seed": run["seed"],
                "fedprox_mu": (
                    run["fedprox_mu"]
                    if run["method"] == "fedprox"
                    else ""
                ),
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
                "shared_core_params": run["shared_core_params"],
                "run_dir": run["run_dir"],
            }
        )

    client_rows: List[Dict[str, object]] = []
    seed_pair_rows: List[Dict[str, object]] = []

    for key in sorted(fedprox_index):
        fedprox_run = fedprox_index[key]
        shared_run = shared_index[key]
        seed_pair_rows.append(
            {
                "scenario": key[0],
                "seed": key[1],
                "fedprox_mu": fedprox_run["fedprox_mu"],
                "fedprox_endpoint_test_macro_f1": fedprox_run[
                    "endpoint_test_macro_f1"
                ],
                "shared_endpoint_test_macro_f1": shared_run[
                    "endpoint_test_macro_f1"
                ],
                "endpoint_gain": float(
                    fedprox_run["endpoint_test_macro_f1"]
                )
                - float(shared_run["endpoint_test_macro_f1"]),
                "fedprox_worst_test_macro_f1": fedprox_run[
                    "worst_test_macro_f1"
                ],
                "shared_worst_test_macro_f1": shared_run[
                    "worst_test_macro_f1"
                ],
                "worst_client_macro_f1_gain": float(
                    fedprox_run["worst_test_macro_f1"]
                )
                - float(shared_run["worst_test_macro_f1"]),
            }
        )

        shared_clients = {
            int(row["client_id"]): row
            for row in shared_run["clients"]
        }
        fedprox_clients = {
            int(row["client_id"]): row
            for row in fedprox_run["clients"]
        }
        if set(shared_clients) != set(fedprox_clients):
            raise RuntimeError(f"Client IDs differ for {key}")

        for client_id in sorted(shared_clients):
            left = fedprox_clients[client_id]
            right = shared_clients[client_id]
            fedprox_f1 = float(left["test_macro_f1"])
            shared_f1 = float(right["test_macro_f1"])
            client_rows.append(
                {
                    "scenario": key[0],
                    "seed": key[1],
                    "client_id": client_id,
                    "dataset": left["dataset"],
                    "fedprox_mu": fedprox_run["fedprox_mu"],
                    "fedprox_selected_round": fedprox_run[
                        "selected_round"
                    ],
                    "shared_selected_round": shared_run[
                        "selected_round"
                    ],
                    "fedprox_test_macro_f1": fedprox_f1,
                    "shared_test_macro_f1": shared_f1,
                    "gain": fedprox_f1 - shared_f1,
                }
            )

    summary_rows: List[Dict[str, object]] = []
    grouped_methods: Dict[
        Tuple[str, str],
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in method_rows:
        grouped_methods[
            (str(row["scenario"]), str(row["method"]))
        ].append(row)

    for (scenario, method), rows in sorted(grouped_methods.items()):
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
                "fedprox_mu": (
                    float(rows[0]["fedprox_mu"])
                    if method == "fedprox"
                    else ""
                ),
                "seed_count": len(rows),
                "mean_endpoint_test_macro_f1": mean(endpoint),
                "std_endpoint_test_macro_f1": safe_std(endpoint),
                "mean_worst_test_macro_f1": mean(worst),
                "std_worst_test_macro_f1": safe_std(worst),
                "mean_selected_round": mean(
                    float(row["selected_round"])
                    for row in rows
                ),
                "shared_core_params": int(
                    rows[0]["shared_core_params"]
                ),
            }
        )

    comparison_rows: List[Dict[str, object]] = []
    client_by_scenario: Dict[
        str,
        List[Dict[str, object]],
    ] = defaultdict(list)
    seed_by_scenario: Dict[
        str,
        List[Dict[str, object]],
    ] = defaultdict(list)
    for row in client_rows:
        client_by_scenario[str(row["scenario"])].append(row)
    for row in seed_pair_rows:
        seed_by_scenario[str(row["scenario"])].append(row)

    for scenario, rows in sorted(client_by_scenario.items()):
        gains = [float(row["gain"]) for row in rows]
        low, high = cluster_bootstrap_ci(
            rows,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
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
                "comparison": "FedProx-Core - Shared-Cheb",
                "observation_count": len(rows),
                "seed_count": len(seed_groups),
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

    output_dir = Path(args.output_dir)
    write_csv(
        output_dir / "fedprox_core_run_endpoints.csv",
        method_rows,
    )
    write_csv(
        output_dir / "fedprox_core_method_summary.csv",
        summary_rows,
    )
    write_csv(
        output_dir / "fedprox_core_seed_paired.csv",
        seed_pair_rows,
    )
    write_csv(
        output_dir / "fedprox_core_client_paired.csv",
        client_rows,
    )
    write_csv(
        output_dir / "fedprox_core_paired_comparison.csv",
        comparison_rows,
    )

    print("\n=== METHOD SUMMARY ===")
    for row in summary_rows:
        print(
            f"{row['scenario']:8s} "
            f"{row['method']:8s} "
            f"n={int(row['seed_count'])} "
            f"endpoint={float(row['mean_endpoint_test_macro_f1']):.6f} "
            f"worst={float(row['mean_worst_test_macro_f1']):.6f} "
            f"round={float(row['mean_selected_round']):.1f} "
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
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    main()
