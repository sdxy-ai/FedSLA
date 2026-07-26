#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd


def discover(patterns: Sequence[str]) -> List[Path]:
    result = set()
    for pattern in patterns:
        for raw in glob.glob(pattern):
            path = Path(raw)
            if (
                path.is_dir()
                and (path / "config.json").is_file()
                and (path / "metrics.csv").is_file()
                and (path / "joint_spectral_routes.csv").is_file()
                and (path / "task_demand_summaries.csv").is_file()
                and (path / "gate_decisions.csv").is_file()
            ):
                result.add(path.resolve())
    return sorted(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        default="results/fedsla_scr_v2_mechanism_analysis",
    )
    arguments = parser.parse_args()

    run_rows = []
    client_rows = []

    for root in discover(arguments.patterns):
        config = json.loads(
            (root / "config.json").read_text(
                encoding="utf-8"
            )
        )
        if config.get("method") != "fedsla_scr_v2":
            continue
        metrics = pd.read_csv(root / "metrics.csv")
        routes = pd.read_csv(
            root / "joint_spectral_routes.csv"
        )
        tasks = pd.read_csv(
            root / "task_demand_summaries.csv"
        )
        gates = pd.read_csv(root / "gate_decisions.csv")

        selected = metrics.sort_values(
            ["mean_val_macro_f1", "round"],
            ascending=[False, True],
        ).iloc[0]
        selected_round = int(selected["round"])
        route_rows = routes[
            routes["applies_to_round"] == selected_round
        ].copy()
        if route_rows.empty and selected_round == 0:
            route_rows = routes[
                routes["route_built_round"] == 0
            ].copy()
        task_round = max(0, selected_round - 1)
        task_rows = tasks[tasks["round"] == task_round].copy()
        gate_rows = gates[gates["round"] == selected_round].copy()

        if route_rows.empty:
            raise RuntimeError(
                f"No route applying to selected round for {root}"
            )

        target_stats = []
        for target, group in route_rows.groupby(
            "target_client_id"
        ):
            weights = group["joint_route_weight"].to_numpy(
                dtype=float
            )
            structure_weights = group[
                "structure_only_weight"
            ].to_numpy(dtype=float)
            same_mass = float(
                group.loc[
                    group[
                        "same_homophily_regime_diagnostic"
                    ]
                    == 1,
                    "joint_route_weight",
                ].sum()
            )
            target_stats.append(
                {
                    "target_client_id": int(target),
                    "dataset": group[
                        "target_dataset"
                    ].iloc[0],
                    "self_weight": float(
                        group.loc[
                            group["is_self"] == 1,
                            "joint_route_weight",
                        ].iloc[0]
                    ),
                    "effective_neighbors": float(
                        1.0 / np.maximum(
                            np.square(weights).sum(),
                            1e-12,
                        )
                    ),
                    "route_l1_from_structure": float(
                        np.abs(
                            weights - structure_weights
                        ).sum()
                    ),
                    "same_regime_mass_diagnostic": same_mass,
                    "mean_task_jsd_to_sources": float(
                        group["task_jsd"].mean()
                    ),
                }
            )

        task_by_client = {
            int(row.client_id): row
            for _, row in task_rows.iterrows()
        }
        gate_by_client = {
            int(row.client_id): row
            for _, row in gate_rows.iterrows()
        }
        for row in target_stats:
            client_id = row["target_client_id"]
            task = task_by_client.get(client_id)
            gate = gate_by_client.get(client_id)
            client_rows.append(
                {
                    "run_dir": str(root),
                    "scenario": config["scenario"],
                    "seed": config["seed"],
                    "selected_round": selected_round,
                    **row,
                    "task_entropy": (
                        float(task.task_entropy)
                        if task is not None
                        else float("nan")
                    ),
                    "task_order_centroid": (
                        float(task.task_order_centroid)
                        if task is not None
                        else float("nan")
                    ),
                    "task_positive_mass": (
                        float(task.positive_mass)
                        if task is not None
                        else float("nan")
                    ),
                    "gate_accepted": (
                        int(gate.accepted)
                        if gate is not None
                        else 0
                    ),
                    "gate_lcb": (
                        float(gate.calibration_lcb)
                        if gate is not None
                        else float("nan")
                    ),
                    "gate_test_gain_diagnostic": (
                        float(
                            gate[
                                "candidate_test_macro_f1_gain_diagnostic"
                            ]
                        )
                        if gate is not None
                        else float("nan")
                    ),
                }
            )

        run_rows.append(
            {
                "run_dir": str(root),
                "scenario": config["scenario"],
                "seed": config["seed"],
                "selected_round": selected_round,
                "selected_val_macro_f1": float(
                    selected["mean_val_macro_f1"]
                ),
                "test_macro_f1_diagnostic": float(
                    selected["mean_test_macro_f1"]
                ),
                "gate_accept_rate": float(
                    selected["gate_accept_rate"]
                ),
                "false_accept_rate_diagnostic": float(
                    selected[
                        "false_accept_rate_diagnostic"
                    ]
                ),
                "task_active": int(selected["task_active"]),
                "median_task_jsd": float(
                    selected["median_task_jsd"]
                ),
                "task_temperature": float(
                    selected["task_temperature"]
                ),
                "mean_route_l1_from_structure": float(
                    selected[
                        "mean_route_l1_from_structure"
                    ]
                ),
                "mean_self_weight": float(
                    selected["mean_self_weight"]
                ),
                "mean_effective_neighbors": float(
                    selected["mean_effective_neighbors"]
                ),
                "mean_same_regime_mass_diagnostic": float(
                    np.mean(
                        [
                            row[
                                "same_regime_mass_diagnostic"
                            ]
                            for row in target_stats
                        ]
                    )
                ),
            }
        )

    if not run_rows:
        raise SystemExit("No complete FedSLA-SCR-v2 runs")

    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_frame = pd.DataFrame(run_rows)
    client_frame = pd.DataFrame(client_rows)
    run_frame.to_csv(
        output / "fedsla_scr_v2_mechanism_runs.csv",
        index=False,
    )
    client_frame.to_csv(
        output / "fedsla_scr_v2_mechanism_clients.csv",
        index=False,
    )
    summary = run_frame.groupby(
        "scenario",
        as_index=False,
    ).mean(numeric_only=True)
    summary.to_csv(
        output / "fedsla_scr_v2_mechanism_summary.csv",
        index=False,
    )

    print("\n=== FEDSLA-SCR-V2 MECHANISM ===")
    print(summary.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
