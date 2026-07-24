#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


RUN_RE = re.compile(
    r"^(?P<prefix>.+)_r(?P<rank>\d+)_"
    r"(?P<scenario>webkb3|twitch6|mix6|mix10)_"
    r"always_(?P<rounds>\d+)r_seed_(?P<seed>\d+)$"
)


def discover(patterns: List[str]) -> List[Dict[str, object]]:
    rows = []
    seen = set()

    for pattern in patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            if not path.is_dir() or path in seen:
                continue
            match = RUN_RE.match(path.name)
            if match is None:
                continue
            seen.add(path)
            item = match.groupdict()
            rows.append(
                {
                    "path": path,
                    "rank": int(item["rank"]),
                    "scenario": item["scenario"],
                    "rounds": int(item["rounds"]),
                    "seed": int(item["seed"]),
                }
            )

    if not rows:
        raise RuntimeError(
            "No rank ablation runs matched. "
            "Expected prefix ending in _r1/_r2/_r4."
        )
    return rows


def best_round(frame: pd.DataFrame, column: str) -> int:
    ordered = frame.copy()
    ordered["_order"] = np.arange(len(ordered))
    return int(
        ordered.sort_values(
            [column, "_order"],
            ascending=[False, True],
        ).iloc[0]["round"]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    run_rows = []
    client_rows = []

    for record in discover(args.patterns):
        path = Path(record["path"])
        clients = pd.read_csv(path / "client_metrics.csv")
        per_round = (
            clients.groupby("round", as_index=False)
            .agg(
                mean_val_macro_f1=("val_macro_f1", "mean"),
                mean_test_macro_f1=("test_macro_f1", "mean"),
                mean_base_val_macro_f1=("base_val_macro_f1", "mean"),
            )
        )
        endpoint_round = best_round(per_round, "mean_val_macro_f1")
        base_round = best_round(per_round, "mean_base_val_macro_f1")

        endpoint = clients[
            clients["round"].astype(int).eq(endpoint_round)
        ].copy()
        paired = clients[
            clients["round"].astype(int).eq(base_round)
        ].copy()

        run_rows.append(
            {
                "scenario": record["scenario"],
                "rank": record["rank"],
                "seed": record["seed"],
                "rounds": record["rounds"],
                "endpoint_round": endpoint_round,
                "base_round": base_round,
                "endpoint_mean_test_macro_f1": float(
                    endpoint["test_macro_f1"].mean()
                ),
                "endpoint_worst_test_macro_f1": float(
                    endpoint["test_macro_f1"].min()
                ),
                "paired_gain_mean": float(
                    paired["test_macro_f1_gain"].mean()
                ),
                "paired_positive_rate": float(
                    (paired["test_macro_f1_gain"] > 0.0).mean()
                ),
                "mean_effective_adapter_params": float(
                    paired["effective_adapter_params"].mean()
                ),
            }
        )

        for _, row in paired.iterrows():
            client_rows.append(
                {
                    "scenario": record["scenario"],
                    "rank": record["rank"],
                    "seed": record["seed"],
                    "client_id": int(row["client_id"]),
                    "dataset": str(row["dataset"]),
                    "paired_gain": float(row["test_macro_f1_gain"]),
                    "effective_adapter_params": int(
                        row["effective_adapter_params"]
                    ),
                }
            )

    runs = pd.DataFrame(run_rows)
    clients = pd.DataFrame(client_rows)

    summary = (
        runs.groupby(["scenario", "rank"], as_index=False)
        .agg(
            seed_count=("seed", "nunique"),
            mean_endpoint_test_macro_f1=(
                "endpoint_mean_test_macro_f1",
                "mean",
            ),
            std_endpoint_test_macro_f1=(
                "endpoint_mean_test_macro_f1",
                "std",
            ),
            mean_worst_test_macro_f1=(
                "endpoint_worst_test_macro_f1",
                "mean",
            ),
            mean_paired_gain=("paired_gain_mean", "mean"),
            mean_paired_positive_rate=(
                "paired_positive_rate",
                "mean",
            ),
            mean_effective_adapter_params=(
                "mean_effective_adapter_params",
                "mean",
            ),
        )
    )

    max_params = float(summary["mean_effective_adapter_params"].max())
    summary["parameter_fraction_vs_largest_rank"] = (
        summary["mean_effective_adapter_params"]
        / max(max_params, 1.0)
    )

    runs.to_csv(output / "xn_rank_runs.csv", index=False)
    clients.to_csv(output / "xn_rank_clients.csv", index=False)
    summary.to_csv(output / "xn_rank_summary.csv", index=False)

    print("\n=== RANK RUNS ===")
    print(
        runs.sort_values(
            ["scenario", "rank", "seed"]
        ).to_string(index=False)
    )
    print("\n=== RANK SUMMARY ===")
    print(summary.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
