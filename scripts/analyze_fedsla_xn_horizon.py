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
    r"^(?P<prefix>.+)_(?P<scenario>webkb3|twitch6|mix6|mix10)_"
    r"(?P<method>shared|always)_(?P<rounds>\d+)r_seed_(?P<seed>\d+)$"
)


def discover(patterns: List[str]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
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
            metadata = match.groupdict()
            rows.append(
                {
                    "path": path,
                    "scenario": metadata["scenario"],
                    "method": metadata["method"],
                    "rounds": int(metadata["rounds"]),
                    "seed": int(metadata["seed"]),
                }
            )
    if not rows:
        raise RuntimeError("No Shared/Always horizon runs matched")
    return rows


def analyze_run(record: Dict[str, object], tail_fraction: float) -> Dict[str, object]:
    path = Path(record["path"])
    frame = pd.read_csv(path / "metrics.csv").sort_values("round").copy()
    required = {"round", "mean_val_macro_f1", "mean_test_macro_f1"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"{path}/metrics.csv missing {missing}")

    rounds = int(record["rounds"])
    best_index = frame["mean_val_macro_f1"].astype(float).idxmax()
    best_round = int(frame.loc[best_index, "round"])
    best_val = float(frame.loc[best_index, "mean_val_macro_f1"])
    selected_test = float(frame.loc[best_index, "mean_test_macro_f1"])

    tail_count = max(10, int(np.ceil(rounds * float(tail_fraction))))
    tail = frame.tail(tail_count)
    head = frame.iloc[:-tail_count]
    if head.empty:
        head = frame.iloc[:1]

    x = tail["round"].to_numpy(dtype=float)
    y = tail["mean_val_macro_f1"].to_numpy(dtype=float)
    slope = float(np.polyfit(x, y, 1)[0]) if len(tail) >= 2 else 0.0
    best_head = float(head["mean_val_macro_f1"].max())
    best_tail = float(tail["mean_val_macro_f1"].max())
    boundary_threshold = int(np.floor(0.8 * rounds))

    return {
        "scenario": record["scenario"],
        "method": record["method"],
        "seed": int(record["seed"]),
        "rounds": rounds,
        "best_round": best_round,
        "best_val_macro_f1": best_val,
        "selected_test_macro_f1": selected_test,
        "tail_count": tail_count,
        "tail_slope_per_round": slope,
        "best_before_tail": best_head,
        "best_in_tail": best_tail,
        "tail_best_gain": best_tail - best_head,
        "boundary_80pct": int(best_round >= boundary_threshold),
        "last_round_val": float(frame.iloc[-1]["mean_val_macro_f1"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tail-fraction", type=float, default=0.20)
    parser.add_argument("--slope-threshold", type=float, default=1e-4)
    parser.add_argument("--late-gain-threshold", type=float, default=0.002)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    rows = pd.DataFrame(
        [analyze_run(record, args.tail_fraction) for record in discover(args.patterns)]
    ).sort_values(["scenario", "method", "seed"])

    summary = (
        rows.groupby(["scenario", "method"], as_index=False)
        .agg(
            seed_count=("seed", "nunique"),
            mean_best_round=("best_round", "mean"),
            boundary_seed_count=("boundary_80pct", "sum"),
            mean_tail_slope=("tail_slope_per_round", "mean"),
            positive_slope_seed_count=(
                "tail_slope_per_round",
                lambda values: int((pd.Series(values) > args.slope_threshold).sum()),
            ),
            mean_tail_best_gain=("tail_best_gain", "mean"),
            late_gain_seed_count=(
                "tail_best_gain",
                lambda values: int((pd.Series(values) >= args.late_gain_threshold).sum()),
            ),
            mean_selected_test_macro_f1=("selected_test_macro_f1", "mean"),
            std_selected_test_macro_f1=("selected_test_macro_f1", "std"),
        )
    )

    recommend_200 = bool(
        (summary["boundary_seed_count"] >= 2).any()
        or (summary["positive_slope_seed_count"] >= 2).any()
        or (summary["late_gain_seed_count"] >= 2).any()
    )

    decision = pd.DataFrame(
        [
            {
                "decision": (
                    "RUN_200_ROUNDS_CORE_ONLY"
                    if recommend_200
                    else "FREEZE_FINAL_BUDGET_AT_100_ROUNDS"
                ),
                "run_count": int(len(rows)),
                "scenario_count": int(rows["scenario"].nunique()),
                "method_count": int(rows["method"].nunique()),
                "seed_count_min": int(summary["seed_count"].min()),
                "any_two_boundary_seeds": int(
                    (summary["boundary_seed_count"] >= 2).any()
                ),
                "any_two_positive_tail_slope_seeds": int(
                    (summary["positive_slope_seed_count"] >= 2).any()
                ),
                "any_two_late_gain_seeds": int(
                    (summary["late_gain_seed_count"] >= 2).any()
                ),
            }
        ]
    )

    rows.to_csv(output / "xn_horizon_runs.csv", index=False)
    summary.to_csv(output / "xn_horizon_summary.csv", index=False)
    decision.to_csv(output / "xn_horizon_decision.csv", index=False)

    print("\n=== HORIZON RUNS ===")
    print(rows.to_string(index=False))
    print("\n=== HORIZON SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n=== HORIZON DECISION ===")
    print(decision.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
