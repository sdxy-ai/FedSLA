#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def expand(patterns: Sequence[str]) -> List[Path]:
    output: List[Path] = []
    seen = set()
    for pattern in patterns:
        values = [Path(value) for value in glob.glob(pattern)]
        if not values and Path(pattern).exists():
            values = [Path(pattern)]
        for path in values:
            key = str(path.resolve())
            if key not in seen:
                seen.add(key)
                output.append(path)
    return sorted(output)


def infer(name: str) -> Tuple[str, int]:
    lower = name.lower()
    dataset = "UNKNOWN"
    for token in ("proteins", "nci1", "dd", "enzymes", "bzr"):
        if f"_{token}_" in f"_{lower}_":
            dataset = token.upper()
            break
    match = re.search(r"_seed_(\d+)$", lower)
    return dataset, int(match.group(1)) if match else -1


def first(columns, candidates) -> Optional[str]:
    available = set(columns)
    return next((value for value in candidates if value in available), None)


def summarize(path: Path, method: str) -> Dict[str, object]:
    metrics = pd.read_csv(path / "metrics.csv")
    round_col = first(metrics.columns, ["round", "communication_round"])
    val_col = first(
        metrics.columns,
        ["val_macro_f1", "curr_val_macro_f1", "current_val_macro_f1"],
    )
    if round_col is None or val_col is None:
        raise ValueError(f"{path}: missing round/val Macro-F1")
    metrics[round_col] = pd.to_numeric(metrics[round_col], errors="coerce")
    metrics[val_col] = pd.to_numeric(metrics[val_col], errors="coerce")
    work = metrics.dropna(subset=[round_col, val_col])
    best = float(work[val_col].max())
    selected_round = int(
        work.loc[np.isclose(work[val_col], best, atol=1e-12), round_col].min()
    )
    row_data = work.loc[work[round_col] == selected_round].iloc[0]
    dataset, seed = infer(path.name)
    row: Dict[str, object] = {
        "method": method,
        "run_name": path.name,
        "dataset": dataset,
        "seed": seed,
        "selected_round": selected_round,
        "selected_val_macro_f1": best,
        "val_macro_f1_auc": float(work[val_col].mean()),
    }
    mapping = {
        "selected_test_macro_f1": [
            "test_macro_f1", "curr_test_macro_f1", "current_test_macro_f1"
        ],
        "selected_test_acc": ["test_acc", "curr_test_acc", "current_test_acc"],
        "selected_worst_test_acc": [
            "worst_test_acc", "curr_worst_test_acc", "current_worst_test_acc"
        ],
    }
    for output, candidates in mapping.items():
        column = first(metrics.columns, candidates)
        row[output] = float(row_data[column]) if column is not None else np.nan

    client_path = path / "client_metrics.csv"
    if client_path.exists():
        clients = pd.read_csv(client_path)
        client_round = first(clients.columns, ["round", "communication_round"])
        client_f1 = first(
            clients.columns,
            ["test_macro_f1", "client_test_macro_f1", "macro_f1"],
        )
        if client_round and client_f1:
            values = pd.to_numeric(
                clients.loc[
                    pd.to_numeric(clients[client_round], errors="coerce")
                    == selected_round,
                    client_f1,
                ],
                errors="coerce",
            ).dropna()
            if len(values):
                row["selected_worst_client_macro_f1"] = float(values.min())
                row["selected_client_macro_f1_std"] = float(values.std(ddof=0))

    decisions_path = path / "ucr_decisions.csv"
    if decisions_path.exists():
        decisions = pd.read_csv(decisions_path)
        for source, output in (
            ("accepted", "ucr_activation_rate"),
            ("empirical_false_activation", "ucr_empirical_far"),
            ("safety_loss", "ucr_safety_loss_mean"),
            ("utility_regret", "ucr_utility_regret_mean"),
        ):
            if source in decisions:
                values = pd.to_numeric(decisions[source], errors="coerce").dropna()
                row[output] = float(values.mean()) if len(values) else 0.0
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--ucr", nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/ucr_stage2_analysis"),
    )
    args = parser.parse_args()
    rows = []
    for method, patterns in (("baseline", args.baseline), ("ucr", args.ucr)):
        for path in expand(patterns):
            try:
                rows.append(summarize(path, method))
            except Exception as exc:
                rows.append({
                    "method": method,
                    "run_name": path.name,
                    "error": repr(exc),
                })
    frame = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "ucr_performance_runs.csv", index=False)

    valid = frame[frame.get("error", pd.Series(index=frame.index)).isna()].copy()
    paired = []
    if len(valid):
        pivot = valid.set_index(["dataset", "seed", "method"])
        for dataset, seed in valid[["dataset", "seed"]].drop_duplicates().itertuples(index=False):
            left_key = (dataset, seed, "baseline")
            right_key = (dataset, seed, "ucr")
            if left_key not in pivot.index or right_key not in pivot.index:
                continue
            left = pivot.loc[left_key]
            right = pivot.loc[right_key]
            record = {"dataset": dataset, "seed": seed}
            for metric in (
                "selected_val_macro_f1", "val_macro_f1_auc",
                "selected_test_macro_f1", "selected_test_acc",
                "selected_worst_test_acc", "selected_worst_client_macro_f1",
                "selected_client_macro_f1_std",
            ):
                if metric in left and metric in right:
                    record[f"baseline_{metric}"] = left[metric]
                    record[f"ucr_{metric}"] = right[metric]
                    record[f"delta_{metric}"] = float(right[metric] - left[metric])
            paired.append(record)
    paired_frame = pd.DataFrame(paired)
    paired_frame.to_csv(args.output_dir / "ucr_performance_paired.csv", index=False)

    if len(paired_frame):
        delta_columns = [
            column for column in paired_frame.columns
            if column.startswith("delta_")
        ]
        aggregate = paired_frame.groupby("dataset")[delta_columns].agg(["mean", "std"])
        aggregate.columns = ["_".join(value) for value in aggregate.columns]
        aggregate = aggregate.reset_index()
    else:
        aggregate = pd.DataFrame()
    aggregate.to_csv(
        args.output_dir / "ucr_performance_aggregate.csv",
        index=False,
    )
    print("\n=== UCR PAIRED PERFORMANCE ===")
    print(paired_frame.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
