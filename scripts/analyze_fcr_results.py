#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


ALIASES = {
    "round": ["current_round", "curr_round", "round"],
    "val_f1": [
        "current_val_macro_f1",
        "curr_val_macro_f1",
        "val_macro_f1",
    ],
    "val_acc": [
        "current_val_acc",
        "curr_val_acc",
        "val_acc",
        "current_val_accuracy",
    ],
    "test_f1": [
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "test_macro_f1",
    ],
    "test_acc": [
        "current_test_acc",
        "curr_test_acc",
        "test_acc",
        "current_test_accuracy",
    ],
    "worst_f1": [
        "current_worst_test_macro_f1",
        "curr_worst_test_macro_f1",
        "worst_test_macro_f1",
    ],
    "worst_acc": [
        "current_worst_test_acc",
        "curr_worst_test_acc",
        "worst_test_acc",
    ],
}


def find_column(frame: pd.DataFrame, aliases) -> Optional[str]:
    lowered = {
        str(column).lower(): column
        for column in frame.columns
    }
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    return None


def normalized_auc(series: pd.Series) -> float:
    values = (
        pd.to_numeric(series, errors="coerce")
        .dropna()
        .to_numpy(float)
    )
    if len(values) == 0:
        return math.nan
    if len(values) == 1:
        return float(values[0])
    return float(np.trapz(values) / (len(values) - 1))


def infer(path: Path) -> Tuple[str, int, str]:
    lower = path.name.lower()
    scenario = (
        "cross10"
        if "cross10" in lower
        else "sm7"
        if "sm7" in lower
        else "unknown"
    )
    match = re.search(r"_seed_(\d+)$", lower)
    seed = int(match.group(1)) if match else -1
    for arm in (
        "baseline",
        "uniform",
        "adaptive",
        "no_private",
        "blocked",
    ):
        if f"_{arm}_" in f"_{lower}_":
            return scenario, seed, arm
    return scenario, seed, "unknown"


def summarize(path: Path) -> Dict[str, object]:
    scenario, seed, arm = infer(path)
    frame = pd.read_csv(path / "metrics.csv")
    columns = {
        key: find_column(frame, aliases)
        for key, aliases in ALIASES.items()
    }
    if columns["round"] is None or columns["val_f1"] is None:
        raise KeyError(f"Cannot resolve metrics in {path}")

    work = pd.DataFrame(
        {
            key: (
                pd.to_numeric(frame[column], errors="coerce")
                if column is not None
                else np.nan
            )
            for key, column in columns.items()
        }
    ).dropna(subset=["round", "val_f1"])
    selected = (
        work.sort_values(
            ["val_f1", "val_acc", "round"],
            ascending=[False, False, True],
            na_position="last",
        )
        .iloc[0]
    )
    output: Dict[str, object] = {
        "run_name": path.name,
        "scenario": scenario,
        "seed": seed,
        "arm": arm,
        "selected_round": int(selected["round"]),
        "selected_val_macro_f1": float(
            selected["val_f1"]
        ),
        "val_macro_f1_auc": normalized_auc(
            work["val_f1"]
        ),
    }
    for key in (
        "test_f1",
        "test_acc",
        "worst_f1",
        "worst_acc",
    ):
        output[f"selected_{key}"] = (
            float(selected[key])
            if pd.notna(selected[key])
            else math.nan
        )

    consensus_path = path / "fcr_frequency_consensus.csv"
    if consensus_path.is_file():
        consensus = pd.read_csv(consensus_path)
        output["share_weight_mean"] = float(
            consensus["share_weight"].mean()
        )
        output["share_weight_std"] = float(
            consensus["share_weight"].std(ddof=0)
        )
        output["agreement_mean"] = float(
            consensus["agreement"].mean()
        )
        output["negative_pair_rate_mean"] = float(
            consensus["negative_pair_rate"].mean()
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/fcr_analysis"),
    )
    args = parser.parse_args()

    paths: List[Path] = []
    for pattern in args.patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            if (path / "metrics.csv").is_file():
                paths.append(path)
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("No FCR result directories found")

    frame = pd.DataFrame(
        [summarize(path) for path in paths]
    )
    metrics = [
        "val_macro_f1_auc",
        "selected_test_f1",
        "selected_test_acc",
        "selected_worst_f1",
        "selected_worst_acc",
        "share_weight_mean",
        "share_weight_std",
        "agreement_mean",
        "negative_pair_rate_mean",
    ]
    aggregate = frame.groupby(
        ["scenario", "arm"]
    ).agg(
        {
            metric: ["mean", "std"]
            for metric in metrics
            if metric in frame.columns
        }
    )
    aggregate.columns = [
        "_".join(value)
        for value in aggregate.columns
    ]
    aggregate = aggregate.reset_index()

    paired_rows = []
    for (scenario, seed), group in frame.groupby(
        ["scenario", "seed"]
    ):
        baseline = group[group["arm"] == "baseline"]
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        for _, current in group[
            group["arm"] != "baseline"
        ].iterrows():
            row = {
                "scenario": scenario,
                "seed": int(seed),
                "arm": current["arm"],
            }
            for metric in (
                "val_macro_f1_auc",
                "selected_test_f1",
                "selected_test_acc",
                "selected_worst_f1",
                "selected_worst_acc",
            ):
                row[f"delta_{metric}"] = float(
                    current[metric] - base[metric]
                )
            paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)

    adaptive = paired[paired["arm"] == "adaptive"]
    if adaptive.empty:
        decision = "INCONCLUSIVE_MISSING_ADAPTIVE"
    else:
        scenario_means = adaptive.groupby("scenario").agg(
            delta_test_f1=(
                "delta_selected_test_f1",
                "mean",
            ),
            delta_auc=(
                "delta_val_macro_f1_auc",
                "mean",
            ),
            delta_worst=(
                "delta_selected_worst_f1",
                "mean",
            ),
        )
        positive_scenarios = int(
            (
                (scenario_means["delta_test_f1"] >= 0.005)
                & (scenario_means["delta_auc"] >= -0.005)
                & (scenario_means["delta_worst"] >= -0.005)
            ).sum()
        )
        uniform = paired[paired["arm"] == "uniform"]
        adaptive_mean = float(
            adaptive["delta_selected_test_f1"].mean()
        )
        uniform_mean = (
            float(
                uniform["delta_selected_test_f1"].mean()
            )
            if not uniform.empty
            else -math.inf
        )
        decision = (
            "PROCEED_FCR_TO_100R"
            if positive_scenarios >= 1
            and adaptive_mean > uniform_mean
            else "STOP_OR_REDESIGN_FCR"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output_dir / "fcr_run_summary.csv",
        index=False,
    )
    aggregate.to_csv(
        args.output_dir / "fcr_scenario_arm_summary.csv",
        index=False,
    )
    paired.to_csv(
        args.output_dir / "fcr_paired_vs_baseline.csv",
        index=False,
    )
    pd.DataFrame(
        [{"decision": decision}]
    ).to_csv(
        args.output_dir / "fcr_go_nogo.csv",
        index=False,
    )

    print("\n=== FCR PAIRED VS BASELINE ===")
    print(paired.to_string(index=False))
    print("\n=== FCR GO/NO-GO ===")
    print(decision)
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
