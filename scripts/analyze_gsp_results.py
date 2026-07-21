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
    "round": [
        "current_round",
        "curr_round",
        "round",
        "round_idx",
    ],
    "val_f1": [
        "current_val_macro_f1",
        "curr_val_macro_f1",
        "val_macro_f1",
        "current_val_f1",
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
        "current_test_f1",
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
        "current_worst_test_accuracy",
    ],
}


def resolve_column(
    frame: pd.DataFrame,
    names,
) -> Optional[str]:
    lowered = {
        str(value).lower(): value
        for value in frame.columns
    }
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def infer(path: Path) -> Tuple[str, int, str]:
    lower = path.name.lower()
    dataset = next(
        (
            value.upper()
            for value in ("proteins", "nci1", "dd", "bzr")
            if f"_{value}_" in f"_{lower}_"
        ),
        "UNKNOWN",
    )
    match = re.search(r"_seed_(\d+)$", lower)
    seed = int(match.group(1)) if match else -1
    arm = next(
        (
            value
            for value in (
                "baseline",
                "m1",
                "uniform",
                "structure",
                "spectral",
            )
            if (
                f"stage1_{value}" in lower
                or f"stage2_{value}" in lower
            )
        ),
        "unknown",
    )
    return dataset, seed, arm


def normalized_auc(values: pd.Series) -> float:
    array = (
        pd.to_numeric(values, errors="coerce")
        .dropna()
        .to_numpy(float)
    )
    if len(array) == 0:
        return math.nan
    if len(array) == 1:
        return float(array[0])
    if hasattr(np, "trapezoid"):
        area = np.trapezoid(array)
    else:
        area = np.trapz(array)
    return float(area / (len(array) - 1))


def summarize(path: Path) -> Dict[str, object]:
    dataset, seed, arm = infer(path)
    frame = pd.read_csv(path / "metrics.csv")
    columns = {
        key: resolve_column(frame, names)
        for key, names in ALIASES.items()
    }
    if columns["round"] is None or columns["val_f1"] is None:
        raise KeyError(
            f"Cannot resolve round/val_f1 in {path / 'metrics.csv'}; "
            f"columns={list(frame.columns)}"
        )

    work = pd.DataFrame()
    for key, value in columns.items():
        if value is None:
            work[key] = np.nan
        else:
            work[key] = pd.to_numeric(
                frame[value],
                errors="coerce",
            )
    work = work.dropna(subset=["round", "val_f1"])

    selected = (
        work.sort_values(
            ["val_f1", "val_acc", "round"],
            ascending=[False, False, True],
            na_position="last",
            kind="mergesort",
        )
        .iloc[0]
    )
    output: Dict[str, object] = {
        "run_name": path.name,
        "dataset": dataset,
        "seed": seed,
        "arm": arm,
        "selected_round": int(selected["round"]),
        "selected_val_macro_f1": float(selected["val_f1"]),
        "val_macro_f1_auc": normalized_auc(work["val_f1"]),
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

    route_path = path / "gsp_instance_routes.csv"
    if route_path.is_file():
        routes = pd.read_csv(route_path)
        for name in (
            "routing_entropy",
            "response_delta_norm",
            "gsp_gain",
        ):
            if name in routes:
                output[f"{name}_mean"] = float(
                    pd.to_numeric(
                        routes[name],
                        errors="coerce",
                    ).mean()
                )
        route_columns = sorted(
            [
                value
                for value in routes
                if value.startswith("route_")
            ],
            key=lambda value: int(value.split("_")[1]),
        )
        if route_columns:
            usage = routes[route_columns].apply(
                pd.to_numeric,
                errors="coerce",
            ).mean(axis=0)
            output["expert_usage_min"] = float(usage.min())
            output["expert_usage_max"] = float(usage.max())
            output["expert_usage_range"] = float(
                usage.max() - usage.min()
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/gsp_stage1_analysis"),
    )
    args = parser.parse_args()

    paths = []
    output_resolved = args.output_dir.resolve()
    for pattern in args.patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            if path.resolve() == output_resolved:
                continue
            if (path / "metrics.csv").is_file():
                paths.append(path)
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("No GSP result directories found")

    frame = pd.DataFrame([summarize(path) for path in paths])
    metrics = [
        "val_macro_f1_auc",
        "selected_test_f1",
        "selected_test_acc",
        "selected_worst_f1",
        "selected_worst_acc",
        "routing_entropy_mean",
        "response_delta_norm_mean",
        "gsp_gain_mean",
        "expert_usage_min",
        "expert_usage_max",
        "expert_usage_range",
    ]
    aggregations = {
        metric: ["mean", "std"]
        for metric in metrics
        if metric in frame
    }
    aggregate = frame.groupby(
        ["dataset", "arm"]
    ).agg(aggregations)
    aggregate.columns = [
        "_".join(value)
        for value in aggregate.columns
    ]
    aggregate = aggregate.reset_index()

    paired_rows: List[Dict[str, object]] = []
    for (dataset, seed), group in frame.groupby(
        ["dataset", "seed"]
    ):
        baseline = group[group["arm"] == "baseline"]
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        for _, current in group[
            group["arm"] != "baseline"
        ].iterrows():
            row = {
                "dataset": dataset,
                "seed": seed,
                "arm": current["arm"],
            }
            for metric in (
                "val_macro_f1_auc",
                "selected_test_f1",
                "selected_test_acc",
                "selected_worst_f1",
                "selected_worst_acc",
            ):
                left = current.get(metric, math.nan)
                right = base.get(metric, math.nan)
                row[f"delta_{metric}"] = (
                    float(left - right)
                    if pd.notna(left) and pd.notna(right)
                    else math.nan
                )
            paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)

    spectral = paired[paired["arm"] == "spectral"]
    spectral_vs_other_rows: List[Dict[str, object]] = []
    for (dataset, seed), group in paired.groupby(
        ["dataset", "seed"]
    ):
        full = group[group["arm"] == "spectral"]
        if full.empty:
            continue
        full = full.iloc[0]
        for comparison in ("m1", "uniform", "structure"):
            other = group[group["arm"] == comparison]
            if other.empty:
                continue
            other = other.iloc[0]
            spectral_vs_other_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "comparison": comparison,
                    "delta_test_f1": float(
                        full["delta_selected_test_f1"]
                        - other["delta_selected_test_f1"]
                    ),
                    "delta_val_auc": float(
                        full["delta_val_macro_f1_auc"]
                        - other["delta_val_macro_f1_auc"]
                    ),
                    "delta_worst_f1": float(
                        full["delta_selected_worst_f1"]
                        - other["delta_selected_worst_f1"]
                    ),
                }
            )
    spectral_vs_other = pd.DataFrame(spectral_vs_other_rows)

    if spectral.empty:
        decision = "INCONCLUSIVE_MISSING_SPECTRAL_ARM"
        positive_datasets = 0
    else:
        dataset_means = spectral.groupby("dataset").agg(
            delta_auc=("delta_val_macro_f1_auc", "mean"),
            delta_test_f1=("delta_selected_test_f1", "mean"),
            delta_worst_f1=("delta_selected_worst_f1", "mean"),
        )
        positive_datasets = int(
            (
                (dataset_means["delta_test_f1"] > 0.0)
                & (dataset_means["delta_auc"] >= -0.005)
                & (dataset_means["delta_worst_f1"] >= -0.005)
            ).sum()
        )
        decision = (
            "PROCEED_GSP_TO_100R"
            if positive_datasets >= 2
            else "TUNE_OR_REDESIGN_GSP"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output_dir / "gsp_run_summary.csv",
        index=False,
    )
    aggregate.to_csv(
        args.output_dir / "gsp_dataset_arm_summary.csv",
        index=False,
    )
    paired.to_csv(
        args.output_dir / "gsp_paired_vs_baseline.csv",
        index=False,
    )
    spectral_vs_other.to_csv(
        args.output_dir / "gsp_spectral_vs_ablations.csv",
        index=False,
    )
    go_no_go = pd.DataFrame(
        [
            {
                "decision": decision,
                "positive_dataset_count": positive_datasets,
            }
        ]
    )
    go_no_go.to_csv(
        args.output_dir / "gsp_go_nogo.csv",
        index=False,
    )

    print("\n=== GSP PAIRED RESULTS ===")
    print(paired.to_string(index=False))
    print("\n=== GSP SPECTRAL VS ABLATIONS ===")
    print(spectral_vs_other.to_string(index=False))
    print("\n=== GSP GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
