#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd


def collect(patterns: Sequence[str]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for pattern in patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            csv_path = path / "coldstart_target_audit.csv"
            if not csv_path.is_file():
                continue
            frame = pd.read_csv(csv_path)
            frame["result_dir"] = str(path)
            frames.append(frame)
    if not frames:
        raise SystemExit("No cold-start target audit files found")
    frame = pd.concat(frames, ignore_index=True)
    return frame.drop_duplicates(
        subset=["holdout", "seed", "arm", "shots"],
        keep="last",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/csa_headroom_analysis"),
    )
    parser.add_argument(
        "--min-headroom",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--min-positive-rate",
        type=float,
        default=0.75,
    )
    args = parser.parse_args()

    frame = collect(args.patterns)
    frame = frame[
        frame["arm"].isin(
            ["global_head", "oracle_adapter"]
        )
    ].copy()
    key = ["holdout", "seed", "shots"]
    rows = []
    for values, group in frame.groupby(key):
        mapping = {
            str(row.arm): row
            for row in group.itertuples()
        }
        if not {
            "global_head",
            "oracle_adapter",
        }.issubset(mapping):
            continue
        base = mapping["global_head"]
        oracle = mapping["oracle_adapter"]
        row = {
            "holdout": values[0],
            "seed": int(values[1]),
            "shots": values[2],
        }
        for metric in (
            "final_test_macro_f1",
            "final_test_accuracy",
            "final_val_macro_f1",
            "final_val_accuracy",
        ):
            row[f"global_{metric}"] = float(
                getattr(base, metric)
            )
            row[f"oracle_{metric}"] = float(
                getattr(oracle, metric)
            )
            row[f"delta_{metric}"] = float(
                getattr(oracle, metric)
                - getattr(base, metric)
            )
        row["support_graph_count"] = int(
            getattr(oracle, "support_graph_count")
        )
        rows.append(row)

    paired = pd.DataFrame(rows)
    if paired.empty:
        raise SystemExit(
            "No paired global_head/oracle_adapter runs"
        )

    summary = (
        paired.groupby("holdout")
        .agg(
            run_count=("seed", "count"),
            headroom_macro_f1_mean=(
                "delta_final_test_macro_f1",
                "mean",
            ),
            headroom_macro_f1_std=(
                "delta_final_test_macro_f1",
                "std",
            ),
            headroom_accuracy_mean=(
                "delta_final_test_accuracy",
                "mean",
            ),
            positive_rate=(
                "delta_final_test_macro_f1",
                lambda values: float(
                    np.mean(
                        np.asarray(values, dtype=float)
                        >= args.min_headroom
                    )
                ),
            ),
        )
        .reset_index()
    )

    mean_headroom = float(
        paired["delta_final_test_macro_f1"].mean()
    )
    median_headroom = float(
        paired["delta_final_test_macro_f1"].median()
    )
    positive_rate = float(
        np.mean(
            paired["delta_final_test_macro_f1"]
            >= args.min_headroom
        )
    )
    holdout_positive_rate = float(
        np.mean(
            summary["headroom_macro_f1_mean"]
            >= args.min_headroom
        )
    )
    decision = (
        "PROCEED_NEAREST_ADAPTER_AUDIT"
        if (
            median_headroom >= args.min_headroom
            and holdout_positive_rate
            >= args.min_positive_rate
        )
        else "STOP_COLDSTART_HEADROOM_TOO_SMALL"
    )
    go_no_go = pd.DataFrame(
        [
            {
                "decision": decision,
                "min_headroom": args.min_headroom,
                "min_positive_rate": (
                    args.min_positive_rate
                ),
                "mean_headroom_macro_f1": (
                    mean_headroom
                ),
                "median_headroom_macro_f1": (
                    median_headroom
                ),
                "run_positive_rate": positive_rate,
                "holdout_positive_rate": (
                    holdout_positive_rate
                ),
                "holdout_count": int(
                    paired["holdout"].nunique()
                ),
                "run_count": int(len(paired)),
            }
        ]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output_dir / "csa_headroom_run_summary.csv",
        index=False,
    )
    paired.to_csv(
        args.output_dir / "csa_headroom_paired.csv",
        index=False,
    )
    summary.to_csv(
        args.output_dir / "csa_headroom_holdout_summary.csv",
        index=False,
    )
    go_no_go.to_csv(
        args.output_dir / "csa_headroom_go_nogo.csv",
        index=False,
    )

    print("\n=== COLD-START HEADROOM PAIRED ===")
    print(paired.to_string(index=False))
    print("\n=== COLD-START HEADROOM GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
