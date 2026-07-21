#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd


BASELINE_ARMS = {
    "zero_adapter",
    "random_adapter",
    "average_adapter",
}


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
        raise SystemExit("No transfer audit files found")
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
        default=Path("results/csa_transfer_analysis"),
    )
    parser.add_argument(
        "--primary-shots",
        type=str,
        default="5",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--min-positive-rate",
        type=float,
        default=0.75,
    )
    args = parser.parse_args()

    frame = collect(args.patterns)
    key = ["holdout", "seed", "shots"]
    paired_rows = []

    for values, group in frame.groupby(key):
        mapping: Dict[str, object] = {
            str(row.arm): row
            for row in group.itertuples()
        }
        nearest = mapping.get("nearest_adapter")
        if nearest is None:
            continue
        baseline_rows = [
            mapping[arm]
            for arm in sorted(BASELINE_ARMS)
            if arm in mapping
        ]
        if not baseline_rows:
            continue

        strongest = max(
            baseline_rows,
            key=lambda row: float(
                row.final_test_macro_f1
            ),
        )
        oracle = mapping.get("oracle_source")
        row = {
            "holdout": values[0],
            "seed": int(values[1]),
            "shots": str(values[2]),
            "strongest_baseline_arm": str(
                strongest.arm
            ),
            "nearest_source": str(
                nearest.nearest_source
            ),
            "nearest_descriptor_distance": float(
                nearest.nearest_descriptor_distance
            ),
            "nearest_initial_test_macro_f1": float(
                nearest.initial_test_macro_f1
            ),
            "nearest_final_test_macro_f1": float(
                nearest.final_test_macro_f1
            ),
            "baseline_initial_test_macro_f1": float(
                strongest.initial_test_macro_f1
            ),
            "baseline_final_test_macro_f1": float(
                strongest.final_test_macro_f1
            ),
            "delta_initial_vs_best_baseline": float(
                nearest.initial_test_macro_f1
                - strongest.initial_test_macro_f1
            ),
            "delta_final_vs_best_baseline": float(
                nearest.final_test_macro_f1
                - strongest.final_test_macro_f1
            ),
        }
        if oracle is not None:
            row["oracle_source"] = str(
                oracle.selected_source
            )
            row["oracle_final_test_macro_f1"] = float(
                oracle.final_test_macro_f1
            )
            row["nearest_matches_oracle"] = int(
                str(nearest.nearest_source)
                == str(oracle.selected_source)
            )
            row["oracle_gap"] = float(
                oracle.final_test_macro_f1
                - nearest.final_test_macro_f1
            )
        else:
            row["oracle_source"] = ""
            row["oracle_final_test_macro_f1"] = np.nan
            row["nearest_matches_oracle"] = np.nan
            row["oracle_gap"] = np.nan
        paired_rows.append(row)

    paired = pd.DataFrame(paired_rows)
    if paired.empty:
        raise SystemExit(
            "No paired nearest/baseline transfer runs"
        )

    summary = (
        paired.groupby(["shots", "holdout"])
        .agg(
            run_count=("seed", "count"),
            initial_gain_mean=(
                "delta_initial_vs_best_baseline",
                "mean",
            ),
            final_gain_mean=(
                "delta_final_vs_best_baseline",
                "mean",
            ),
            final_gain_std=(
                "delta_final_vs_best_baseline",
                "std",
            ),
            positive_rate=(
                "delta_final_vs_best_baseline",
                lambda values: float(
                    np.mean(
                        np.asarray(values, dtype=float)
                        >= args.min_gain
                    )
                ),
            ),
            oracle_gap_mean=("oracle_gap", "mean"),
            oracle_match_rate=(
                "nearest_matches_oracle",
                "mean",
            ),
        )
        .reset_index()
    )

    primary = paired[
        paired["shots"].astype(str)
        == str(args.primary_shots)
    ].copy()
    if primary.empty:
        raise SystemExit(
            f"No runs for primary shots={args.primary_shots}"
        )
    mean_gain = float(
        primary["delta_final_vs_best_baseline"].mean()
    )
    median_gain = float(
        primary["delta_final_vs_best_baseline"].median()
    )
    positive_rate = float(
        np.mean(
            primary["delta_final_vs_best_baseline"]
            >= args.min_gain
        )
    )
    holdout_means = (
        primary.groupby("holdout")[
            "delta_final_vs_best_baseline"
        ].mean()
    )
    holdout_positive_rate = float(
        np.mean(holdout_means >= args.min_gain)
    )
    decision = (
        "PROCEED_FEDSLA_META"
        if (
            median_gain >= args.min_gain
            and holdout_positive_rate
            >= args.min_positive_rate
        )
        else "STOP_META_SPECTRAL_TRANSFER_NOT_SUPPORTED"
    )
    go_no_go = pd.DataFrame(
        [
            {
                "decision": decision,
                "primary_shots": str(
                    args.primary_shots
                ),
                "min_gain": float(args.min_gain),
                "min_positive_rate": float(
                    args.min_positive_rate
                ),
                "mean_final_gain": mean_gain,
                "median_final_gain": median_gain,
                "run_positive_rate": positive_rate,
                "holdout_positive_rate": (
                    holdout_positive_rate
                ),
                "oracle_match_rate": float(
                    primary[
                        "nearest_matches_oracle"
                    ].mean()
                ),
                "mean_oracle_gap": float(
                    primary["oracle_gap"].mean()
                ),
                "holdout_count": int(
                    primary["holdout"].nunique()
                ),
                "run_count": int(len(primary)),
            }
        ]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output_dir / "csa_transfer_run_summary.csv",
        index=False,
    )
    paired.to_csv(
        args.output_dir / "csa_transfer_paired.csv",
        index=False,
    )
    summary.to_csv(
        args.output_dir / "csa_transfer_holdout_summary.csv",
        index=False,
    )
    go_no_go.to_csv(
        args.output_dir / "csa_transfer_go_nogo.csv",
        index=False,
    )

    print("\n=== NEAREST SPECTRAL ADAPTER PAIRED ===")
    print(paired.to_string(index=False))
    print("\n=== NEAREST ADAPTER GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
