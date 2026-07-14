#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def pick_column(frame: pd.DataFrame, candidates: list[str]) -> str:
    for name in candidates:
        if name in frame.columns:
            return name
    raise KeyError(f"Missing columns; tried {candidates}")


def parse_result(result_dir: Path, last_window: int) -> dict:
    metrics_path = result_dir / "metrics.csv"
    clusters_path = result_dir / "gcfl_clusters.jsonl"

    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not clusters_path.is_file():
        raise FileNotFoundError(clusters_path)

    metrics = pd.read_csv(metrics_path)

    round_col = pick_column(metrics, ["current_round", "round"])
    val_f1_col = pick_column(
        metrics,
        ["current_val_macro_f1", "curr_val_macro_f1"],
    )
    val_acc_col = pick_column(
        metrics,
        ["current_val_accuracy", "curr_val_accuracy"],
    )
    test_f1_col = pick_column(
        metrics,
        ["current_test_macro_f1", "curr_test_macro_f1"],
    )
    test_acc_col = pick_column(
        metrics,
        ["current_test_accuracy", "curr_test_accuracy"],
    )
    worst_f1_col = pick_column(
        metrics,
        ["current_worst_test_macro_f1", "worst_test_macro_f1"],
    )

    val_f1 = pd.to_numeric(metrics[val_f1_col], errors="coerce")
    maximum = float(val_f1.max())

    selected = (
        metrics[
            np.isclose(
                val_f1,
                maximum,
                atol=1e-12,
                rtol=0.0,
            )
        ]
        .sort_values(round_col)
        .iloc[0]
    )

    finite = val_f1[np.isfinite(val_f1)].to_numpy(dtype=float)
    val_auc = float(
        np.trapezoid(finite)
        / max(len(finite) - 1, 1)
    )
    last_val = float(
        pd.to_numeric(
            metrics.tail(last_window)[val_f1_col],
            errors="coerce",
        ).mean()
    )

    records = [
        json.loads(line)
        for line in clusters_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    split_rounds = [
        int(record["round"])
        for record in records
        if record.get("split_happened", False)
    ]
    final_clusters = (
        records[-1].get("cluster_indices", [])
        if records
        else []
    )

    eps1 = float(records[-1]["eps1"])
    eps2 = float(records[-1]["eps2"])

    return {
        "result_dir": str(result_dir),
        "eps1": eps1,
        "eps2": eps2,
        "round_count": int(len(metrics)),
        "selected_round": int(selected[round_col]),
        "selected_val_macro_f1": float(selected[val_f1_col]),
        "selected_val_accuracy": float(selected[val_acc_col]),
        # Test columns are reported only after validation ranking.
        "selected_test_macro_f1": float(selected[test_f1_col]),
        "selected_test_accuracy": float(selected[test_acc_col]),
        "selected_worst_test_macro_f1": float(selected[worst_f1_col]),
        "last_window_val_macro_f1": last_val,
        "val_macro_f1_auc": val_auc,
        "split_count": int(len(split_rounds)),
        "first_split_round": (
            int(split_rounds[0])
            if split_rounds
            else math.nan
        ),
        "final_cluster_count": int(len(final_clusters)),
        "final_cluster_sizes": "-".join(
            str(len(cluster))
            for cluster in final_clusters
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rank GCFL+-Cheb epsilon configurations using only "
            "validation metrics, then reveal test metrics."
        )
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("./results"),
    )
    parser.add_argument(
        "--glob",
        type=str,
        default=(
            "topo10_gcflcheb_epsgrid_e1*_e2*_"
            "proteins_gcfl_plus_cheb_30r_seed_4"
        ),
    )
    parser.add_argument(
        "--last-window",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    result_dirs = sorted(
        path
        for path in args.results_root.glob(args.glob)
        if path.is_dir()
    )
    if not result_dirs:
        raise SystemExit(
            f"No result directories matched: "
            f"{args.results_root / args.glob}"
        )

    rows = [
        parse_result(path, args.last_window)
        for path in result_dirs
    ]
    frame = pd.DataFrame(rows)

    # Selection uses validation metrics only.
    ranked = frame.sort_values(
        by=[
            "selected_val_macro_f1",
            "val_macro_f1_auc",
            "last_window_val_macro_f1",
            "selected_round",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    ranked.insert(0, "validation_rank", range(1, len(ranked) + 1))

    best = ranked.iloc[0].to_dict()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(
        args.output_dir / "gcfl_cheb_eps_grid_ranked.csv",
        index=False,
    )
    (
        args.output_dir / "gcfl_cheb_eps_grid_best.json"
    ).write_text(
        json.dumps(
            {
                "selection_protocol": (
                    "Rank by selected validation Macro-F1, then validation "
                    "Macro-F1 AUC, then last-window validation Macro-F1; "
                    "test metrics are not used for threshold selection."
                ),
                "best": best,
            },
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    display_cols = [
        "validation_rank",
        "eps1",
        "eps2",
        "selected_round",
        "selected_val_macro_f1",
        "val_macro_f1_auc",
        "last_window_val_macro_f1",
        "selected_test_macro_f1",
        "selected_worst_test_macro_f1",
        "split_count",
        "first_split_round",
        "final_cluster_sizes",
    ]

    print("=" * 150)
    print("GCFL+-Cheb epsilon calibration — validation-only ranking")
    print("=" * 150)
    print(
        ranked[display_cols].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nBEST BY VALIDATION:")
    print(
        f"eps1={best['eps1']:.8f}, "
        f"eps2={best['eps2']:.8f}, "
        f"round={int(best['selected_round'])}, "
        f"Val F1={100*best['selected_val_macro_f1']:.2f}%, "
        f"Test F1={100*best['selected_test_macro_f1']:.2f}%, "
        f"Worst F1={100*best['selected_worst_test_macro_f1']:.2f}%, "
        f"clusters={best['final_cluster_sizes']}"
    )
    print(f"\nSaved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
