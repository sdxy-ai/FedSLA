#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def pick_column(
    frame: pd.DataFrame,
    candidates,
) -> str:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise KeyError(
        f"Missing columns: {candidates}"
    )


def load_metrics(
    label: str,
    result_dir: Path,
    last_window: int,
) -> dict:
    path = result_dir / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    round_column = pick_column(
        frame,
        ["current_round", "round"],
    )
    val_f1_column = pick_column(
        frame,
        [
            "current_val_macro_f1",
            "curr_val_macro_f1",
        ],
    )
    val_acc_column = pick_column(
        frame,
        [
            "current_val_accuracy",
            "curr_val_accuracy",
        ],
    )
    test_f1_column = pick_column(
        frame,
        [
            "current_test_macro_f1",
            "curr_test_macro_f1",
        ],
    )
    test_acc_column = pick_column(
        frame,
        [
            "current_test_accuracy",
            "curr_test_accuracy",
        ],
    )
    worst_f1_column = pick_column(
        frame,
        [
            "current_worst_test_macro_f1",
            "worst_test_macro_f1",
        ],
    )

    val_f1 = pd.to_numeric(
        frame[val_f1_column],
        errors="coerce",
    )
    maximum = float(val_f1.max())
    selected = (
        frame[
            np.isclose(
                val_f1,
                maximum,
                atol=1e-12,
                rtol=0.0,
            )
        ]
        .sort_values(round_column)
        .iloc[0]
    )

    finite = val_f1[
        np.isfinite(val_f1)
    ].to_numpy(dtype=float)
    auc = float(
        np.trapezoid(finite)
        / max(
            len(finite) - 1,
            1,
        )
    )

    result = {
        "method": label,
        "result_dir": str(
            result_dir
        ),
        "selected_round": int(
            selected[round_column]
        ),
        "selected_val_macro_f1": float(
            selected[val_f1_column]
        ),
        "selected_val_accuracy": float(
            selected[val_acc_column]
        ),
        "selected_test_macro_f1": float(
            selected[test_f1_column]
        ),
        "selected_test_accuracy": float(
            selected[test_acc_column]
        ),
        "selected_worst_test_macro_f1": float(
            selected[worst_f1_column]
        ),
        "last_window_val_macro_f1": float(
            pd.to_numeric(
                frame.tail(
                    last_window
                )[val_f1_column],
                errors="coerce",
            ).mean()
        ),
        "val_macro_f1_auc": auc,
    }

    cluster_path = (
        result_dir
        / "hytg_clusters.jsonl"
    )
    if cluster_path.is_file():
        records = [
            json.loads(line)
            for line
            in cluster_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        if records:
            final_clusters = records[-1][
                "cluster_indices"
            ]
            result[
                "final_cluster_count"
            ] = int(
                len(final_clusters)
            )
            result[
                "final_cluster_sizes"
            ] = "-".join(
                str(len(cluster))
                for cluster
                in final_clusters
            )
            accepted = [
                event
                for record in records
                for event in record.get(
                    "split_events",
                    [],
                )
            ]
            result[
                "accepted_split_count"
            ] = int(
                len(accepted)
            )
            result[
                "accepted_split_gain_mean"
            ] = float(
                np.mean(
                    [
                        event[
                            "split_gain"
                        ]
                        for event in accepted
                    ]
                )
                if accepted
                else math.nan
            )

    return result


def percentage(
    value: float,
) -> str:
    return f"{100.0 * value:.2f}%"


def point_delta(
    value: float,
) -> str:
    return f"{100.0 * value:+.2f} pp"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare GCFL+-GIN, HyTG-SP-GIN, "
            "and HyTG-Max2-Cheb."
        )
    )
    parser.add_argument(
        "--gcfl-gin-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--hytg-sp-gin-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--hytg-cheb-dir",
        type=Path,
        required=True,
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

    rows = [
        load_metrics(
            "GCFL+-GIN",
            args.gcfl_gin_dir,
            args.last_window,
        ),
        load_metrics(
            "HyTG-SP-GIN",
            args.hytg_sp_gin_dir,
            args.last_window,
        ),
        load_metrics(
            "HyTG-Max2-Cheb",
            args.hytg_cheb_dir,
            args.last_window,
        ),
    ]

    table = pd.DataFrame(rows)
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    table.to_csv(
        args.output_dir
        / "hytg_sp_gin_comparison.csv",
        index=False,
    )

    baseline = rows[0]
    proposed = rows[1]
    deltas = {
        key: (
            proposed[key]
            - baseline[key]
        )
        for key in [
            "selected_val_macro_f1",
            "selected_test_macro_f1",
            "selected_worst_test_macro_f1",
            "last_window_val_macro_f1",
            "val_macro_f1_auc",
        ]
    }

    if (
        deltas[
            "selected_val_macro_f1"
        ] > 0.0
        and deltas[
            "last_window_val_macro_f1"
        ] >= 0.0
        and deltas[
            "selected_test_macro_f1"
        ] >= 0.0
    ):
        decision = (
            "PASS_BEATS_GCFL_PLUS_GIN"
        )
    elif (
        proposed[
            "selected_val_macro_f1"
        ] >= 0.615
        and proposed[
            "selected_test_macro_f1"
        ] >= 0.640
        and proposed[
            "selected_worst_test_macro_f1"
        ] >= 0.460
    ):
        decision = (
            "PASS_MINIMUM_DEVELOPMENT_TARGET"
        )
    else:
        decision = (
            "FAIL_REVIEW_PROBE_OR_AGGREGATION"
        )

    report = {
        "decision": decision,
        "selection_protocol": (
            "Earliest maximum validation "
            "Macro-F1; test metrics are read "
            "from the same round."
        ),
        "hytg_sp_gin_minus_gcfl_plus_gin": (
            deltas
        ),
        "results": {
            row["method"]: row
            for row in rows
        },
    }

    (
        args.output_dir
        / "hytg_sp_gin_decision.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    print("=" * 126)
    print(
        "GIN-backbone spectral-probe comparison"
    )
    print("=" * 126)
    print(
        f"{'method':22s}"
        f"{'round':>8s}"
        f"{'Val F1':>11s}"
        f"{'Val Acc':>11s}"
        f"{'Test F1':>11s}"
        f"{'Worst F1':>11s}"
        f"{'Last Val':>11s}"
        f"{'Val AUC':>11s}"
        f"{'clusters':>11s}"
    )
    print("-" * 126)

    for row in rows:
        clusters = row.get(
            "final_cluster_sizes",
            "NA",
        )
        print(
            f"{row['method']:22s}"
            f"{row['selected_round']:>8d}"
            f"{percentage(row['selected_val_macro_f1']):>11s}"
            f"{percentage(row['selected_val_accuracy']):>11s}"
            f"{percentage(row['selected_test_macro_f1']):>11s}"
            f"{percentage(row['selected_worst_test_macro_f1']):>11s}"
            f"{percentage(row['last_window_val_macro_f1']):>11s}"
            f"{percentage(row['val_macro_f1_auc']):>11s}"
            f"{clusters:>11s}"
        )

    print("-" * 126)
    print(
        "HyTG-SP-GIN minus GCFL+-GIN:"
    )
    for key, value in deltas.items():
        print(
            f"  {key:40s}: "
            f"{point_delta(value)}"
        )

    print(f"\nDECISION: {decision}")
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
