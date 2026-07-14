#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


METRICS = {
    "round": [
        "current_round",
        "curr_round",
        "round",
        "round_idx",
    ],
    "val_acc": [
        "current_val_accuracy",
        "curr_val_accuracy",
        "val_accuracy",
        "accuracy_val",
        "val_acc",
    ],
    "val_f1": [
        "current_val_macro_f1",
        "curr_val_macro_f1",
        "val_macro_f1",
        "macro_f1_val",
        "val_f1",
    ],
    "test_acc": [
        "current_test_accuracy",
        "curr_test_accuracy",
        "test_accuracy",
        "accuracy_test",
        "test_acc",
    ],
    "test_f1": [
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "test_macro_f1",
        "macro_f1_test",
        "test_f1",
    ],
    "worst_val_f1": [
        "current_worst_val_macro_f1",
        "curr_worst_val_macro_f1",
        "worst_val_macro_f1",
    ],
    "worst_test_f1": [
        "current_worst_test_macro_f1",
        "curr_worst_test_macro_f1",
        "worst_test_macro_f1",
    ],
    "std_test_acc": [
        "current_std_test_accuracy",
        "curr_std_test_accuracy",
        "std_test_accuracy",
        "client_acc_std",
    ],
    "comm": [
        "current_total_comm_params",
        "curr_total_comm_params",
        "total_comm_params",
    ],
}

CLIENT_METRICS = {
    "round": [
        "current_round",
        "curr_round",
        "round",
    ],
    "client": [
        "client_id",
        "client",
        "client_idx",
        "cid",
    ],
    "val_f1": [
        "macro_f1_val",
        "val_macro_f1",
        "current_val_macro_f1",
        "val_f1",
    ],
    "test_f1": [
        "macro_f1_test",
        "test_macro_f1",
        "current_test_macro_f1",
        "test_f1",
    ],
    "test_acc": [
        "accuracy_test",
        "test_accuracy",
        "current_test_accuracy",
        "test_acc",
    ],
}


def normalize(value: str) -> str:
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


def find_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    exact = {
        str(column).lower(): str(column)
        for column in frame.columns
    }
    compact = {
        normalize(column): str(column)
        for column in frame.columns
    }
    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    for candidate in candidates:
        key = normalize(candidate)
        if key in compact:
            return compact[key]

    if required:
        raise KeyError(
            f"Missing one of {list(candidates)}; "
            f"available={list(frame.columns)}"
        )
    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def normalized_auc(series: pd.Series) -> float:
    values = numeric(series).dropna().to_numpy(float)
    if values.size == 0:
        return math.nan
    if values.size == 1:
        return float(values[0])
    area = (
        np.trapezoid(values, dx=1.0)
        if hasattr(np, "trapezoid")
        else np.trapz(values, dx=1.0)
    )
    return float(area / (values.size - 1))


def select_by_f1(curve: pd.DataFrame) -> pd.Series:
    return (
        curve.sort_values(
            [
                "val_macro_f1",
                "val_acc",
                "round",
            ],
            ascending=[
                False,
                False,
                True,
            ],
            kind="mergesort",
        )
        .iloc[0]
    )


def load_method(
    name: str,
    result_dir: Path,
    last_window: int,
) -> dict:
    metrics_path = result_dir / "metrics.csv"
    client_path = result_dir / "client_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not client_path.is_file():
        raise FileNotFoundError(client_path)

    raw = pd.read_csv(metrics_path)
    columns = {
        key: find_column(
            raw,
            candidates,
            required=key
            in {
                "round",
                "val_acc",
                "val_f1",
                "test_acc",
                "test_f1",
            },
        )
        for key, candidates in METRICS.items()
    }

    curve = pd.DataFrame(
        {
            "round": numeric(raw[columns["round"]]),
            "val_acc": numeric(raw[columns["val_acc"]]),
            "val_macro_f1": numeric(
                raw[columns["val_f1"]]
            ),
            "test_acc": numeric(
                raw[columns["test_acc"]]
            ),
            "test_macro_f1": numeric(
                raw[columns["test_f1"]]
            ),
        }
    )

    for key in [
        "worst_val_f1",
        "worst_test_f1",
        "std_test_acc",
        "comm",
    ]:
        column = columns[key]
        curve[key] = (
            numeric(raw[column])
            if column is not None
            else np.nan
        )

    curve = (
        curve.dropna(
            subset=[
                "round",
                "val_acc",
                "val_macro_f1",
            ]
        )
        .drop_duplicates(
            "round",
            keep="last",
        )
        .sort_values("round")
        .reset_index(drop=True)
    )

    selected = select_by_f1(curve)
    selected_round = int(selected["round"])

    client_raw = pd.read_csv(client_path)
    client_columns = {
        key: find_column(
            client_raw,
            candidates,
            required=key
            in {
                "round",
                "client",
                "val_f1",
                "test_f1",
                "test_acc",
            },
        )
        for key, candidates
        in CLIENT_METRICS.items()
    }
    selected_clients = client_raw[
        numeric(
            client_raw[
                client_columns["round"]
            ]
        )
        == selected_round
    ]

    client_val_f1 = numeric(
        selected_clients[
            client_columns["val_f1"]
        ]
    ).dropna().to_numpy(float)
    client_test_f1 = numeric(
        selected_clients[
            client_columns["test_f1"]
        ]
    ).dropna().to_numpy(float)
    client_test_acc = numeric(
        selected_clients[
            client_columns["test_acc"]
        ]
    ).dropna().to_numpy(float)

    worst_val_f1 = float(
        selected["worst_val_f1"]
    )
    if not math.isfinite(worst_val_f1):
        worst_val_f1 = float(
            client_val_f1.min()
        )

    worst_test_f1 = float(
        selected["worst_test_f1"]
    )
    if not math.isfinite(worst_test_f1):
        worst_test_f1 = float(
            client_test_f1.min()
        )

    std_test_acc = float(
        selected["std_test_acc"]
    )
    if not math.isfinite(std_test_acc):
        std_test_acc = float(
            client_test_acc.std(ddof=0)
        )

    tail = curve.iloc[
        -min(last_window, len(curve)):
    ]

    cluster = load_cluster_summary(
        result_dir
    )

    return {
        "method": name,
        "result_dir": str(result_dir),
        "num_rounds": float(len(curve)),
        "selected_round": float(
            selected_round
        ),
        "val_acc": float(
            selected["val_acc"]
        ),
        "val_macro_f1": float(
            selected["val_macro_f1"]
        ),
        "test_acc": float(
            selected["test_acc"]
        ),
        "test_macro_f1": float(
            selected["test_macro_f1"]
        ),
        "worst_val_macro_f1": worst_val_f1,
        "worst_test_macro_f1": worst_test_f1,
        "test_acc_std": std_test_acc,
        "last_window_val_macro_f1": float(
            tail["val_macro_f1"].mean()
        ),
        "val_macro_f1_auc": normalized_auc(
            curve["val_macro_f1"]
        ),
        "per_round_comm_params": float(
            selected["comm"]
        ),
        **cluster,
    }


def load_cluster_summary(
    result_dir: Path,
) -> dict:
    path = result_dir / "hytg_clusters.jsonl"
    defaults = {
        "final_cluster_count": math.nan,
        "max_cluster_count": math.nan,
        "first_split_round": math.nan,
        "final_cluster_sizes": "",
        "adapter_scale_mean_last": math.nan,
        "adapter_active_ratio_last": math.nan,
        "dispersion_mean_last": math.nan,
    }
    if not path.is_file():
        return defaults

    records = []
    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(
                    json.loads(line)
                )

    if not records:
        return defaults

    split_rounds = [
        int(record["round"])
        for record in records
        if record.get("split_events")
    ]
    counts = [
        len(
            record.get(
                "cluster_indices",
                [],
            )
        )
        for record in records
    ]
    last = records[-1]
    summary = last.get(
        "summary",
        {},
    )
    sizes = [
        len(cluster)
        for cluster in last.get(
            "cluster_indices",
            [],
        )
    ]

    return {
        "final_cluster_count": float(
            counts[-1]
        ),
        "max_cluster_count": float(
            max(counts)
        ),
        "first_split_round": (
            float(min(split_rounds))
            if split_rounds
            else math.nan
        ),
        "final_cluster_sizes": "-".join(
            str(value)
            for value in sorted(
                sizes,
                reverse=True,
            )
        ),
        "adapter_scale_mean_last": float(
            summary.get(
                "hytg_adapter_scale_mean",
                math.nan,
            )
        ),
        "adapter_active_ratio_last": float(
            summary.get(
                "hytg_adapter_active_ratio",
                math.nan,
            )
        ),
        "dispersion_mean_last": float(
            summary.get(
                "hytg_dispersion_mean",
                math.nan,
            )
        ),
    }


def pp(value: float) -> str:
    return f"{100.0 * value:+.2f} pp"


def pct(value: float) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{100.0 * value:.2f}%"


def decision(results: dict) -> tuple[str, dict]:
    gcfl = results["gcfl_plus"]
    cluster = results["hytg_cluster"]
    full = results["hytg_full"]

    delta = {
        "full_minus_gcfl_val_f1": (
            full["val_macro_f1"]
            - gcfl["val_macro_f1"]
        ),
        "full_minus_gcfl_worst_val_f1": (
            full["worst_val_macro_f1"]
            - gcfl["worst_val_macro_f1"]
        ),
        "full_minus_cluster_val_f1": (
            full["val_macro_f1"]
            - cluster["val_macro_f1"]
        ),
        "full_minus_cluster_worst_val_f1": (
            full["worst_val_macro_f1"]
            - cluster["worst_val_macro_f1"]
        ),
        "full_minus_gcfl_last_val_f1": (
            full[
                "last_window_val_macro_f1"
            ]
            - gcfl[
                "last_window_val_macro_f1"
            ]
        ),
        "full_minus_cluster_last_val_f1": (
            full[
                "last_window_val_macro_f1"
            ]
            - cluster[
                "last_window_val_macro_f1"
            ]
        ),
    }

    minimum_rounds = min(
        int(results[name]["num_rounds"])
        for name in [
            "gcfl_plus",
            "hytg_cluster",
            "hytg_full",
        ]
    )
    if minimum_rounds < 10:
        return (
            "SMOKE_ONLY_NO_ALGORITHM_DECISION",
            delta,
        )

    if (
        delta["full_minus_gcfl_val_f1"] >= 0.005
        and delta["full_minus_cluster_val_f1"] >= 0.005
        and delta[
            "full_minus_gcfl_worst_val_f1"
        ] >= -0.005
        and delta[
            "full_minus_cluster_worst_val_f1"
        ] >= -0.005
    ):
        label = (
            "HYTG_V1_STRONG_PASS_RUN_SECOND_DEV_SEED"
        )
    elif (
        delta["full_minus_cluster_val_f1"] >= 0.005
        and delta["full_minus_gcfl_val_f1"] >= -0.005
        and delta[
            "full_minus_cluster_last_val_f1"
        ] >= 0.0
    ):
        label = (
            "ADAPTER_CONTRIBUTION_PASS_"
            "CLUSTERING_NEEDS_VALIDATION"
        )
    elif (
        delta["full_minus_cluster_val_f1"] <= -0.01
    ):
        label = (
            "PRIVATE_ADAPTER_FAILED_"
            "DO_NOT_BUILD_TRANSFER_GAIN"
        )
    elif (
        delta["full_minus_gcfl_val_f1"] <= -0.01
        and delta["full_minus_cluster_val_f1"] < 0.005
    ):
        label = (
            "HYTG_V1_BELOW_GCFL_PLUS_"
            "INSPECT_CLUSTER_FORMATION"
        )
    else:
        label = (
            "INCONCLUSIVE_RUN_CLUSTER_DIAGNOSTICS"
        )

    return label, delta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gcfl-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--cluster-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--full-dir",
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

    results = {
        "gcfl_plus": load_method(
            "gcfl_plus",
            args.gcfl_dir,
            args.last_window,
        ),
        "hytg_cluster": load_method(
            "hytg_cluster",
            args.cluster_dir,
            args.last_window,
        ),
        "hytg_full": load_method(
            "hytg_full",
            args.full_dir,
            args.last_window,
        ),
    }
    label, delta = decision(results)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    comparison = pd.DataFrame(
        results.values()
    )
    comparison.to_csv(
        args.output_dir
        / "hytg_v1_comparison.csv",
        index=False,
    )

    report = {
        "decision": label,
        "validation_only_deltas": delta,
        "results": results,
        "selection_protocol": (
            "Earliest maximum validation Macro-F1; "
            "test metrics are read from that same round."
        ),
    }
    (
        args.output_dir
        / "hytg_v1_decision.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    print("=" * 118)
    print(
        "FedSLA-HyTG-v1 validation: "
        "GCFL+ / temporal cluster Cheb / cluster + private adapter"
    )
    print("=" * 118)
    print(
        f"{'method':18s}"
        f"{'round':>8s}"
        f"{'Val F1':>11s}"
        f"{'Val Acc':>11s}"
        f"{'Test F1':>11s}"
        f"{'Worst Test F1':>15s}"
        f"{'Last Val F1':>13s}"
        f"{'clusters':>10s}"
        f"{'adapter':>10s}"
    )
    print("-" * 118)

    for name in [
        "gcfl_plus",
        "hytg_cluster",
        "hytg_full",
    ]:
        row = results[name]
        clusters = (
            "NA"
            if not math.isfinite(
                row["final_cluster_count"]
            )
            else str(
                int(row["final_cluster_count"])
            )
        )
        adapter = pct(
            row["adapter_scale_mean_last"]
        )
        print(
            f"{name:18s}"
            f"{int(row['selected_round']):>8d}"
            f"{pct(row['val_macro_f1']):>11s}"
            f"{pct(row['val_acc']):>11s}"
            f"{pct(row['test_macro_f1']):>11s}"
            f"{pct(row['worst_test_macro_f1']):>15s}"
            f"{pct(row['last_window_val_macro_f1']):>13s}"
            f"{clusters:>10s}"
            f"{adapter:>10s}"
        )

    print("-" * 118)
    for key, value in delta.items():
        print(f"{key:45s}: {pp(value)}")
    print(f"\nDECISION: {label}")
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())