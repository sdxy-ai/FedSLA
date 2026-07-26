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


ROUND_COLUMNS = [
    "current_round",
    "curr_round",
    "round",
    "round_idx",
]

METRIC_COLUMNS = {
    "val_acc": [
        "current_val_accuracy",
        "curr_val_accuracy",
        "val_accuracy",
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
        "test_acc",
    ],
    "test_f1": [
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "test_macro_f1",
        "macro_f1_test",
        "test_f1",
    ],
    "worst_test_acc": [
        "current_worst_test_accuracy",
        "curr_worst_test_accuracy",
        "worst_test_accuracy",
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
    ],
    "upload": [
        "current_upload_params",
        "curr_upload_params",
        "upload_params",
    ],
    "download": [
        "current_download_params",
        "curr_download_params",
        "download_params",
    ],
    "comm": [
        "current_total_comm_params",
        "curr_total_comm_params",
        "total_comm_params",
    ],
}

CLIENT_COLUMNS = {
    "round": ROUND_COLUMNS,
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
        "curr_val_macro_f1",
        "val_f1",
    ],
    "test_f1": [
        "macro_f1_test",
        "test_macro_f1",
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "test_f1",
    ],
    "test_acc": [
        "accuracy_test",
        "test_accuracy",
        "current_test_accuracy",
        "curr_test_accuracy",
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
        key = candidate.lower()
        if key in exact:
            return exact[key]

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


def safe_float(value) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result


def select_round(curve: pd.DataFrame) -> pd.Series:
    # Primary rule: maximum validation Macro-F1.
    # Tie-breakers: validation accuracy, then earliest round.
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


def load_cluster_metadata(
    result_dir: Path,
) -> dict:
    path = result_dir / "hytg_clusters.jsonl"
    output = {
        "final_cluster_count": math.nan,
        "final_cluster_sizes": "",
        "accepted_split_count": 0,
        "rejected_split_count": 0,
        "accepted_split_gain_mean": math.nan,
        "accepted_split_gain_min": math.nan,
        "accepted_split_gain_max": math.nan,
        "first_split_round": math.nan,
    }
    if not path.is_file():
        return output

    accepted = []
    rejected = []
    last_clusters = []
    first_split_round = None

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        last_clusters = record.get(
            "cluster_indices",
            last_clusters,
        )

        events = record.get(
            "split_events",
            [],
        )
        if events and first_split_round is None:
            first_split_round = int(
                record["round"]
            )
        for event in events:
            accepted.append(
                safe_float(
                    event.get(
                        "split_gain",
                        math.nan,
                    )
                )
            )
        rejected.extend(
            record.get(
                "rejected_splits",
                [],
            )
        )

    finite_gains = [
        value
        for value in accepted
        if math.isfinite(value)
    ]
    sizes = sorted(
        [
            len(cluster)
            for cluster in last_clusters
        ],
        reverse=True,
    )

    output.update(
        {
            "final_cluster_count": float(
                len(last_clusters)
            ),
            "final_cluster_sizes": "-".join(
                str(value)
                for value in sizes
            ),
            "accepted_split_count": int(
                len(accepted)
            ),
            "rejected_split_count": int(
                len(rejected)
            ),
            "accepted_split_gain_mean": (
                float(np.mean(finite_gains))
                if finite_gains
                else math.nan
            ),
            "accepted_split_gain_min": (
                float(min(finite_gains))
                if finite_gains
                else math.nan
            ),
            "accepted_split_gain_max": (
                float(max(finite_gains))
                if finite_gains
                else math.nan
            ),
            "first_split_round": (
                float(first_split_round)
                if first_split_round is not None
                else math.nan
            ),
        }
    )
    return output


def load_method(
    name: str,
    result_dir: Path,
    last_window: int,
) -> dict:
    metrics_path = result_dir / "metrics.csv"
    clients_path = result_dir / "client_metrics.csv"

    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not clients_path.is_file():
        raise FileNotFoundError(clients_path)

    raw = pd.read_csv(metrics_path)
    round_column = find_column(
        raw,
        ROUND_COLUMNS,
    )

    mapped = {
        key: find_column(
            raw,
            candidates,
            required=key
            in {
                "val_acc",
                "val_f1",
                "test_acc",
                "test_f1",
            },
        )
        for key, candidates
        in METRIC_COLUMNS.items()
    }

    curve = pd.DataFrame(
        {
            "round": numeric(
                raw[round_column]
            ),
            "val_acc": numeric(
                raw[mapped["val_acc"]]
            ),
            "val_macro_f1": numeric(
                raw[mapped["val_f1"]]
            ),
            "test_acc": numeric(
                raw[mapped["test_acc"]]
            ),
            "test_macro_f1": numeric(
                raw[mapped["test_f1"]]
            ),
        }
    )

    for key in [
        "worst_test_acc",
        "worst_test_f1",
        "std_test_acc",
        "upload",
        "download",
        "comm",
    ]:
        column = mapped[key]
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
                "test_acc",
                "test_macro_f1",
            ]
        )
        .drop_duplicates(
            "round",
            keep="last",
        )
        .sort_values("round")
        .reset_index(drop=True)
    )

    selected = select_round(curve)
    selected_round = int(
        selected["round"]
    )

    client_raw = pd.read_csv(
        clients_path
    )
    client_columns = {
        key: find_column(
            client_raw,
            candidates,
            required=True,
        )
        for key, candidates
        in CLIENT_COLUMNS.items()
    }
    selected_clients = client_raw[
        numeric(
            client_raw[
                client_columns["round"]
            ]
        )
        == selected_round
    ].copy()

    if selected_clients.empty:
        raise RuntimeError(
            f"No client rows for selected round "
            f"{selected_round}: {result_dir}"
        )

    selected_clients["client_id_normalized"] = (
        numeric(
            selected_clients[
                client_columns["client"]
            ]
        ).astype(int)
    )
    selected_clients["selected_val_f1"] = (
        numeric(
            selected_clients[
                client_columns["val_f1"]
            ]
        )
    )
    selected_clients["selected_test_f1"] = (
        numeric(
            selected_clients[
                client_columns["test_f1"]
            ]
        )
    )
    selected_clients["selected_test_acc"] = (
        numeric(
            selected_clients[
                client_columns["test_acc"]
            ]
        )
    )

    worst_test_f1 = safe_float(
        selected["worst_test_f1"]
    )
    if not math.isfinite(worst_test_f1):
        worst_test_f1 = float(
            selected_clients[
                "selected_test_f1"
            ].min()
        )

    worst_test_acc = safe_float(
        selected["worst_test_acc"]
    )
    if not math.isfinite(worst_test_acc):
        worst_test_acc = float(
            selected_clients[
                "selected_test_acc"
            ].min()
        )

    std_test_acc = safe_float(
        selected["std_test_acc"]
    )
    if not math.isfinite(std_test_acc):
        std_test_acc = float(
            selected_clients[
                "selected_test_acc"
            ].std(ddof=0)
        )

    tail = curve.iloc[
        -min(last_window, len(curve)):
    ]

    output = {
        "method": name,
        "result_dir": str(result_dir),
        "round_count": int(len(curve)),
        "selected_round": selected_round,
        "selected_val_acc": float(
            selected["val_acc"]
        ),
        "selected_val_macro_f1": float(
            selected["val_macro_f1"]
        ),
        "selected_test_acc": float(
            selected["test_acc"]
        ),
        "selected_test_macro_f1": float(
            selected["test_macro_f1"]
        ),
        "selected_worst_test_acc": worst_test_acc,
        "selected_worst_test_macro_f1": worst_test_f1,
        "selected_test_acc_std": std_test_acc,
        "best_val_macro_f1": float(
            curve["val_macro_f1"].max()
        ),
        "last_window_val_macro_f1": float(
            tail["val_macro_f1"].mean()
        ),
        "last_window_test_macro_f1": float(
            tail["test_macro_f1"].mean()
        ),
        "val_macro_f1_auc": normalized_auc(
            curve["val_macro_f1"]
        ),
        "test_macro_f1_auc": normalized_auc(
            curve["test_macro_f1"]
        ),
        "per_round_upload_params": safe_float(
            selected["upload"]
        ),
        "per_round_download_params": safe_float(
            selected["download"]
        ),
        "per_round_total_comm_params": safe_float(
            selected["comm"]
        ),
        **load_cluster_metadata(
            result_dir
        ),
    }

    return output, selected_clients[
        [
            "client_id_normalized",
            "selected_val_f1",
            "selected_test_f1",
            "selected_test_acc",
        ]
    ]


def percent(value: float) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{100.0 * value:.2f}%"


def pp(value: float) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{100.0 * value:+.2f} pp"


def make_decision(
    gcfl: dict,
    hytg: dict,
) -> tuple[str, dict]:
    delta = {
        "selected_val_macro_f1": (
            hytg[
                "selected_val_macro_f1"
            ]
            - gcfl[
                "selected_val_macro_f1"
            ]
        ),
        "selected_test_macro_f1": (
            hytg[
                "selected_test_macro_f1"
            ]
            - gcfl[
                "selected_test_macro_f1"
            ]
        ),
        "selected_worst_test_macro_f1": (
            hytg[
                "selected_worst_test_macro_f1"
            ]
            - gcfl[
                "selected_worst_test_macro_f1"
            ]
        ),
        "last_window_val_macro_f1": (
            hytg[
                "last_window_val_macro_f1"
            ]
            - gcfl[
                "last_window_val_macro_f1"
            ]
        ),
        "val_macro_f1_auc": (
            hytg[
                "val_macro_f1_auc"
            ]
            - gcfl[
                "val_macro_f1_auc"
            ]
        ),
    }

    if gcfl["round_count"] != hytg["round_count"]:
        decision = "INVALID_DIFFERENT_ROUND_COUNTS"
    elif (
        delta[
            "selected_val_macro_f1"
        ] >= 0.005
        and delta[
            "last_window_val_macro_f1"
        ] >= 0.0
        and delta[
            "selected_worst_test_macro_f1"
        ] >= -0.005
    ):
        decision = (
            "PASS_RUN_SECOND_SEED"
        )
    elif (
        delta[
            "selected_val_macro_f1"
        ] >= 0.0
        and delta[
            "val_macro_f1_auc"
        ] >= 0.0
    ):
        decision = (
            "WEAK_PASS_REPEAT_SEED4_AT_50_ROUNDS"
        )
    elif (
        delta[
            "selected_val_macro_f1"
        ] <= -0.01
        and delta[
            "last_window_val_macro_f1"
        ] <= -0.005
    ):
        decision = (
            "FAIL_INSPECT_CLUSTER_OVER_SPLITTING"
        )
    else:
        decision = (
            "INCONCLUSIVE_CHECK_CLIENT_LEVEL_EFFECTS"
        )

    return decision, delta


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validation-primary comparison of "
            "GCFL+ and FedSLA-HyTG-Cluster."
        )
    )
    parser.add_argument(
        "--gcfl-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--hytg-dir",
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

    gcfl, gcfl_clients = load_method(
        "gcfl_plus",
        args.gcfl_dir,
        args.last_window,
    )
    hytg, hytg_clients = load_method(
        "hytg_cluster",
        args.hytg_dir,
        args.last_window,
    )

    decision, deltas = make_decision(
        gcfl,
        hytg,
    )

    paired = gcfl_clients.merge(
        hytg_clients,
        on="client_id_normalized",
        suffixes=(
            "_gcfl",
            "_hytg",
        ),
        validate="one_to_one",
    )
    paired["delta_test_f1"] = (
        paired[
            "selected_test_f1_hytg"
        ]
        - paired[
            "selected_test_f1_gcfl"
        ]
    )
    paired["delta_test_acc"] = (
        paired[
            "selected_test_acc_hytg"
        ]
        - paired[
            "selected_test_acc_gcfl"
        ]
    )
    paired["delta_val_f1"] = (
        paired[
            "selected_val_f1_hytg"
        ]
        - paired[
            "selected_val_f1_gcfl"
        ]
    )

    paired_summary = {
        "client_count": int(len(paired)),
        "test_f1_better_count": int(
            (
                paired["delta_test_f1"]
                > 1e-12
            ).sum()
        ),
        "test_f1_tie_count": int(
            (
                paired["delta_test_f1"]
                .abs()
                <= 1e-12
            ).sum()
        ),
        "test_f1_worse_count": int(
            (
                paired["delta_test_f1"]
                < -1e-12
            ).sum()
        ),
        "mean_client_test_f1_delta": float(
            paired["delta_test_f1"].mean()
        ),
        "median_client_test_f1_delta": float(
            paired["delta_test_f1"].median()
        ),
        "mean_client_test_acc_delta": float(
            paired["delta_test_acc"].mean()
        ),
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    comparison = pd.DataFrame(
        [gcfl, hytg]
    )
    comparison.to_csv(
        args.output_dir
        / "hytg_vs_gcfl_comparison.csv",
        index=False,
    )
    paired.to_csv(
        args.output_dir
        / "hytg_vs_gcfl_client_pairs.csv",
        index=False,
    )

    report = {
        "decision": decision,
        "selection_protocol": (
            "Select the earliest round with maximum "
            "validation Macro-F1; use test metrics "
            "from that same round."
        ),
        "deltas_hytg_minus_gcfl": deltas,
        "paired_client_summary": paired_summary,
        "gcfl_plus": gcfl,
        "hytg_cluster": hytg,
    }
    (
        args.output_dir
        / "hytg_vs_gcfl_decision.json"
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
        "GCFL+ vs FedSLA-HyTG-Cluster "
        "(validation Macro-F1 selection)"
    )
    print("=" * 126)
    print(
        f"{'method':18s}"
        f"{'round':>8s}"
        f"{'Val F1':>11s}"
        f"{'Val Acc':>11s}"
        f"{'Test F1':>11s}"
        f"{'Worst F1':>11s}"
        f"{'Last Val F1':>13s}"
        f"{'Val AUC':>11s}"
        f"{'clusters':>10s}"
        f"{'sizes':>10s}"
    )
    print("-" * 126)

    for row in [gcfl, hytg]:
        clusters = (
            "NA"
            if not math.isfinite(
                row["final_cluster_count"]
            )
            else str(
                int(
                    row[
                        "final_cluster_count"
                    ]
                )
            )
        )
        sizes = (
            row["final_cluster_sizes"]
            or "NA"
        )
        print(
            f"{row['method']:18s}"
            f"{row['selected_round']:>8d}"
            f"{percent(row['selected_val_macro_f1']):>11s}"
            f"{percent(row['selected_val_acc']):>11s}"
            f"{percent(row['selected_test_macro_f1']):>11s}"
            f"{percent(row['selected_worst_test_macro_f1']):>11s}"
            f"{percent(row['last_window_val_macro_f1']):>13s}"
            f"{percent(row['val_macro_f1_auc']):>11s}"
            f"{clusters:>10s}"
            f"{sizes:>10s}"
        )

    print("-" * 126)
    for key, value in deltas.items():
        print(
            f"{key:42s}: {pp(value)}"
        )

    print(
        "\nClient-level selected-round Test F1: "
        f"{paired_summary['test_f1_better_count']} better / "
        f"{paired_summary['test_f1_tie_count']} tie / "
        f"{paired_summary['test_f1_worse_count']} worse"
    )
    print(
        "Mean client Test F1 delta: "
        f"{pp(paired_summary['mean_client_test_f1_delta'])}"
    )
    print(
        "Accepted HyTG splits: "
        f"{hytg['accepted_split_count']}; "
        "rejected: "
        f"{hytg['rejected_split_count']}; "
        "mean gain: "
        f"{percent(hytg['accepted_split_gain_mean'])}"
    )
    print(f"\nDECISION: {decision}")
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())