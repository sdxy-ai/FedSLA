#!/usr/bin/env python3
"""
Recompute strict-v2 BPN results under two fair evaluation policies.

Policies
--------
1. sample_weighted:
   - validation metrics are weighted by the number of validation graphs
     in each client's canonical split;
   - test metrics are weighted by the number of test graphs;
   - the best round is selected by sample-weighted validation Accuracy.

2. macro_client:
   - each client has equal weight;
   - the best round is selected by mean client validation Accuracy.

For BOTH policies, worst-client metrics and client standard deviations are
computed across the three clients at that policy's validation-selected round.

This script rebuilds every method from client_metrics.csv. It does not trust
the old best_* columns in metrics.csv, so FedSSP is reselected fairly.

Expected result directories
---------------------------
strictv2_bpn_fedavg_gin_seed{seed}_seed_{seed}
strictv2_bpn_fedprox_gin_mu1e3_seed{seed}_seed_{seed}
strictv2_bpn_fedssp_official_seed{seed}_seed_{seed}
strictv2_bpn_global_cheb_k7_seed{seed}_seed_{seed}
strictv2_bpn_fedsla_alpha0_k7_r1_seed{seed}_seed_{seed}
strictv2_bpn_fedsla_supa_v2_center_adapt_beta01_tau05_seed{seed}_seed_{seed}

Example
-------
python scripts/analyze_bpn_strict_v2_dual.py \
  --root results \
  --split_dir results/canonical_splits \
  --out_dir paper_tables/strictv2_dual \
  --rounds 100 \
  --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


METHODS: Sequence[Tuple[str, str]] = [
    (
        "FedAvg-GIN",
        "strictv2_bpn_fedavg_gin_seed{seed}",
    ),
    (
        "FedProx-GIN",
        "strictv2_bpn_fedprox_gin_mu1e3_seed{seed}",
    ),
    (
        "FedSSP-official-strict",
        "strictv2_bpn_fedssp_official_seed{seed}",
    ),
    (
        "Global-Cheb",
        "strictv2_bpn_global_cheb_k7_seed{seed}",
    ),
    (
        "FedSLA-alpha0",
        "strictv2_bpn_fedsla_alpha0_k7_r1_seed{seed}",
    ),
    (
        "FedSLA-SUPA-v2",
        (
            "strictv2_bpn_fedsla_supa_v2_"
            "center_adapt_beta01_tau05_seed{seed}"
        ),
    ),
]

CLIENT_NAMES = {
    0: "BZR",
    1: "PROTEINS",
    2: "NCI1",
}

POLICIES = ("sample_weighted", "macro_client")


CLIENT_COLUMNS: Dict[str, Sequence[str]] = {
    "round": ("round", "current_round"),
    "client_id": ("client_id", "client"),
    "dataset": ("dataset", "dataset_name"),
    "val_accuracy": (
        "val_accuracy",
        "accuracy_val",
        "val_acc",
    ),
    "test_accuracy": (
        "test_accuracy",
        "accuracy_test",
        "test_acc",
    ),
    "val_macro_f1": (
        "val_macro_f1",
        "macro_f1_val",
    ),
    "test_macro_f1": (
        "test_macro_f1",
        "macro_f1_test",
    ),
}

METRIC_COLUMNS: Dict[str, Sequence[str]] = {
    "round": ("current_round", "round", "curr_round"),
    "upload": (
        "current_upload_params",
        "upload_params",
        "upload",
    ),
    "download": (
        "current_download_params",
        "download_params",
        "download",
    ),
    "adapter": (
        "current_adapter_params_avg",
        "adapter_params_avg",
    ),
    "total_model": ("total_model_params",),
    "old_best_round": ("best_round",),
    "old_best_test_accuracy": (
        "best_test_accuracy",
        "best_acc",
    ),
    "old_best_test_macro_f1": (
        "best_test_macro_f1",
        "best_macro_f1",
    ),
}


def find_col(
    df: pd.DataFrame,
    candidates: Sequence[str],
) -> Optional[str]:
    return next(
        (name for name in candidates if name in df.columns),
        None,
    )


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        columns = list(df.columns)
        output = [
            "| " + " | ".join(columns) + " |",
            "|" + "|".join(["---"] * len(columns)) + "|",
        ]
        for _, row in df.iterrows():
            output.append(
                "| "
                + " | ".join(
                    str(row[column])
                    for column in columns
                )
                + " |"
            )
        return "\n".join(output)


def fmt(
    values: Iterable[float],
    digits: int = 4,
) -> str:
    series = pd.Series(
        list(values),
        dtype=float,
    ).dropna()

    if series.empty:
        return "-"

    if len(series) == 1:
        return f"{series.iloc[0]:.{digits}f}"

    return (
        f"{series.mean():.{digits}f} ± "
        f"{series.std(ddof=1):.{digits}f}"
    )


def parse_seeds(text: str) -> List[int]:
    return [
        int(item)
        for item in text.replace(" ", ",").split(",")
        if item.strip()
    ]


def read_split_sizes(
    split_path: Path,
) -> Dict[int, Dict[str, object]]:
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Missing canonical split: {split_path}"
        )

    with split_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        payload = json.load(file)

    output: Dict[int, Dict[str, object]] = {}

    for client in payload.get("clients", []):
        client_id = int(client["client_id"])
        output[client_id] = {
            "dataset": str(
                client.get(
                    "dataset",
                    CLIENT_NAMES.get(
                        client_id,
                        client_id,
                    ),
                )
            ),
            "train_size": len(client["train_idx"]),
            "val_size": len(client["val_idx"]),
            "test_size": len(client["test_idx"]),
            "num_graphs": int(
                client.get(
                    "num_graphs",
                    len(client["train_idx"])
                    + len(client["val_idx"])
                    + len(client["test_idx"]),
                )
            ),
        }

    expected = set(CLIENT_NAMES)
    missing = expected - set(output)

    if missing:
        raise ValueError(
            f"{split_path} is missing clients: "
            f"{sorted(missing)}"
        )

    return output


def normalize_client_metrics(
    client_path: Path,
    split_sizes: Dict[int, Dict[str, object]],
) -> pd.DataFrame:
    if not client_path.is_file():
        raise FileNotFoundError(
            f"Missing client metrics: {client_path}"
        )

    raw = pd.read_csv(client_path)

    if raw.empty:
        raise ValueError(
            f"Empty client metrics: {client_path}"
        )

    selected: Dict[str, str] = {}

    for canonical, candidates in CLIENT_COLUMNS.items():
        column = find_col(raw, candidates)

        if canonical == "dataset" and column is None:
            continue

        if column is None:
            raise KeyError(
                f"{client_path} has no column for "
                f"{canonical}; tried {list(candidates)}"
            )

        selected[canonical] = column

    normalized = pd.DataFrame(
        {
            "round": pd.to_numeric(
                raw[selected["round"]],
                errors="raise",
            ).astype(int),
            "client_id": pd.to_numeric(
                raw[selected["client_id"]],
                errors="raise",
            ).astype(int),
            "val_accuracy": pd.to_numeric(
                raw[selected["val_accuracy"]],
                errors="raise",
            ),
            "test_accuracy": pd.to_numeric(
                raw[selected["test_accuracy"]],
                errors="raise",
            ),
            "val_macro_f1": pd.to_numeric(
                raw[selected["val_macro_f1"]],
                errors="raise",
            ),
            "test_macro_f1": pd.to_numeric(
                raw[selected["test_macro_f1"]],
                errors="raise",
            ),
        }
    )

    if "dataset" in selected:
        normalized["dataset"] = (
            raw[selected["dataset"]].astype(str)
        )
    else:
        normalized["dataset"] = normalized[
            "client_id"
        ].map(
            lambda client_id: str(
                split_sizes[int(client_id)]["dataset"]
            )
        )

    normalized["val_size"] = normalized[
        "client_id"
    ].map(
        lambda client_id: int(
            split_sizes[int(client_id)]["val_size"]
        )
    )
    normalized["test_size"] = normalized[
        "client_id"
    ].map(
        lambda client_id: int(
            split_sizes[int(client_id)]["test_size"]
        )
    )
    normalized["num_graphs"] = normalized[
        "client_id"
    ].map(
        lambda client_id: int(
            split_sizes[int(client_id)]["num_graphs"]
        )
    )

    duplicated = normalized.duplicated(
        subset=["round", "client_id"],
        keep=False,
    )

    if duplicated.any():
        bad = normalized.loc[
            duplicated,
            ["round", "client_id"],
        ]
        raise ValueError(
            "Duplicate round/client rows in "
            f"{client_path}:\n{bad}"
        )

    return normalized.sort_values(
        ["round", "client_id"]
    ).reset_index(drop=True)


def weighted_mean(
    values: pd.Series,
    weights: pd.Series,
) -> float:
    values_np = values.to_numpy(dtype=float)
    weights_np = weights.to_numpy(dtype=float)

    return float(
        np.average(
            values_np,
            weights=weights_np,
        )
    )


def build_round_metrics(
    clients: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []

    for round_id, group in clients.groupby(
        "round",
        sort=True,
    ):
        group = group.sort_values("client_id")

        if set(group["client_id"]) != set(CLIENT_NAMES):
            raise ValueError(
                f"Round {round_id} does not contain exactly "
                f"clients {sorted(CLIENT_NAMES)}"
            )

        test_acc = group[
            "test_accuracy"
        ].to_numpy(dtype=float)
        test_f1 = group[
            "test_macro_f1"
        ].to_numpy(dtype=float)
        val_acc = group[
            "val_accuracy"
        ].to_numpy(dtype=float)
        val_f1 = group[
            "val_macro_f1"
        ].to_numpy(dtype=float)

        rows.append(
            {
                "round": int(round_id),

                "sw_val_accuracy": weighted_mean(
                    group["val_accuracy"],
                    group["val_size"],
                ),
                "sw_test_accuracy": weighted_mean(
                    group["test_accuracy"],
                    group["test_size"],
                ),
                "sw_val_macro_f1": weighted_mean(
                    group["val_macro_f1"],
                    group["val_size"],
                ),
                "sw_test_macro_f1": weighted_mean(
                    group["test_macro_f1"],
                    group["test_size"],
                ),

                "mc_val_accuracy": float(
                    np.mean(val_acc)
                ),
                "mc_test_accuracy": float(
                    np.mean(test_acc)
                ),
                "mc_val_macro_f1": float(
                    np.mean(val_f1)
                ),
                "mc_test_macro_f1": float(
                    np.mean(test_f1)
                ),

                "worst_val_accuracy": float(
                    np.min(val_acc)
                ),
                "worst_test_accuracy": float(
                    np.min(test_acc)
                ),
                "worst_val_macro_f1": float(
                    np.min(val_f1)
                ),
                "worst_test_macro_f1": float(
                    np.min(test_f1)
                ),
                "std_val_accuracy": float(
                    np.std(val_acc, ddof=0)
                ),
                "std_test_accuracy": float(
                    np.std(test_acc, ddof=0)
                ),
                "std_val_macro_f1": float(
                    np.std(val_f1, ddof=0)
                ),
                "std_test_macro_f1": float(
                    np.std(test_f1, ddof=0)
                ),
            }
        )

    return pd.DataFrame(rows)


def select_best_row(
    rounds: pd.DataFrame,
    policy: str,
    tie_break: str,
) -> pd.Series:
    if policy == "sample_weighted":
        selection_column = "sw_val_accuracy"
    elif policy == "macro_client":
        selection_column = "mc_val_accuracy"
    else:
        raise ValueError(policy)

    best_value = rounds[selection_column].max()

    candidates = rounds[
        np.isclose(
            rounds[selection_column],
            best_value,
            rtol=0.0,
            atol=1e-12,
        )
    ].sort_values("round")

    if tie_break == "earliest":
        return candidates.iloc[0]

    if tie_break == "latest":
        return candidates.iloc[-1]

    raise ValueError(tie_break)


def metric_scalar(
    metrics: pd.DataFrame,
    key: str,
) -> float:
    column = find_col(
        metrics,
        METRIC_COLUMNS[key],
    )

    if column is None:
        return np.nan

    value = pd.to_numeric(
        pd.Series([metrics.iloc[-1][column]]),
        errors="coerce",
    ).iloc[0]

    return (
        float(value)
        if pd.notna(value)
        else np.nan
    )


def communication_stats(
    method: str,
    metrics: pd.DataFrame,
    num_clients: int,
) -> Dict[str, float]:
    reported_upload = metric_scalar(
        metrics,
        "upload",
    )
    reported_download = metric_scalar(
        metrics,
        "download",
    )
    adapter = metric_scalar(
        metrics,
        "adapter",
    )
    total_model = metric_scalar(
        metrics,
        "total_model",
    )

    if method == "FedSSP-official-strict":
        # The official strict runner records one shared model copy,
        # whereas OpenFGL records total system traffic across clients.
        system_upload = (
            reported_upload * num_clients
            if math.isfinite(reported_upload)
            else np.nan
        )
        system_download = (
            reported_download * num_clients
            if math.isfinite(reported_download)
            else np.nan
        )

        # This is based on the model whose parameter counts were saved
        # by the runner. It is more accurate than reporting zero, but
        # should be described as the recorded-model estimate.
        local_private = (
            total_model - reported_upload
            if (
                math.isfinite(total_model)
                and math.isfinite(reported_upload)
            )
            else np.nan
        )
    else:
        system_upload = reported_upload
        system_download = reported_download
        local_private = adapter

    return {
        "reported_upload_params": reported_upload,
        "reported_download_params": reported_download,
        "system_upload_params": system_upload,
        "system_download_params": system_download,
        "local_private_params": local_private,
        "total_model_params": total_model,
    }


def read_old_best(
    metrics: pd.DataFrame,
) -> Dict[str, float]:
    output: Dict[str, float] = {}

    for key in (
        "old_best_round",
        "old_best_test_accuracy",
        "old_best_test_macro_f1",
    ):
        output[key] = metric_scalar(
            metrics,
            key,
        )

    return output


def process_run(
    root: Path,
    split_dir: Path,
    method: str,
    template: str,
    seed: int,
    expected_rounds: int,
    tie_break: str,
) -> Tuple[
    List[Dict[str, object]],
    List[Dict[str, object]],
    pd.DataFrame,
]:
    experiment = template.format(seed=seed)
    result_dir = root / f"{experiment}_seed_{seed}"
    metrics_path = result_dir / "metrics.csv"
    client_path = result_dir / "client_metrics.csv"

    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Missing metrics: {metrics_path}"
        )

    metrics = pd.read_csv(metrics_path)

    if metrics.empty:
        raise ValueError(
            f"Empty metrics: {metrics_path}"
        )

    metric_round_col = find_col(
        metrics,
        METRIC_COLUMNS["round"],
    )

    if metric_round_col is None:
        raise KeyError(
            f"No round column in {metrics_path}"
        )

    last_round = int(
        pd.to_numeric(
            metrics[metric_round_col],
            errors="raise",
        ).iloc[-1]
    )

    if (
        len(metrics) < expected_rounds
        or last_round < expected_rounds - 1
    ):
        raise ValueError(
            f"Incomplete run {result_dir}: "
            f"rows={len(metrics)}, "
            f"last_round={last_round}"
        )

    split_path = (
        split_dir / f"bpn_seed{seed}.json"
    )
    split_sizes = read_split_sizes(split_path)
    clients = normalize_client_metrics(
        client_path,
        split_sizes,
    )

    unique_rounds = clients["round"].nunique()

    if (
        unique_rounds < expected_rounds
        or clients["round"].max()
        < expected_rounds - 1
    ):
        raise ValueError(
            f"Incomplete client metrics {client_path}: "
            f"rounds={unique_rounds}, "
            f"last_round={clients['round'].max()}"
        )

    rounds = build_round_metrics(clients)
    comm = communication_stats(
        method,
        metrics,
        num_clients=len(split_sizes),
    )
    old_best = read_old_best(metrics)

    run_rows: List[Dict[str, object]] = []
    selected_clients: List[Dict[str, object]] = []

    for policy in POLICIES:
        best = select_best_row(
            rounds,
            policy,
            tie_break,
        )
        best_round = int(best["round"])

        if policy == "sample_weighted":
            prefix = "sw"
        else:
            prefix = "mc"

        row: Dict[str, object] = {
            "method": method,
            "seed": seed,
            "policy": policy,
            "result_dir": str(result_dir),
            "best_round": best_round,
            "best_val_accuracy": float(
                best[f"{prefix}_val_accuracy"]
            ),
            "best_test_accuracy": float(
                best[f"{prefix}_test_accuracy"]
            ),
            "best_val_macro_f1": float(
                best[f"{prefix}_val_macro_f1"]
            ),
            "best_test_macro_f1": float(
                best[f"{prefix}_test_macro_f1"]
            ),
            "best_worst_val_accuracy": float(
                best["worst_val_accuracy"]
            ),
            "best_worst_test_accuracy": float(
                best["worst_test_accuracy"]
            ),
            "best_worst_val_macro_f1": float(
                best["worst_val_macro_f1"]
            ),
            "best_worst_test_macro_f1": float(
                best["worst_test_macro_f1"]
            ),
            "best_std_val_accuracy": float(
                best["std_val_accuracy"]
            ),
            "best_std_test_accuracy": float(
                best["std_test_accuracy"]
            ),
            "best_std_val_macro_f1": float(
                best["std_val_macro_f1"]
            ),
            "best_std_test_macro_f1": float(
                best["std_test_macro_f1"]
            ),
            **comm,
            **old_best,
        }
        run_rows.append(row)

        selected = clients[
            clients["round"] == best_round
        ].copy()

        for _, client in selected.iterrows():
            selected_clients.append(
                {
                    "method": method,
                    "seed": seed,
                    "policy": policy,
                    "best_round": best_round,
                    "client_id": int(
                        client["client_id"]
                    ),
                    "dataset": str(
                        client["dataset"]
                    ),
                    "val_size": int(
                        client["val_size"]
                    ),
                    "test_size": int(
                        client["test_size"]
                    ),
                    "val_accuracy": float(
                        client["val_accuracy"]
                    ),
                    "test_accuracy": float(
                        client["test_accuracy"]
                    ),
                    "val_macro_f1": float(
                        client["val_macro_f1"]
                    ),
                    "test_macro_f1": float(
                        client["test_macro_f1"]
                    ),
                }
            )

    rounds = rounds.copy()
    rounds.insert(0, "method", method)
    rounds.insert(1, "seed", seed)

    return run_rows, selected_clients, rounds


def build_summary(
    runs: pd.DataFrame,
    policy: str,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for method, _ in METHODS:
        subset = runs[
            (runs["method"] == method)
            & (runs["policy"] == policy)
        ]

        rows.append(
            {
                "Method": method,
                "Runs": len(subset),
                "Seeds": (
                    ",".join(
                        map(
                            str,
                            sorted(
                                subset["seed"]
                                .astype(int)
                                .tolist()
                            ),
                        )
                    )
                    if len(subset)
                    else "-"
                ),
                "Best Acc": fmt(
                    subset["best_test_accuracy"]
                ),
                "Best Macro-F1": fmt(
                    subset["best_test_macro_f1"]
                ),
                "Worst-client Acc": fmt(
                    subset[
                        "best_worst_test_accuracy"
                    ]
                ),
                "Worst-client Macro-F1": fmt(
                    subset[
                        "best_worst_test_macro_f1"
                    ]
                ),
                "Client Acc Std": fmt(
                    subset[
                        "best_std_test_accuracy"
                    ]
                ),
                "System upload/round": fmt(
                    subset["system_upload_params"],
                    digits=0,
                ),
                "System download/round": fmt(
                    subset["system_download_params"],
                    digits=0,
                ),
                "Local private params": fmt(
                    subset["local_private_params"],
                    digits=0,
                ),
            }
        )

    return pd.DataFrame(rows)


def build_paired_deltas(
    runs: pd.DataFrame,
    policy: str,
) -> pd.DataFrame:
    filtered = runs[
        runs["policy"] == policy
    ]
    supa = filtered[
        filtered["method"]
        == "FedSLA-SUPA-v2"
    ].set_index("seed")

    comparisons = [
        "FedSLA-alpha0",
        "Global-Cheb",
        "FedSSP-official-strict",
    ]
    metrics = [
        "best_test_accuracy",
        "best_test_macro_f1",
        "best_worst_test_accuracy",
        "best_worst_test_macro_f1",
    ]

    rows: List[Dict[str, object]] = []

    for comparator_name in comparisons:
        comparator = filtered[
            filtered["method"] == comparator_name
        ].set_index("seed")
        common = sorted(
            set(supa.index)
            & set(comparator.index)
        )

        for metric in metrics:
            deltas = [
                float(
                    supa.loc[seed, metric]
                    - comparator.loc[seed, metric]
                )
                for seed in common
            ]
            rows.append(
                {
                    "Policy": policy,
                    "Comparison": (
                        "SUPA - "
                        + comparator_name
                    ),
                    "Metric": metric,
                    "Seeds": ",".join(
                        map(str, common)
                    ),
                    "Mean delta": (
                        float(np.mean(deltas))
                        if deltas
                        else np.nan
                    ),
                    "Std delta": (
                        float(
                            np.std(
                                deltas,
                                ddof=1,
                            )
                        )
                        if len(deltas) > 1
                        else np.nan
                    ),
                    "Wins": int(
                        sum(
                            delta > 1e-12
                            for delta in deltas
                        )
                    ),
                    "Ties": int(
                        sum(
                            abs(delta) <= 1e-12
                            for delta in deltas
                        )
                    ),
                    "Losses": int(
                        sum(
                            delta < -1e-12
                            for delta in deltas
                        )
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_client_summary(
    selected_clients: pd.DataFrame,
    policy: str,
) -> pd.DataFrame:
    subset = selected_clients[
        selected_clients["policy"] == policy
    ]

    grouped = (
        subset.groupby(
            ["method", "client_id", "dataset"],
            sort=False,
        )
        .agg(
            runs=("seed", "count"),
            accuracy_mean=(
                "test_accuracy",
                "mean",
            ),
            accuracy_std=(
                "test_accuracy",
                "std",
            ),
            f1_mean=(
                "test_macro_f1",
                "mean",
            ),
            f1_std=(
                "test_macro_f1",
                "std",
            ),
        )
        .reset_index()
    )

    grouped["Accuracy"] = grouped.apply(
        lambda row: (
            f"{row.accuracy_mean:.4f} ± "
            f"{0.0 if pd.isna(row.accuracy_std) else row.accuracy_std:.4f}"
        ),
        axis=1,
    )
    grouped["Macro-F1"] = grouped.apply(
        lambda row: (
            f"{row.f1_mean:.4f} ± "
            f"{0.0 if pd.isna(row.f1_std) else row.f1_std:.4f}"
        ),
        axis=1,
    )

    return grouped[
        [
            "method",
            "dataset",
            "runs",
            "Accuracy",
            "Macro-F1",
        ]
    ]


def build_fedssp_reselection(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "seed",
        "policy",
        "old_best_round",
        "best_round",
        "old_best_test_accuracy",
        "best_test_accuracy",
        "old_best_test_macro_f1",
        "best_test_macro_f1",
    ]

    return runs[
        runs["method"]
        == "FedSSP-official-strict"
    ][columns].sort_values(
        ["seed", "policy"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="results",
    )
    parser.add_argument(
        "--split_dir",
        default="results/canonical_splits",
    )
    parser.add_argument(
        "--out_dir",
        default="paper_tables/strictv2_dual",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2",
    )
    parser.add_argument(
        "--tie_break",
        choices=["earliest", "latest"],
        default="earliest",
        help=(
            "How to resolve exactly tied validation Accuracy. "
            "Default earliest matches OpenFGL's strict-improvement rule."
        ),
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
    )
    args = parser.parse_args()

    root = Path(args.root)
    split_dir = Path(args.split_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seeds = parse_seeds(args.seeds)
    run_rows: List[Dict[str, object]] = []
    client_rows: List[Dict[str, object]] = []
    round_frames: List[pd.DataFrame] = []
    errors: List[str] = []

    for method, template in METHODS:
        for seed in seeds:
            try:
                (
                    rows,
                    selected,
                    round_metrics,
                ) = process_run(
                    root=root,
                    split_dir=split_dir,
                    method=method,
                    template=template,
                    seed=seed,
                    expected_rounds=args.rounds,
                    tie_break=args.tie_break,
                )
                run_rows.extend(rows)
                client_rows.extend(selected)
                round_frames.append(round_metrics)
            except Exception as error:
                errors.append(
                    f"{method}, seed={seed}: "
                    f"{type(error).__name__}: {error}"
                )

    if errors and not args.allow_missing:
        raise RuntimeError(
            "Strict-v2 dual-policy analysis failed:\n- "
            + "\n- ".join(errors)
        )

    if not run_rows:
        raise RuntimeError(
            "No complete strict-v2 runs were found."
        )

    runs = pd.DataFrame(run_rows).sort_values(
        ["policy", "method", "seed"]
    ).reset_index(drop=True)
    runs.to_csv(
        out_dir / "bpn_strict_v2_dual_run_level.csv",
        index=False,
    )

    selected_clients = pd.DataFrame(
        client_rows
    ).sort_values(
        ["policy", "method", "seed", "client_id"]
    ).reset_index(drop=True)
    selected_clients.to_csv(
        out_dir
        / "bpn_strict_v2_dual_client_level.csv",
        index=False,
    )

    all_rounds = pd.concat(
        round_frames,
        ignore_index=True,
    )
    all_rounds.to_csv(
        out_dir
        / "bpn_strict_v2_recomputed_round_metrics.csv",
        index=False,
    )

    for policy in POLICIES:
        summary = build_summary(
            runs,
            policy,
        )
        summary.to_csv(
            out_dir / f"table_{policy}.csv",
            index=False,
        )
        (
            out_dir / f"table_{policy}.md"
        ).write_text(
            safe_markdown(summary),
            encoding="utf-8",
        )

        deltas = build_paired_deltas(
            runs,
            policy,
        )
        deltas.to_csv(
            out_dir
            / f"paired_deltas_{policy}.csv",
            index=False,
        )
        (
            out_dir
            / f"paired_deltas_{policy}.md"
        ).write_text(
            safe_markdown(deltas),
            encoding="utf-8",
        )

        client_summary = build_client_summary(
            selected_clients,
            policy,
        )
        client_summary.to_csv(
            out_dir
            / f"clients_{policy}.csv",
            index=False,
        )
        (
            out_dir
            / f"clients_{policy}.md"
        ).write_text(
            safe_markdown(client_summary),
            encoding="utf-8",
        )

    fedssp_reselection = build_fedssp_reselection(
        runs
    )
    fedssp_reselection.to_csv(
        out_dir / "fedssp_best_round_reselection.csv",
        index=False,
    )
    (
        out_dir / "fedssp_best_round_reselection.md"
    ).write_text(
        safe_markdown(fedssp_reselection),
        encoding="utf-8",
    )

    completeness = pd.DataFrame(
        [
            {
                "status": (
                    "PASS"
                    if not errors
                    else "PARTIAL"
                ),
                "message": (
                    (
                        f"All {len(METHODS) * len(seeds)} "
                        "runs were recomputed under both policies."
                    )
                    if not errors
                    else error
                ),
            }
            for error in (
                errors
                if errors
                else [""]
            )
        ]
    )
    completeness.to_csv(
        out_dir / "completeness.csv",
        index=False,
    )

    print("\n=== Sample-weighted policy ===")
    print(
        safe_markdown(
            build_summary(
                runs,
                "sample_weighted",
            )
        )
    )

    print("\n=== Macro-client policy ===")
    print(
        safe_markdown(
            build_summary(
                runs,
                "macro_client",
            )
        )
    )

    print("\n=== FedSSP best-round reselection ===")
    print(
        safe_markdown(
            fedssp_reselection
        )
    )

    print(
        "\nSaved dual-policy analysis to: "
        f"{out_dir.resolve()}"
    )

    if errors:
        print("\nSkipped runs:")
        for error in errors:
            print(f"- {error}")


if __name__ == "__main__":
    main()
