#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Strict paper-level analyzer for topology-skew graph classification.

Protocol
--------
Datasets : PROTEINS, NCI1, DD
Clients  : 10
Rounds   : 100
Seeds    : 0, 1, 2

Methods
-------
FedSLA-Cal or FedSLA-Val
GCFL+
FedStar
FedSSP

Important
---------
1. Each method/dataset/seed is resolved to exactly one formal result directory.
2. The selected checkpoint is the earliest round attaining the maximum
   validation Macro-F1.
3. Test metrics are never used for checkpoint selection.
4. Smoke, debug, 2-round, 30-round, topology-5 and alternative GCFL runs
   are excluded by construction.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


DATASETS = ("PROTEINS", "NCI1", "DD")
SEEDS = (0, 1, 2)
ROUNDS = 100
CLIENTS = 10

BASELINE_METHODS = ("GCFL+", "FedStar", "FedSSP")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a strict paper main table for FedSLA, GCFL+, "
            "FedStar and FedSSP."
        )
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("./results"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. If omitted, it is generated from the "
            "FedSLA protocol."
        ),
    )
    parser.add_argument(
        "--fedsla-protocol",
        choices=("calibration", "official_val"),
        default="calibration",
        help=(
            "calibration: independent calibration set, recommended for "
            "the paper main table; official_val: validation-gated variant."
        ),
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=20000,
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260716,
    )
    return parser.parse_args()


def resolve_column(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    *,
    required: bool = True,
) -> str | None:
    for column in candidates:
        if column in frame.columns:
            return column

    if required:
        raise KeyError(
            "None of the required columns were found.\n"
            f"Candidates: {list(candidates)}\n"
            f"Available: {frame.columns.tolist()}"
        )

    return None


def dataset_token(dataset: str) -> str:
    return dataset.lower()


def fedsla_label(protocol: str) -> str:
    if protocol == "calibration":
        return "FedSLA-Cal"
    return "FedSLA-Val"


def exact_directory(
    root: Path,
    method: str,
    dataset: str,
    seed: int,
    protocol: str,
) -> Path | None:
    ds = dataset_token(dataset)

    if method in ("FedSLA-Cal", "FedSLA-Val"):
        if protocol == "calibration":
            name = (
                f"topo10_fedsla_v21_calibration_100r_{ds}_"
                f"hytg_sp_gin_soft_v21_100r_seed_{seed}"
            )
        else:
            name = (
                f"topo10_fedsla_v21_full_100r_{ds}_"
                f"hytg_sp_gin_soft_v21_100r_seed_{seed}"
            )
        return root / name

    if method == "FedStar":
        return root / (
            f"topo10_decisionv1_{ds}_fedstar_100r_seed_{seed}"
        )

    if method == "GCFL+":
        return root / (
            f"topo10_decisionv1_{ds}_gcfl_plus_100r_seed_{seed}"
        )

    if method == "FedSSP":
        batch_size = 2 if dataset == "DD" else 4
        return root / (
            f"topo10_fedssp_strict_bs{batch_size}_{ds}_"
            f"fedssp_100r_seed_{seed}"
        )

    raise ValueError(f"Unsupported method: {method}")


def fedssp_fallback_candidates(
    root: Path,
    dataset: str,
    seed: int,
) -> list[Path]:
    """
    Supports harmless naming differences caused by PREFIX handling, while
    still requiring one unique completed strict run.
    """
    ds = dataset_token(dataset)
    batch_size = 2 if dataset == "DD" else 4

    candidates = []

    for path in root.glob(
        f"*fedssp_strict_bs{batch_size}*{ds}*fedssp_100r_seed_{seed}"
    ):
        if not path.is_dir():
            continue

        name = path.name.lower()

        excluded_tokens = (
            "smoke",
            "debug",
            "2r",
            "30r",
            "archive",
            "failed",
        )

        if any(token in name for token in excluded_tokens):
            continue

        if "topo10" not in name:
            continue

        candidates.append(path)

    return sorted(set(candidates))


def resolve_run_directory(
    root: Path,
    method: str,
    dataset: str,
    seed: int,
    protocol: str,
) -> Path:
    exact = exact_directory(
        root,
        method,
        dataset,
        seed,
        protocol,
    )

    if exact is not None and exact.is_dir():
        return exact

    if method == "FedSSP":
        candidates = fedssp_fallback_candidates(
            root,
            dataset,
            seed,
        )

        if len(candidates) == 1:
            return candidates[0]

        if not candidates:
            raise FileNotFoundError(
                "FedSSP formal result was not found.\n"
                f"Expected canonical path: {exact}\n"
                f"Dataset={dataset}, seed={seed}"
            )

        formatted = "\n".join(
            f"  - {path}" for path in candidates
        )
        raise RuntimeError(
            "Multiple FedSSP formal candidates were found. "
            "The analyzer refuses to guess.\n"
            f"Dataset={dataset}, seed={seed}\n"
            f"{formatted}"
        )

    raise FileNotFoundError(
        "Formal result directory was not found:\n"
        f"  method={method}\n"
        f"  dataset={dataset}\n"
        f"  seed={seed}\n"
        f"  expected={exact}"
    )


def validate_metrics_rounds(
    metrics: pd.DataFrame,
    round_column: str,
    path: Path,
) -> tuple[int, int, int]:
    rounds = (
        pd.to_numeric(
            metrics[round_column],
            errors="raise",
        )
        .astype(int)
    )

    unique_rounds = sorted(rounds.unique().tolist())

    expected = list(range(ROUNDS))

    if unique_rounds != expected:
        raise RuntimeError(
            f"Incomplete or invalid global rounds: {path}\n"
            f"Expected 0..{ROUNDS - 1}; "
            f"found count={len(unique_rounds)}, "
            f"min={min(unique_rounds) if unique_rounds else None}, "
            f"max={max(unique_rounds) if unique_rounds else None}"
        )

    return (
        len(metrics),
        len(unique_rounds),
        int(rounds.max()),
    )


def validate_client_metrics(
    path: Path,
) -> tuple[int, int, int, int]:
    client_path = path / "client_metrics.csv"

    if not client_path.is_file():
        raise FileNotFoundError(client_path)

    frame = pd.read_csv(client_path)

    round_column = resolve_column(
        frame,
        (
            "current_round",
            "curr_round",
            "round",
        ),
    )
    client_column = resolve_column(
        frame,
        (
            "client_id",
            "client",
            "client_idx",
            "cid",
        ),
    )

    pairs = (
        frame[
            [
                round_column,
                client_column,
            ]
        ]
        .drop_duplicates()
    )

    unique_rounds = int(
        pairs[round_column].nunique()
    )
    unique_clients = int(
        pairs[client_column].nunique()
    )
    pair_count = int(len(pairs))

    if unique_rounds != ROUNDS:
        raise RuntimeError(
            f"Client metrics have {unique_rounds} rounds, "
            f"expected {ROUNDS}: {client_path}"
        )

    if unique_clients != CLIENTS:
        raise RuntimeError(
            f"Client metrics have {unique_clients} clients, "
            f"expected {CLIENTS}: {client_path}"
        )

    if pair_count != ROUNDS * CLIENTS:
        raise RuntimeError(
            f"Client metrics have {pair_count} round-client pairs, "
            f"expected {ROUNDS * CLIENTS}: {client_path}"
        )

    return (
        len(frame),
        unique_rounds,
        unique_clients,
        pair_count,
    )


def numeric_value(
    row: pd.Series,
    column: str | None,
    *,
    default: float = math.nan,
) -> float:
    if column is None:
        return default

    value = row[column]

    if pd.isna(value):
        return default

    return float(value)


def series_mean(
    frame: pd.DataFrame,
    column: str | None,
) -> float:
    if column is None:
        return math.nan

    values = pd.to_numeric(
        frame[column],
        errors="coerce",
    )

    return float(values.mean())


def series_sum(
    frame: pd.DataFrame,
    column: str | None,
) -> float:
    if column is None:
        return math.nan

    values = pd.to_numeric(
        frame[column],
        errors="coerce",
    )

    return float(values.sum())


def normalized_auc(
    rounds: np.ndarray,
    values: np.ndarray,
) -> float:
    mask = np.isfinite(rounds) & np.isfinite(values)

    x = rounds[mask]
    y = values[mask]

    if len(x) < 2:
        return math.nan

    span = float(x[-1] - x[0])

    if span <= 0:
        return float(np.mean(y))

    return float(np.trapz(y, x) / span)


def analyze_run(
    path: Path,
    method: str,
    dataset: str,
    seed: int,
) -> tuple[dict, dict]:
    metrics_path = path / "metrics.csv"

    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)

    frame = pd.read_csv(metrics_path)

    round_column = resolve_column(
        frame,
        (
            "current_round",
            "curr_round",
            "round",
        ),
    )
    val_f1_column = resolve_column(
        frame,
        (
            "current_val_macro_f1",
            "curr_val_macro_f1",
            "val_macro_f1",
        ),
    )
    test_f1_column = resolve_column(
        frame,
        (
            "current_test_macro_f1",
            "curr_test_macro_f1",
            "test_macro_f1",
            "test_f1",
        ),
    )
    val_accuracy_column = resolve_column(
        frame,
        (
            "current_val_accuracy",
            "curr_val_accuracy",
            "val_accuracy",
            "val_acc",
        ),
    )
    test_accuracy_column = resolve_column(
        frame,
        (
            "current_test_accuracy",
            "curr_test_accuracy",
            "test_accuracy",
            "test_acc",
        ),
    )

    worst_test_f1_column = resolve_column(
        frame,
        (
            "current_worst_test_macro_f1",
            "worst_test_macro_f1",
            "worst_test_f1",
        ),
        required=False,
    )
    std_test_f1_column = resolve_column(
        frame,
        (
            "current_std_test_macro_f1",
            "std_test_macro_f1",
            "std_test_f1",
        ),
        required=False,
    )
    upload_column = resolve_column(
        frame,
        (
            "current_upload_params",
            "upload_params",
        ),
        required=False,
    )
    download_column = resolve_column(
        frame,
        (
            "current_download_params",
            "download_params",
        ),
        required=False,
    )
    total_comm_column = resolve_column(
        frame,
        (
            "current_total_comm_params",
            "total_comm_params",
        ),
        required=False,
    )
    private_params_column = resolve_column(
        frame,
        (
            "current_supa_spectral_parameter_count_mean",
            "current_adapter_params_avg",
            "adapter_params_avg",
            "adapter_params",
        ),
        required=False,
    )
    total_model_params_column = resolve_column(
        frame,
        (
            "total_model_params",
            "current_total_model_params",
        ),
        required=False,
    )

    global_rows, global_rounds, max_round = (
        validate_metrics_rounds(
            frame,
            round_column,
            metrics_path,
        )
    )

    (
        client_rows,
        client_rounds,
        client_count,
        round_client_pairs,
    ) = validate_client_metrics(path)

    frame = frame.copy()
    frame[round_column] = pd.to_numeric(
        frame[round_column],
        errors="raise",
    ).astype(int)

    frame[val_f1_column] = pd.to_numeric(
        frame[val_f1_column],
        errors="coerce",
    )

    frame = frame.sort_values(
        round_column,
        kind="stable",
    ).reset_index(drop=True)

    if frame[val_f1_column].isna().all():
        raise RuntimeError(
            f"Validation Macro-F1 is entirely NaN: {metrics_path}"
        )

    max_val_f1 = float(
        frame[val_f1_column].max()
    )

    candidate_mask = np.isclose(
        frame[val_f1_column].to_numpy(float),
        max_val_f1,
        rtol=0.0,
        atol=1e-12,
    )

    selected = (
        frame.loc[candidate_mask]
        .sort_values(
            round_column,
            kind="stable",
        )
        .iloc[0]
    )

    selected_round = int(
        selected[round_column]
    )

    tail = frame.tail(20)

    if total_comm_column is not None:
        comm_per_round = series_mean(
            frame,
            total_comm_column,
        )
        comm_total = series_sum(
            frame,
            total_comm_column,
        )
    else:
        upload_per_round = series_mean(
            frame,
            upload_column,
        )
        download_per_round = series_mean(
            frame,
            download_column,
        )
        upload_total = series_sum(
            frame,
            upload_column,
        )
        download_total = series_sum(
            frame,
            download_column,
        )

        comm_per_round = (
            upload_per_round
            + download_per_round
        )
        comm_total = (
            upload_total
            + download_total
        )

    upload_per_round = series_mean(
        frame,
        upload_column,
    )
    download_per_round = series_mean(
        frame,
        download_column,
    )
    upload_total = series_sum(
        frame,
        upload_column,
    )
    download_total = series_sum(
        frame,
        download_column,
    )

    round_values = frame[
        round_column
    ].to_numpy(float)

    val_f1_values = pd.to_numeric(
        frame[val_f1_column],
        errors="coerce",
    ).to_numpy(float)

    result = {
        "method": method,
        "dataset": dataset,
        "seed": seed,
        "result_dir": str(path.resolve()),
        "selection_rule": (
            "earliest_max_validation_macro_f1"
        ),
        "selected_round": selected_round,
        "selected_val_accuracy": numeric_value(
            selected,
            val_accuracy_column,
        ),
        "selected_test_accuracy": numeric_value(
            selected,
            test_accuracy_column,
        ),
        "selected_val_macro_f1": numeric_value(
            selected,
            val_f1_column,
        ),
        "selected_test_macro_f1": numeric_value(
            selected,
            test_f1_column,
        ),
        "selected_worst_test_macro_f1": numeric_value(
            selected,
            worst_test_f1_column,
        ),
        "selected_std_test_macro_f1": numeric_value(
            selected,
            std_test_f1_column,
        ),
        "last20_test_macro_f1": series_mean(
            tail,
            test_f1_column,
        ),
        "last20_worst_test_macro_f1": series_mean(
            tail,
            worst_test_f1_column,
        ),
        "normalized_val_macro_f1_auc": normalized_auc(
            round_values,
            val_f1_values,
        ),
        "upload_params_per_round": upload_per_round,
        "download_params_per_round": download_per_round,
        "total_comm_params_per_round": comm_per_round,
        "upload_params_100r": upload_total,
        "download_params_100r": download_total,
        "total_comm_params_100r": comm_total,
        "private_params_per_client": numeric_value(
            selected,
            private_params_column,
            default=0.0,
        ),
        "total_model_params": numeric_value(
            selected,
            total_model_params_column,
        ),
    }

    validation = {
        "method": method,
        "dataset": dataset,
        "seed": seed,
        "result_dir": str(path.resolve()),
        "metrics_rows": global_rows,
        "global_rounds": global_rounds,
        "max_round": max_round,
        "client_metric_rows": client_rows,
        "client_rounds": client_rounds,
        "clients": client_count,
        "round_client_pairs": round_client_pairs,
        "selected_round": selected_round,
        "complete": True,
    }

    return result, validation


def mean_std_text(
    mean: float,
    std: float,
    scale: float = 100.0,
) -> str:
    if not np.isfinite(mean):
        return ""

    if not np.isfinite(std):
        std = 0.0

    return (
        f"{mean * scale:.2f}"
        f" ± "
        f"{std * scale:.2f}"
    )


def bootstrap_mean_ci(
    values: Iterable[float],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(
        list(values),
        dtype=float,
    )
    array = array[np.isfinite(array)]

    if len(array) == 0:
        return math.nan, math.nan

    rng = np.random.default_rng(seed)

    draws = rng.choice(
        array,
        size=(samples, len(array)),
        replace=True,
    )

    means = draws.mean(axis=1)

    low, high = np.percentile(
        means,
        [2.5, 97.5],
    )

    return float(low), float(high)


def paired_comparisons(
    per_seed: pd.DataFrame,
    target_method: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = (
        "selected_test_macro_f1",
        "selected_worst_test_macro_f1",
        "last20_test_macro_f1",
        "normalized_val_macro_f1_auc",
    )

    target = per_seed[
        per_seed["method"] == target_method
    ].copy()

    detailed_rows = []
    summary_rows = []

    for baseline in BASELINE_METHODS:
        other = per_seed[
            per_seed["method"] == baseline
        ].copy()

        merged = target.merge(
            other,
            on=[
                "dataset",
                "seed",
            ],
            suffixes=(
                "_fedsla",
                "_baseline",
            ),
            validate="one_to_one",
        )

        if len(merged) != len(DATASETS) * len(SEEDS):
            raise RuntimeError(
                f"Expected 9 paired rows for "
                f"{target_method} vs {baseline}, "
                f"found {len(merged)}."
            )

        for metric in metrics:
            fedsla_column = f"{metric}_fedsla"
            baseline_column = f"{metric}_baseline"

            delta = (
                merged[fedsla_column]
                - merged[baseline_column]
            )

            for index, row in merged.iterrows():
                detailed_rows.append({
                    "comparison": (
                        f"{target_method}-minus-{baseline}"
                    ),
                    "metric": metric,
                    "dataset": row["dataset"],
                    "seed": int(row["seed"]),
                    "fedsla_value": row[fedsla_column],
                    "baseline_value": row[baseline_column],
                    "delta_pp": float(
                        delta.loc[index] * 100.0
                    ),
                })

            delta_pp = (
                delta.to_numpy(float) * 100.0
            )
            finite = delta_pp[
                np.isfinite(delta_pp)
            ]

            low, high = bootstrap_mean_ci(
                finite,
                samples=bootstrap_samples,
                seed=(
                    bootstrap_seed
                    + len(summary_rows)
                ),
            )

            if len(finite) > 1:
                std = float(
                    finite.std(ddof=1)
                )
            else:
                std = 0.0

            if std > 0:
                cohen_dz = float(
                    finite.mean() / std
                )
            else:
                cohen_dz = math.nan

            tolerance = 1e-10

            summary_rows.append({
                "comparison": (
                    f"{target_method}-minus-{baseline}"
                ),
                "metric": metric,
                "n_pairs": len(finite),
                "delta_mean_pp": float(
                    finite.mean()
                ),
                "delta_std_pp": std,
                "bootstrap_95ci_low_pp": low,
                "bootstrap_95ci_high_pp": high,
                "paired_cohen_dz": cohen_dz,
                "wins": int(
                    (finite > tolerance).sum()
                ),
                "ties": int(
                    (
                        np.abs(finite)
                        <= tolerance
                    ).sum()
                ),
                "losses": int(
                    (finite < -tolerance).sum()
                ),
            })

    return (
        pd.DataFrame(detailed_rows),
        pd.DataFrame(summary_rows),
    )


def build_aggregate(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    metrics = (
        "selected_test_accuracy",
        "selected_test_macro_f1",
        "selected_worst_test_macro_f1",
        "selected_std_test_macro_f1",
        "last20_test_macro_f1",
        "last20_worst_test_macro_f1",
        "normalized_val_macro_f1_auc",
        "total_comm_params_per_round",
        "total_comm_params_100r",
        "private_params_per_client",
        "total_model_params",
    )

    aggregations = {
        "runs": (
            "seed",
            "count",
        ),
        "selected_round_mean": (
            "selected_round",
            "mean",
        ),
        "selected_round_std": (
            "selected_round",
            "std",
        ),
    }

    for metric in metrics:
        aggregations[f"{metric}_mean"] = (
            metric,
            "mean",
        )
        aggregations[f"{metric}_std"] = (
            metric,
            "std",
        )

    aggregate = (
        per_seed.groupby(
            [
                "method",
                "dataset",
            ],
            sort=False,
        )
        .agg(**aggregations)
        .reset_index()
    )

    if not (
        aggregate["runs"]
        == len(SEEDS)
    ).all():
        invalid = aggregate[
            aggregate["runs"]
            != len(SEEDS)
        ]
        raise RuntimeError(
            "Each method/dataset must contain exactly "
            f"{len(SEEDS)} seeds.\n"
            f"{invalid.to_string(index=False)}"
        )

    return aggregate


def build_metric_table(
    aggregate: pd.DataFrame,
    mean_column: str,
    std_column: str,
    method_order: Sequence[str],
) -> pd.DataFrame:
    rows = []

    for method in method_order:
        row = {
            "Method": method,
        }

        dataset_means = []

        for dataset in DATASETS:
            selected = aggregate[
                (aggregate["method"] == method)
                & (
                    aggregate["dataset"]
                    == dataset
                )
            ]

            if len(selected) != 1:
                raise RuntimeError(
                    f"Expected one aggregate row for "
                    f"{method}/{dataset}, found "
                    f"{len(selected)}."
                )

            record = selected.iloc[0]
            mean = float(
                record[mean_column]
            )
            std = float(
                record[std_column]
            )

            row[dataset] = mean_std_text(
                mean,
                std,
            )
            dataset_means.append(mean)

        row["Average"] = (
            f"{np.mean(dataset_means) * 100.0:.2f}"
        )
        rows.append(row)

    table = pd.DataFrame(rows)

    ranks = []

    for dataset in DATASETS:
        dataset_rows = (
            aggregate[
                aggregate["dataset"] == dataset
            ][
                [
                    "method",
                    mean_column,
                ]
            ]
            .copy()
        )

        dataset_rows["rank"] = (
            dataset_rows[mean_column]
            .rank(
                ascending=False,
                method="average",
            )
        )
        dataset_rows["dataset"] = dataset
        ranks.append(dataset_rows)

    rank_frame = pd.concat(
        ranks,
        ignore_index=True,
    )

    average_rank = (
        rank_frame.groupby("method")["rank"]
        .mean()
        .to_dict()
    )

    table["Average Rank"] = table[
        "Method"
    ].map(
        lambda method: (
            f"{average_rank[method]:.2f}"
        )
    )

    return table


def latex_escape(text: str) -> str:
    return (
        text.replace("_", r"\_")
        .replace("+", r"\texttt{+}")
    )


def write_latex_table(
    table: pd.DataFrame,
    output_path: Path,
    caption: str,
    label: str,
) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        (
            "Method & PROTEINS & NCI1 & DD & "
            "Average & Avg. Rank \\\\"
        ),
        r"\midrule",
    ]

    for _, row in table.iterrows():
        lines.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                latex_escape(
                    str(row["Method"])
                ),
                row["PROTEINS"],
                row["NCI1"],
                row["DD"],
                row["Average"],
                row["Average Rank"],
            )
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()

    root = args.result_root.resolve()

    if not root.is_dir():
        raise FileNotFoundError(root)

    target_method = fedsla_label(
        args.fedsla_protocol
    )

    method_order = (
        target_method,
        "GCFL+",
        "FedStar",
        "FedSSP",
    )

    if args.out_dir is None:
        protocol_suffix = (
            "calibration"
            if args.fedsla_protocol
            == "calibration"
            else "official_val"
        )
        output_dir = root / (
            "analysis_paper_main_table_v2_"
            f"{protocol_suffix}"
        )
    else:
        output_dir = args.out_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed_rows = []
    validation_rows = []
    manifest_rows = []

    for method in method_order:
        for dataset in DATASETS:
            for seed in SEEDS:
                path = resolve_run_directory(
                    root,
                    method,
                    dataset,
                    seed,
                    args.fedsla_protocol,
                )

                result, validation = analyze_run(
                    path,
                    method,
                    dataset,
                    seed,
                )

                per_seed_rows.append(result)
                validation_rows.append(validation)
                manifest_rows.append({
                    "method": method,
                    "dataset": dataset,
                    "seed": seed,
                    "result_dir": str(
                        path.resolve()
                    ),
                })

    per_seed = pd.DataFrame(
        per_seed_rows
    )
    validation = pd.DataFrame(
        validation_rows
    )
    manifest = pd.DataFrame(
        manifest_rows
    )

    expected_runs = (
        len(method_order)
        * len(DATASETS)
        * len(SEEDS)
    )

    if len(per_seed) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} runs, "
            f"found {len(per_seed)}."
        )

    duplicate_keys = per_seed.duplicated(
        subset=[
            "method",
            "dataset",
            "seed",
        ],
        keep=False,
    )

    if duplicate_keys.any():
        raise RuntimeError(
            "Duplicate method/dataset/seed rows found:\n"
            + per_seed.loc[
                duplicate_keys,
                [
                    "method",
                    "dataset",
                    "seed",
                    "result_dir",
                ],
            ].to_string(index=False)
        )

    aggregate = build_aggregate(
        per_seed
    )

    main_f1_table = build_metric_table(
        aggregate,
        mean_column=(
            "selected_test_macro_f1_mean"
        ),
        std_column=(
            "selected_test_macro_f1_std"
        ),
        method_order=method_order,
    )

    worst_f1_table = build_metric_table(
        aggregate,
        mean_column=(
            "selected_worst_test_macro_f1_mean"
        ),
        std_column=(
            "selected_worst_test_macro_f1_std"
        ),
        method_order=method_order,
    )

    accuracy_table = build_metric_table(
        aggregate,
        mean_column=(
            "selected_test_accuracy_mean"
        ),
        std_column=(
            "selected_test_accuracy_std"
        ),
        method_order=method_order,
    )

    paired_detail, paired_summary = (
        paired_comparisons(
            per_seed,
            target_method=target_method,
            bootstrap_samples=(
                args.bootstrap_samples
            ),
            bootstrap_seed=(
                args.bootstrap_seed
            ),
        )
    )

    communication = aggregate[
        [
            "method",
            "dataset",
            "runs",
            "total_comm_params_per_round_mean",
            "total_comm_params_per_round_std",
            "total_comm_params_100r_mean",
            "total_comm_params_100r_std",
            "private_params_per_client_mean",
            "total_model_params_mean",
        ]
    ].copy()

    per_seed.to_csv(
        output_dir / "per_seed_results.csv",
        index=False,
    )
    aggregate.to_csv(
        output_dir / "aggregate_results.csv",
        index=False,
    )
    validation.to_csv(
        output_dir / "validation_report.csv",
        index=False,
    )
    manifest.to_csv(
        output_dir / "source_manifest.csv",
        index=False,
    )
    main_f1_table.to_csv(
        output_dir / "table_main_macro_f1.csv",
        index=False,
    )
    worst_f1_table.to_csv(
        output_dir / "table_worst_macro_f1.csv",
        index=False,
    )
    accuracy_table.to_csv(
        output_dir / "table_accuracy.csv",
        index=False,
    )
    communication.to_csv(
        output_dir / "table_communication.csv",
        index=False,
    )
    paired_detail.to_csv(
        output_dir / "paired_deltas_per_seed.csv",
        index=False,
    )
    paired_summary.to_csv(
        output_dir / "paired_deltas_summary.csv",
        index=False,
    )

    write_latex_table(
        main_f1_table,
        output_dir / "table_main_macro_f1.tex",
        caption=(
            "Test Macro-F1 under topology-skew "
            "federated graph classification. "
            "Results are reported as mean $\\pm$ "
            "standard deviation over three seeds."
        ),
        label="tab:main_macro_f1",
    )

    write_latex_table(
        worst_f1_table,
        output_dir / "table_worst_macro_f1.tex",
        caption=(
            "Worst-client Test Macro-F1 under "
            "topology skew."
        ),
        label="tab:worst_macro_f1",
    )

    print("=" * 120)
    print("STRICT SOURCE MANIFEST")
    print("=" * 120)
    print(
        manifest.to_string(
            index=False,
        )
    )

    print("\n" + "=" * 120)
    print("VALIDATION REPORT")
    print("=" * 120)
    print(
        validation[
            [
                "method",
                "dataset",
                "seed",
                "global_rounds",
                "client_rounds",
                "clients",
                "round_client_pairs",
                "selected_round",
                "complete",
            ]
        ].to_string(
            index=False,
        )
    )

    print("\n" + "=" * 120)
    print("MAIN TABLE: TEST MACRO-F1 (%)")
    print("=" * 120)
    print(
        main_f1_table.to_string(
            index=False,
        )
    )

    print("\n" + "=" * 120)
    print("WORST-CLIENT TEST MACRO-F1 (%)")
    print("=" * 120)
    print(
        worst_f1_table.to_string(
            index=False,
        )
    )

    print("\n" + "=" * 120)
    print(
        f"PAIRED COMPARISONS: "
        f"{target_method} MINUS BASELINES"
    )
    print("=" * 120)
    print(
        paired_summary.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print(
        "\nSaved:",
        output_dir,
    )


if __name__ == "__main__":
    main()
