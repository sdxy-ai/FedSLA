#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_DATASETS = (
    "PROTEINS",
    "NCI1",
    "DD",
)
DEFAULT_SEEDS = (
    0,
    1,
    2,
)
METHODS = (
    "alpha0",
    "hard_v20",
    "soft",
    "soft_ema_anchor",
)
METRICS = (
    "val_f1",
    "test_f1",
    "worst_f1",
    "last10_val_f1",
    "last10_test_f1",
    "last10_worst_f1",
    "val_auc",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(
            DEFAULT_DATASETS
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(
            DEFAULT_SEEDS
        ),
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--baseline-rounds",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=20000,
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260715,
    )
    return parser.parse_args()


def resolve(
    frame: pd.DataFrame,
    names: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    for name in names:
        if name in frame.columns:
            return name

    if required:
        raise KeyError(
            f"Missing {list(names)}; "
            f"available={frame.columns.tolist()}"
        )

    return None


def finite_float(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        result = float(value)
    except (
        TypeError,
        ValueError,
    ):
        return float(default)

    return (
        result
        if math.isfinite(result)
        else float(default)
    )


def result_directory(
    root: Path,
    dataset: str,
    method: str,
    seed: int,
    rounds: int,
    baseline_rounds: int,
) -> Path:
    dataset_lower = dataset.lower()

    if method == "alpha0":
        name = (
            "topo10_hytg_sp_gin_v20_"
            f"alpha0_{baseline_rounds}r_"
            f"{dataset_lower}_hytg_sp_gin_"
            f"{baseline_rounds}r_seed_{seed}"
        )
    elif method == "hard_v20":
        name = (
            "topo10_hytg_sp_gin_v20_"
            "graph_spectral_readout_"
            f"{baseline_rounds}r_"
            f"{dataset_lower}_hytg_sp_gin_"
            f"{baseline_rounds}r_seed_{seed}"
        )
    elif method == "soft":
        name = (
            "topo10_fedsla_v21_soft_30r_"
            f"{dataset_lower}_"
            "hytg_sp_gin_soft_v21_"
            f"{rounds}r_seed_{seed}"
        )
    elif method == "soft_ema_anchor":
        name = (
            "topo10_fedsla_v21_"
            "soft_ema_anchor_30r_"
            f"{dataset_lower}_"
            "hytg_sp_gin_soft_v21_"
            f"{rounds}r_seed_{seed}"
        )
    else:
        raise ValueError(
            f"Unknown method {method}"
        )

    return root / name


def load_metrics_frame(
    path: Path,
    rounds: int,
) -> tuple[
    pd.DataFrame,
    str,
]:
    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    frame = pd.read_csv(path)
    round_column = resolve(
        frame,
        (
            "current_round",
            "curr_round",
            "round",
        ),
    )
    frame = frame.copy()
    frame[round_column] = pd.to_numeric(
        frame[round_column],
        errors="raise",
    ).astype(int)
    frame = (
        frame[
            frame[round_column]
            < rounds
        ]
        .sort_values(
            round_column
        )
        .drop_duplicates(
            round_column,
            keep="last",
        )
        .reset_index(drop=True)
    )

    if (
        frame[
            round_column
        ].nunique()
        != rounds
    ):
        raise RuntimeError(
            f"{path}: expected {rounds} "
            "unique rounds, found "
            f"{frame[round_column].nunique()}"
        )

    return frame, round_column


def load_global_result(
    dataset: str,
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
) -> dict[str, Any]:
    frame, round_column = (
        load_metrics_frame(
            directory / "metrics.csv",
            rounds,
        )
    )

    columns = {
        "val_f1": resolve(
            frame,
            (
                "current_val_macro_f1",
                "val_macro_f1",
            ),
        ),
        "test_f1": resolve(
            frame,
            (
                "current_test_macro_f1",
                "test_macro_f1",
            ),
        ),
        "worst_f1": resolve(
            frame,
            (
                "current_worst_test_macro_f1",
                "worst_test_macro_f1",
            ),
        ),
        "val_acc": resolve(
            frame,
            (
                "current_val_accuracy",
                "val_accuracy",
            ),
            required=False,
        ),
        "test_acc": resolve(
            frame,
            (
                "current_test_accuracy",
                "test_accuracy",
            ),
            required=False,
        ),
        "worst_acc": resolve(
            frame,
            (
                "current_worst_test_accuracy",
                "worst_test_accuracy",
            ),
            required=False,
        ),
        "upload": resolve(
            frame,
            (
                "current_upload_params",
                "upload_params",
            ),
            required=False,
        ),
        "download": resolve(
            frame,
            (
                "current_download_params",
                "download_params",
            ),
            required=False,
        ),
    }

    val_values = pd.to_numeric(
        frame[
            columns["val_f1"]
        ],
        errors="raise",
    )
    best_val = float(
        val_values.max()
    )
    selected = (
        frame[
            np.isclose(
                val_values.to_numpy(
                    dtype=float
                ),
                best_val,
                atol=1e-15,
                rtol=0.0,
            )
        ]
        .sort_values(
            round_column
        )
        .iloc[0]
    )

    row = {
        "dataset": dataset,
        "method": method,
        "seed": int(seed),
        "result_dir": str(
            directory
        ),
        "selected_round": int(
            selected[
                round_column
            ]
        ),
        "val_f1": finite_float(
            selected[
                columns["val_f1"]
            ]
        ),
        "test_f1": finite_float(
            selected[
                columns["test_f1"]
            ]
        ),
        "worst_f1": finite_float(
            selected[
                columns["worst_f1"]
            ]
        ),
        "last10_val_f1": finite_float(
            frame[
                columns["val_f1"]
            ].tail(10).mean()
        ),
        "last10_test_f1": finite_float(
            frame[
                columns["test_f1"]
            ].tail(10).mean()
        ),
        "last10_worst_f1": finite_float(
            frame[
                columns["worst_f1"]
            ].tail(10).mean()
        ),
        "val_auc": finite_float(
            frame[
                columns["val_f1"]
            ].mean()
        ),
        "upload": (
            finite_float(
                selected[
                    columns["upload"]
                ]
            )
            if columns["upload"]
            is not None
            else 0.0
        ),
        "download": (
            finite_float(
                selected[
                    columns["download"]
                ]
            )
            if columns["download"]
            is not None
            else 0.0
        ),
    }

    for name in (
        "val_acc",
        "test_acc",
        "worst_acc",
    ):
        column = columns[name]
        row[name] = (
            finite_float(
                selected[column]
            )
            if column is not None
            else 0.0
        )

    return row


def load_selected_clients(
    dataset: str,
    method: str,
    seed: int,
    directory: Path,
    selected_round: int,
    rounds: int,
) -> pd.DataFrame:
    path = (
        directory
        / "client_metrics.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    frame = pd.read_csv(path)
    round_column = resolve(
        frame,
        (
            "current_round",
            "curr_round",
            "round",
        ),
    )
    client_column = resolve(
        frame,
        (
            "client_id",
            "client",
            "client_idx",
            "cid",
        ),
    )
    test_column = resolve(
        frame,
        (
            "test_macro_f1",
            "current_test_macro_f1",
        ),
    )
    worst_column = resolve(
        frame,
        (
            "test_accuracy",
            "current_test_accuracy",
        ),
        required=False,
    )

    frame = frame.copy()
    frame[round_column] = pd.to_numeric(
        frame[round_column],
        errors="raise",
    ).astype(int)
    frame = frame[
        frame[round_column]
        < rounds
    ]
    selected = frame[
        frame[round_column]
        == selected_round
    ].copy()

    if selected.empty:
        raise RuntimeError(
            f"{path}: no client rows "
            f"for round {selected_round}"
        )

    output = pd.DataFrame({
        "dataset": dataset,
        "method": method,
        "seed": int(seed),
        "client_id": pd.to_numeric(
            selected[client_column],
            errors="raise",
        ).astype(int),
        "test_f1": pd.to_numeric(
            selected[test_column],
            errors="raise",
        ).astype(float),
    })

    if worst_column is not None:
        output["test_accuracy"] = (
            pd.to_numeric(
                selected[
                    worst_column
                ],
                errors="raise",
            ).astype(float)
        )

    return output


def load_hard_mechanism(
    dataset: str,
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
) -> dict[str, Any]:
    path = (
        directory
        / "hytg_clusters.jsonl"
    )

    if not path.is_file():
        return {
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "audit_rows": 0,
            "nonzero_gate_rate": 0.0,
            "selected_gamma_mean": 0.0,
            "selected_gamma_nonzero_mean": 0.0,
            "positive_score_rate": 0.0,
            "soft_score_mean": 0.0,
            "step_clipped_rate": 0.0,
            "gamma_total_variation_mean": 0.0,
            "anchor_distance_after_mean": 0.0,
            "anchor_penalty_mean": 0.0,
            "private_params": 0,
        }

    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    rows = []

    for record in records:
        round_id = int(
            record.get(
                "round",
                -1,
            )
        )

        if not (
            0 <= round_id < rounds
        ):
            continue

        for item in record.get(
            "spectral_readouts",
            [],
        ):
            rows.append({
                "round": round_id,
                "client_id": int(
                    item["client_id"]
                ),
                "selected_gamma": finite_float(
                    item.get(
                        "selected_gamma",
                        0.0,
                    )
                ),
                "accepted": int(
                    item.get(
                        "accepted",
                        0,
                    )
                ),
                "parameter_count": int(
                    item.get(
                        "parameter_count",
                        0,
                    )
                ),
            })

    if not rows:
        return {
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "audit_rows": 0,
            "nonzero_gate_rate": 0.0,
            "selected_gamma_mean": 0.0,
            "selected_gamma_nonzero_mean": 0.0,
            "positive_score_rate": 0.0,
            "soft_score_mean": 0.0,
            "step_clipped_rate": 0.0,
            "gamma_total_variation_mean": 0.0,
            "anchor_distance_after_mean": 0.0,
            "anchor_penalty_mean": 0.0,
            "private_params": 0,
        }

    frame = pd.DataFrame(rows)
    nonzero = (
        frame["selected_gamma"]
        > 1e-12
    )
    variations = []

    for _, group in frame.groupby(
        "client_id"
    ):
        values = (
            group.sort_values(
                "round"
            )[
                "selected_gamma"
            ].to_numpy(float)
        )

        if len(values) > 1:
            variations.append(
                float(
                    np.abs(
                        np.diff(values)
                    ).sum()
                )
            )

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "audit_rows": int(
            len(frame)
        ),
        "nonzero_gate_rate": float(
            nonzero.mean()
        ),
        "selected_gamma_mean": float(
            frame[
                "selected_gamma"
            ].mean()
        ),
        "selected_gamma_nonzero_mean": (
            float(
                frame.loc[
                    nonzero,
                    "selected_gamma",
                ].mean()
            )
            if nonzero.any()
            else 0.0
        ),
        "positive_score_rate": 0.0,
        "soft_score_mean": 0.0,
        "step_clipped_rate": 0.0,
        "gamma_total_variation_mean": (
            float(
                np.mean(variations)
            )
            if variations
            else 0.0
        ),
        "anchor_distance_after_mean": 0.0,
        "anchor_penalty_mean": 0.0,
        "private_params": int(
            frame[
                "parameter_count"
            ].max()
        ),
    }


def load_soft_mechanism(
    dataset: str,
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
    clients: int,
) -> dict[str, Any]:
    path = (
        directory
        / "soft_gate_audit.jsonl"
    )

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    frame = pd.DataFrame(records)

    if frame.empty:
        raise RuntimeError(
            f"{path}: empty audit"
        )

    frame["round"] = pd.to_numeric(
        frame["round"],
        errors="raise",
    ).astype(int)
    frame["client_id"] = pd.to_numeric(
        frame["client_id"],
        errors="raise",
    ).astype(int)
    frame = frame[
        (
            frame["round"] >= 0
        )
        & (
            frame["round"] < rounds
        )
    ].copy()
    frame = (
        frame.sort_values(
            [
                "round",
                "client_id",
            ]
        )
        .drop_duplicates(
            [
                "round",
                "client_id",
            ],
            keep="last",
        )
        .reset_index(drop=True)
    )

    expected = (
        rounds * clients
    )

    if len(frame) != expected:
        raise RuntimeError(
            f"{path}: expected {expected} "
            f"round-client rows, found "
            f"{len(frame)}"
        )

    selected = pd.to_numeric(
        frame[
            "selected_gamma"
        ],
        errors="raise",
    ).astype(float)
    nonzero = selected > 1e-12
    scores = pd.to_numeric(
        frame["soft_score"],
        errors="raise",
    ).astype(float)

    variations = []

    for _, group in frame.groupby(
        "client_id"
    ):
        values = (
            group.sort_values(
                "round"
            )[
                "selected_gamma"
            ].to_numpy(float)
        )
        variations.append(
            float(
                np.abs(
                    np.diff(values)
                ).sum()
            )
        )

    private_counts = sorted({
        int(value)
        for value in frame[
            "spectral_parameter_count"
        ].tolist()
    })

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "audit_rows": int(
            len(frame)
        ),
        "nonzero_gate_rate": float(
            nonzero.mean()
        ),
        "selected_gamma_mean": float(
            selected.mean()
        ),
        "selected_gamma_nonzero_mean": (
            float(
                selected[nonzero].mean()
            )
            if nonzero.any()
            else 0.0
        ),
        "positive_score_rate": float(
            (scores > 0.0).mean()
        ),
        "soft_score_mean": float(
            scores.mean()
        ),
        "soft_score_std": float(
            scores.std(ddof=1)
        ),
        "step_clipped_rate": float(
            pd.to_numeric(
                frame[
                    "step_clipped"
                ],
                errors="raise",
            ).astype(float).mean()
        ),
        "gamma_total_variation_mean": float(
            np.mean(variations)
        ),
        "anchor_distance_after_mean": float(
            pd.to_numeric(
                frame[
                    "anchor_distance_after"
                ],
                errors="raise",
            ).astype(float).mean()
        ),
        "anchor_penalty_mean": float(
            pd.to_numeric(
                frame[
                    "anchor_penalty_mean"
                ],
                errors="raise",
            ).astype(float).mean()
        ),
        "private_params": int(
            max(
                private_counts,
                default=0,
            )
        ),
        "private_param_values": ",".join(
            str(value)
            for value in private_counts
        ),
    }


def aggregate_mean_std(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (
        dataset,
        method,
    ), group in raw.groupby(
        [
            "dataset",
            "method",
        ],
        sort=True,
    ):
        row = {
            "dataset": dataset,
            "method": method,
            "n": int(
                len(group)
            ),
            "selected_round_mean": float(
                group[
                    "selected_round"
                ].mean()
            ),
            "upload_mean": float(
                group["upload"].mean()
            ),
            "download_mean": float(
                group["download"].mean()
            ),
        }

        for metric in METRICS:
            values = (
                group[metric]
                .to_numpy(float)
                * 100.0
            )
            row[
                f"{metric}_mean"
            ] = float(
                values.mean()
            )
            row[
                f"{metric}_std"
            ] = float(
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            )

        rows.append(row)

    return pd.DataFrame(rows)


def build_paired(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    comparisons = (
        (
            "hard_v20",
            "alpha0",
        ),
        (
            "soft",
            "alpha0",
        ),
        (
            "soft_ema_anchor",
            "alpha0",
        ),
        (
            "soft",
            "hard_v20",
        ),
        (
            "soft_ema_anchor",
            "hard_v20",
        ),
        (
            "soft_ema_anchor",
            "soft",
        ),
    )
    rows = []

    for dataset in sorted(
        raw["dataset"].unique()
    ):
        subset = raw[
            raw["dataset"]
            == dataset
        ]
        pivot = subset.pivot(
            index="seed",
            columns="method",
            values=list(
                METRICS
            ),
        )

        for left, right in comparisons:
            for metric in METRICS:
                delta = (
                    pivot[
                        (
                            metric,
                            left,
                        )
                    ]
                    - pivot[
                        (
                            metric,
                            right,
                        )
                    ]
                ) * 100.0
                row = {
                    "dataset": dataset,
                    "comparison": (
                        f"{left}-minus-{right}"
                    ),
                    "metric": metric,
                    "delta_mean_pp": float(
                        delta.mean()
                    ),
                    "delta_std_pp": float(
                        delta.std(ddof=1)
                        if len(delta) > 1
                        else 0.0
                    ),
                    "wins": int(
                        (
                            delta
                            > 1e-10
                        ).sum()
                    ),
                    "ties": int(
                        np.isclose(
                            delta,
                            0.0,
                            atol=1e-10,
                        ).sum()
                    ),
                    "losses": int(
                        (
                            delta
                            < -1e-10
                        ).sum()
                    ),
                }

                for seed, value in (
                    delta.items()
                ):
                    row[
                        f"seed{int(seed)}_delta_pp"
                    ] = float(value)

                rows.append(row)

    return pd.DataFrame(rows)


def bootstrap_ci(
    values: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(
        values,
        dtype=float,
    )

    if values.size == 0:
        return 0.0, 0.0

    generator = (
        np.random.default_rng(seed)
    )
    indices = generator.integers(
        0,
        values.size,
        size=(
            samples,
            values.size,
        ),
    )
    means = values[indices].mean(
        axis=1
    )

    return (
        float(
            np.quantile(
                means,
                0.025,
            )
        ),
        float(
            np.quantile(
                means,
                0.975,
            )
        ),
    )


def cross_statistics(
    raw: pd.DataFrame,
    comparison_left: str,
    comparison_right: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    pivot = raw.pivot(
        index=[
            "dataset",
            "seed",
        ],
        columns="method",
        values=list(
            METRICS
        ),
    )
    rows = []

    for metric in METRICS:
        delta = (
            pivot[
                (
                    metric,
                    comparison_left,
                )
            ]
            - pivot[
                (
                    metric,
                    comparison_right,
                )
            ]
        ).to_numpy(float) * 100.0
        low, high = bootstrap_ci(
            delta,
            bootstrap_samples,
            bootstrap_seed,
        )
        standard_deviation = float(
            delta.std(ddof=1)
            if len(delta) > 1
            else 0.0
        )

        rows.append({
            "comparison": (
                f"{comparison_left}"
                f"-minus-"
                f"{comparison_right}"
            ),
            "metric": metric,
            "n_pairs": int(
                len(delta)
            ),
            "delta_mean_pp": float(
                delta.mean()
            ),
            "delta_std_pp": (
                standard_deviation
            ),
            "bootstrap_95ci_low_pp": (
                low
            ),
            "bootstrap_95ci_high_pp": (
                high
            ),
            "paired_cohen_dz": (
                float(
                    delta.mean()
                    / standard_deviation
                )
                if standard_deviation
                > 0.0
                else 0.0
            ),
            "wins": int(
                (
                    delta > 1e-10
                ).sum()
            ),
            "ties": int(
                np.isclose(
                    delta,
                    0.0,
                    atol=1e-10,
                ).sum()
            ),
            "losses": int(
                (
                    delta < -1e-10
                ).sum()
            ),
        })

    return pd.DataFrame(rows)


def client_deltas(
    client_frame: pd.DataFrame,
    left: str,
    right: str,
) -> pd.DataFrame:
    pivot = client_frame.pivot(
        index=[
            "dataset",
            "seed",
            "client_id",
        ],
        columns="method",
        values="test_f1",
    ).reset_index()

    pivot[
        "delta_test_f1_pp"
    ] = (
        pivot[left]
        - pivot[right]
    ) * 100.0

    return pivot.rename(
        columns={
            left: (
                f"{left}_test_f1"
            ),
            right: (
                f"{right}_test_f1"
            ),
        }
    )


def build_decision(
    raw: pd.DataFrame,
    paired: pd.DataFrame,
    mechanism: pd.DataFrame,
) -> pd.DataFrame:
    comparison = (
        "soft_ema_anchor-minus-alpha0"
    )
    full_pairs = paired[
        (
            paired["comparison"]
            == comparison
        )
    ]

    dataset_test = full_pairs[
        full_pairs["metric"]
        == "test_f1"
    ]
    datasets_ge_half = int(
        (
            dataset_test[
                "delta_mean_pp"
            ]
            >= 0.5
        ).sum()
    )

    pivot = raw.pivot(
        index=[
            "dataset",
            "seed",
        ],
        columns="method",
        values=list(
            METRICS
        ),
    )

    test_delta = (
        pivot[
            (
                "test_f1",
                "soft_ema_anchor",
            )
        ]
        - pivot[
            (
                "test_f1",
                "alpha0",
            )
        ]
    ) * 100.0
    last10_delta = (
        pivot[
            (
                "last10_test_f1",
                "soft_ema_anchor",
            )
        ]
        - pivot[
            (
                "last10_test_f1",
                "alpha0",
            )
        ]
    ) * 100.0
    worst_delta = (
        pivot[
            (
                "worst_f1",
                "soft_ema_anchor",
            )
        ]
        - pivot[
            (
                "worst_f1",
                "alpha0",
            )
        ]
    ) * 100.0

    full_mechanism = mechanism[
        mechanism["method"]
        == "soft_ema_anchor"
    ]

    gate_rate = float(
        full_mechanism[
            "nonzero_gate_rate"
        ].mean()
    )
    private_params = sorted({
        int(value)
        for value in full_mechanism[
            "private_params"
        ].tolist()
    })

    communication = raw.pivot(
        index=[
            "dataset",
            "seed",
        ],
        columns="method",
        values=[
            "upload",
            "download",
        ],
    )
    communication_equal = bool(
        np.allclose(
            communication[
                (
                    "upload",
                    "soft_ema_anchor",
                )
            ],
            communication[
                (
                    "upload",
                    "alpha0",
                )
            ],
            atol=0.0,
            rtol=0.0,
        )
        and np.allclose(
            communication[
                (
                    "download",
                    "soft_ema_anchor",
                )
            ],
            communication[
                (
                    "download",
                    "alpha0",
                )
            ],
            atol=0.0,
            rtol=0.0,
        )
    )

    conditions = {
        "datasets_test_ge_0_5_pp": (
            datasets_ge_half >= 2
        ),
        "test_pair_wins_ge_6": int(
            (
                test_delta
                > 1e-10
            ).sum()
        ) >= 6,
        "cross_test_mean_ge_0_5_pp": (
            float(
                test_delta.mean()
            )
            >= 0.5
        ),
        "last10_test_mean_positive": (
            float(
                last10_delta.mean()
            )
            > 0.0
        ),
        "worst_mean_not_below_minus_0_3": (
            float(
                worst_delta.mean()
            )
            >= -0.3
        ),
        "gate_rate_20_to_70_percent": (
            0.20
            <= gate_rate
            <= 0.70
        ),
        "communication_unchanged": (
            communication_equal
        ),
        "private_params_equal_136": (
            private_params == [136]
        ),
    }

    promote = all(
        conditions.values()
    )

    soft_vs_full = paired[
        (
            paired["comparison"]
            == (
                "soft_ema_anchor"
                "-minus-soft"
            )
        )
        & (
            paired["metric"]
            == "test_f1"
        )
    ]

    stabilizer_delta = float(
        soft_vs_full[
            "delta_mean_pp"
        ].mean()
        if not soft_vs_full.empty
        else 0.0
    )

    if promote:
        decision = (
            "PROMOTE_V21_TO_100_ROUNDS"
        )
        next_step = (
            "RUN_100R_AND_HETEROGENEITY_"
            "STRENGTH_EXPERIMENTS"
        )
    elif stabilizer_delta < -0.3:
        decision = (
            "REJECT_EMA_ANCHOR_KEEP_SOFT_ONLY"
        )
        next_step = (
            "RETEST_SOFT_ONLY_OR_REDUCE_"
            "ANCHOR_AND_EMA_STRENGTH"
        )
    elif float(
        test_delta.mean()
    ) > 0.0:
        decision = (
            "V21_POSITIVE_BUT_BELOW_PROMOTION_BAR"
        )
        next_step = (
            "ONE_SMALL_GLOBAL_HYPERPARAMETER_"
            "SWEEP_ONLY"
        )
    else:
        decision = (
            "V21_SOFT_GATE_INSUFFICIENT"
        )
        next_step = (
            "REDESIGN_SPECTRAL_OBJECTIVE_NOT_"
            "BASELINE_OR_AGGREGATION"
        )

    row = {
        "datasets_test_ge_0_5_pp": (
            datasets_ge_half
        ),
        "test_pair_wins": int(
            (
                test_delta
                > 1e-10
            ).sum()
        ),
        "test_pair_ties": int(
            np.isclose(
                test_delta,
                0.0,
                atol=1e-10,
            ).sum()
        ),
        "test_pair_losses": int(
            (
                test_delta
                < -1e-10
            ).sum()
        ),
        "cross_test_delta_pp": float(
            test_delta.mean()
        ),
        "cross_last10_test_delta_pp": float(
            last10_delta.mean()
        ),
        "cross_worst_delta_pp": float(
            worst_delta.mean()
        ),
        "nonzero_gate_rate": gate_rate,
        "private_param_values": ",".join(
            str(value)
            for value in private_params
        ),
        "communication_equal": int(
            communication_equal
        ),
        "full_minus_soft_test_pp": (
            stabilizer_delta
        ),
        **{
            name: int(value)
            for name, value
            in conditions.items()
        },
        "decision": decision,
        "next_step": next_step,
    }

    return pd.DataFrame([row])


def format_report(
    raw: pd.DataFrame,
    mean_std: pd.DataFrame,
    paired: pd.DataFrame,
    cross_full: pd.DataFrame,
    mechanism: pd.DataFrame,
    decision: pd.DataFrame,
    client_gain: pd.DataFrame,
) -> str:
    lines = [
        "=" * 180,
        "FedSLA v2.1 SOFT GATE + EMA + ANCHOR, 30-ROUND DEVELOPMENT",
        "=" * 180,
        "",
        "PER-SEED GLOBAL RESULTS",
        "-" * 180,
    ]

    display = raw[
        [
            "dataset",
            "method",
            "seed",
            "selected_round",
            "val_f1",
            "test_f1",
            "worst_f1",
            "last10_test_f1",
            "last10_worst_f1",
            "val_auc",
            "upload",
            "download",
        ]
    ].copy()

    for column in (
        "val_f1",
        "test_f1",
        "worst_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    ):
        display[column] *= 100.0

    lines.append(
        display.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    lines.extend([
        "",
        "MEAN ± STD",
        "-" * 180,
    ])

    for _, row in mean_std.iterrows():
        lines.append(
            f"{row['dataset']:10s} "
            f"{row['method']:18s} "
            f"Test={row['test_f1_mean']:.2f}"
            f"±{row['test_f1_std']:.2f} "
            f"Worst={row['worst_f1_mean']:.2f}"
            f"±{row['worst_f1_std']:.2f} "
            f"Last10={row['last10_test_f1_mean']:.2f}"
            f"±{row['last10_test_f1_std']:.2f} "
            f"ValAUC={row['val_auc_mean']:.2f}"
            f"±{row['val_auc_std']:.2f}"
        )

    lines.extend([
        "",
        "PAIRED DELTAS",
        "-" * 180,
        paired.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        ),
        "",
        "CROSS-DATASET FULL METHOD VS ALPHA0",
        "-" * 180,
        cross_full.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        ),
        "",
        "GATE AND ANCHOR MECHANISM",
        "-" * 180,
        mechanism.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        ),
        "",
        "PROMOTION DECISION",
        "-" * 180,
        decision.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        ),
    ])

    for dataset in sorted(
        client_gain[
            "dataset"
        ].unique()
    ):
        subset = client_gain[
            client_gain[
                "dataset"
            ]
            == dataset
        ]
        lines.extend([
            "",
            f"{dataset} — largest client gains "
            "(full minus alpha0)",
            subset.nlargest(
                5,
                "delta_test_f1_pp",
            ).to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            ),
            "",
            f"{dataset} — largest client losses "
            "(full minus alpha0)",
            subset.nsmallest(
                5,
                "delta_test_f1_pp",
            ).to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            ),
        ])

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    output_dir = (
        args.result_root
        / "analysis_fedsla_v21_soft_30r"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    global_rows = []
    client_frames = []
    mechanism_rows = []

    for dataset in args.datasets:
        for method in METHODS:
            for seed in args.seeds:
                directory = result_directory(
                    args.result_root,
                    dataset,
                    method,
                    seed,
                    args.rounds,
                    args.baseline_rounds,
                )
                global_row = (
                    load_global_result(
                        dataset,
                        method,
                        seed,
                        directory,
                        args.rounds,
                    )
                )
                global_rows.append(
                    global_row
                )
                client_frames.append(
                    load_selected_clients(
                        dataset,
                        method,
                        seed,
                        directory,
                        int(
                            global_row[
                                "selected_round"
                            ]
                        ),
                        args.rounds,
                    )
                )

                if method in (
                    "soft",
                    "soft_ema_anchor",
                ):
                    mechanism_rows.append(
                        load_soft_mechanism(
                            dataset,
                            method,
                            seed,
                            directory,
                            args.rounds,
                            args.clients,
                        )
                    )
                elif method == "hard_v20":
                    mechanism_rows.append(
                        load_hard_mechanism(
                            dataset,
                            method,
                            seed,
                            directory,
                            args.rounds,
                        )
                    )

    raw = pd.DataFrame(
        global_rows
    )
    client_frame = pd.concat(
        client_frames,
        ignore_index=True,
    )
    mechanism = pd.DataFrame(
        mechanism_rows
    )
    mean_std = aggregate_mean_std(
        raw
    )
    paired = build_paired(raw)
    cross_full = cross_statistics(
        raw,
        "soft_ema_anchor",
        "alpha0",
        args.bootstrap_samples,
        args.bootstrap_seed,
    )
    decision = build_decision(
        raw,
        paired,
        mechanism,
    )
    client_gain = client_deltas(
        client_frame,
        "soft_ema_anchor",
        "alpha0",
    )

    raw.to_csv(
        output_dir
        / "per_seed_global.csv",
        index=False,
    )
    client_frame.to_csv(
        output_dir
        / "selected_client_metrics.csv",
        index=False,
    )
    mean_std.to_csv(
        output_dir
        / "mean_std.csv",
        index=False,
    )
    paired.to_csv(
        output_dir
        / "paired_deltas.csv",
        index=False,
    )
    cross_full.to_csv(
        output_dir
        / "cross_dataset_full_vs_alpha0.csv",
        index=False,
    )
    mechanism.to_csv(
        output_dir
        / "mechanism.csv",
        index=False,
    )
    client_gain.to_csv(
        output_dir
        / "client_full_vs_alpha0.csv",
        index=False,
    )
    decision.to_csv(
        output_dir
        / "decision.csv",
        index=False,
    )

    report = format_report(
        raw,
        mean_std,
        paired,
        cross_full,
        mechanism,
        decision,
        client_gain,
    )
    print(report)
    (
        output_dir
        / "summary.txt"
    ).write_text(
        report,
        encoding="utf-8",
    )

    bundle = (
        args.result_root
        / "fedsla_v21_soft_30r_analysis_bundle.zip"
    )

    with zipfile.ZipFile(
        bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(
            output_dir.rglob("*")
        ):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(
                        output_dir.parent
                    ),
                )

    print(
        "Saved analysis:",
        output_dir,
    )
    print(
        "Saved bundle:",
        bundle,
    )


if __name__ == "__main__":
    main()
