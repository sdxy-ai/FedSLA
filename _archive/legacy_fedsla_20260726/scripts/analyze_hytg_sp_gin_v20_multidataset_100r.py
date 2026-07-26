from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_DATASETS = ["PROTEINS", "NCI1", "DD"]
DEFAULT_SEEDS = [0, 1, 2]

METHOD_PATTERNS = {
    "v20-alpha0": (
        "topo10_hytg_sp_gin_v20_alpha0_100r_"
        "{dataset_lower}_hytg_sp_gin_{rounds}r_seed_{seed}"
    ),
    "v20-graph-spectral": (
        "topo10_hytg_sp_gin_v20_graph_spectral_readout_100r_"
        "{dataset_lower}_hytg_sp_gin_{rounds}r_seed_{seed}"
    ),
}

PRIMARY_METRICS = [
    "val_f1",
    "test_f1",
    "worst_f1",
    "last10_val_f1",
    "last20_val_f1",
    "val_auc",
    "last10_test_f1",
    "last20_test_f1",
    "last10_worst_f1",
    "last20_worst_f1",
]

SELECTED_METRICS = [
    "val_f1",
    "test_f1",
    "worst_f1",
    "val_acc",
    "test_acc",
    "worst_acc",
]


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
        default=DEFAULT_DATASETS,
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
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


def resolve_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    if required:
        raise KeyError(
            "Missing required column. Tried: "
            f"{list(candidates)}. Available: "
            f"{frame.columns.tolist()}"
        )

    return None


def finite_float(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)

    return (
        result
        if math.isfinite(result)
        else float(default)
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []

    records: list[dict[str, Any]] = []

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            records.append(json.loads(line))

    return records


def metric_mean(
    frame: pd.DataFrame,
    column: str,
    tail: int | None = None,
) -> float:
    source = (
        frame
        if tail is None
        else frame.tail(tail)
    )

    return float(
        pd.to_numeric(
            source[column],
            errors="coerce",
        ).mean()
    )


def select_best_validation_row(
    frame: pd.DataFrame,
    round_col: str,
    val_f1_col: str,
) -> pd.Series:
    return (
        frame.sort_values(
            [val_f1_col, round_col],
            ascending=[False, True],
            kind="mergesort",
        )
        .iloc[0]
    )


def load_global_metrics(
    dataset: str,
    method: str,
    seed: int,
    result_dir: Path,
    expected_rounds: int,
) -> dict[str, Any]:
    path = result_dir / "metrics.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    if frame.empty:
        raise RuntimeError(f"{path} is empty")

    round_col = resolve_column(
        frame,
        ["current_round", "round"],
    )
    rounds = pd.to_numeric(
        frame[round_col],
        errors="coerce",
    )

    if rounds.isna().any():
        raise RuntimeError(
            f"{path} contains invalid round values"
        )

    unique_rounds = int(
        rounds.astype(int).nunique()
    )

    if unique_rounds < expected_rounds:
        raise RuntimeError(
            f"{path} incomplete: "
            f"{unique_rounds} unique rounds, "
            f"expected at least {expected_rounds}"
        )

    val_f1_col = resolve_column(
        frame,
        ["current_val_macro_f1"],
    )
    test_f1_col = resolve_column(
        frame,
        ["current_test_macro_f1"],
    )
    worst_f1_col = resolve_column(
        frame,
        ["current_worst_test_macro_f1"],
    )
    val_acc_col = resolve_column(
        frame,
        ["current_val_accuracy"],
    )
    test_acc_col = resolve_column(
        frame,
        ["current_test_accuracy"],
    )
    worst_acc_col = resolve_column(
        frame,
        ["current_worst_test_accuracy"],
    )

    selected = select_best_validation_row(
        frame,
        round_col,
        val_f1_col,
    )

    upload_col = resolve_column(
        frame,
        [
            "current_upload_params",
            "upload_params",
        ],
        required=False,
    )
    download_col = resolve_column(
        frame,
        [
            "current_download_params",
            "download_params",
        ],
        required=False,
    )

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "result_dir": str(result_dir),
        "metric_rows": int(len(frame)),
        "unique_rounds": unique_rounds,
        "selected_round": int(
            selected[round_col]
        ),
        "val_f1": finite_float(
            selected[val_f1_col]
        ),
        "test_f1": finite_float(
            selected[test_f1_col]
        ),
        "worst_f1": finite_float(
            selected[worst_f1_col]
        ),
        "val_acc": finite_float(
            selected[val_acc_col]
        ),
        "test_acc": finite_float(
            selected[test_acc_col]
        ),
        "worst_acc": finite_float(
            selected[worst_acc_col]
        ),
        "last10_val_f1": metric_mean(
            frame,
            val_f1_col,
            tail=10,
        ),
        "last20_val_f1": metric_mean(
            frame,
            val_f1_col,
            tail=20,
        ),
        "val_auc": metric_mean(
            frame,
            val_f1_col,
        ),
        "last10_test_f1": metric_mean(
            frame,
            test_f1_col,
            tail=10,
        ),
        "last20_test_f1": metric_mean(
            frame,
            test_f1_col,
            tail=20,
        ),
        "last10_worst_f1": metric_mean(
            frame,
            worst_f1_col,
            tail=10,
        ),
        "last20_worst_f1": metric_mean(
            frame,
            worst_f1_col,
            tail=20,
        ),
        "upload": (
            finite_float(selected[upload_col])
            if upload_col is not None
            else 0.0
        ),
        "download": (
            finite_float(selected[download_col])
            if download_col is not None
            else 0.0
        ),
    }


def load_mechanism(
    dataset: str,
    method: str,
    seed: int,
    result_dir: Path,
) -> dict[str, Any]:
    records = read_jsonl(
        result_dir / "hytg_clusters.jsonl"
    )

    rows: list[dict[str, Any]] = []
    cluster_counts: list[int] = []

    for record in records:
        round_id = int(
            record.get("round", -1)
        )
        cluster_counts.append(
            len(
                record.get(
                    "cluster_indices",
                    [],
                )
            )
        )

        items = record.get(
            "spectral_readouts",
            [],
        )

        if not items:
            items = record.get(
                "adapter_gates",
                [],
            )

        for item in items:
            selected_gamma = finite_float(
                item.get(
                    "selected_gamma",
                    item.get(
                        "applied_gate",
                        0.0,
                    ),
                )
            )
            rows.append({
                "round": round_id,
                "client_id": int(
                    item.get("client_id", -1)
                ),
                "selected_gamma": selected_gamma,
                "gamma_cap": finite_float(
                    item.get(
                        "gamma_cap",
                        item.get(
                            "candidate_gate",
                            0.0,
                        ),
                    )
                ),
                "accepted": int(
                    item.get(
                        "accepted",
                        selected_gamma > 1e-12,
                    )
                ),
                "accept_reason": str(
                    item.get(
                        "accept_reason",
                        "",
                    )
                ),
                "val_macro_f1_gain": finite_float(
                    item.get(
                        "val_macro_f1_gain",
                        0.0,
                    )
                ),
                "val_loss_gain": finite_float(
                    item.get(
                        "val_loss_relative_gain",
                        item.get(
                            "val_relative_gain",
                            0.0,
                        ),
                    )
                ),
                "parameter_count": int(
                    item.get(
                        "parameter_count",
                        item.get(
                            "adapter_parameter_count",
                            0,
                        ),
                    )
                ),
                "response_norm": finite_float(
                    item.get(
                        "response_norm",
                        0.0,
                    )
                ),
            })

    frame = pd.DataFrame(rows)

    if frame.empty:
        return {
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "snapshot_count": len(records),
            "cluster_count_unique": ",".join(
                str(value)
                for value in sorted(
                    set(cluster_counts)
                )
            ),
            "acceptance_rate": 0.0,
            "nonzero_gate_rate": 0.0,
            "selected_gamma_mean": 0.0,
            "selected_gamma_nonzero_mean": 0.0,
            "gamma_cap_mean": 0.0,
            "macro_f1_accept_count": 0,
            "loss_accept_count": 0,
            "parameter_count_unique": "",
            "private_params_per_client": 0,
            "response_norm_last_mean": 0.0,
        }

    nonzero = (
        frame["selected_gamma"] > 1e-12
    )
    last_round = int(
        frame["round"].max()
    )
    parameter_counts = sorted(
        {
            int(value)
            for value in frame[
                "parameter_count"
            ].tolist()
        }
    )
    positive_parameter_counts = [
        value
        for value in parameter_counts
        if value > 0
    ]

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "snapshot_count": len(records),
        "cluster_count_unique": ",".join(
            str(value)
            for value in sorted(
                set(cluster_counts)
            )
        ),
        "acceptance_rate": float(
            frame["accepted"].mean()
        ),
        "nonzero_gate_rate": float(
            nonzero.mean()
        ),
        "selected_gamma_mean": float(
            frame["selected_gamma"].mean()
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
        "gamma_cap_mean": float(
            frame["gamma_cap"].mean()
        ),
        "macro_f1_accept_count": int(
            (
                frame["accept_reason"]
                == "macro_f1"
            ).sum()
        ),
        "loss_accept_count": int(
            (
                frame["accept_reason"]
                == "loss_with_non_degrading_f1"
            ).sum()
        ),
        "parameter_count_unique": ",".join(
            str(value)
            for value in parameter_counts
        ),
        "private_params_per_client": (
            int(max(positive_parameter_counts))
            if positive_parameter_counts
            else 0
        ),
        "response_norm_last_mean": float(
            frame.loc[
                frame["round"] == last_round,
                "response_norm",
            ].mean()
        ),
    }


def load_selected_client_metrics(
    dataset: str,
    method: str,
    seed: int,
    result_dir: Path,
    selected_round: int,
) -> pd.DataFrame:
    path = (
        result_dir / "client_metrics.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    round_col = resolve_column(
        frame,
        ["current_round", "round"],
    )
    client_col = resolve_column(
        frame,
        ["client_id", "client"],
    )
    test_f1_col = resolve_column(
        frame,
        [
            "test_macro_f1",
            "current_test_macro_f1",
            "macro_f1_test",
        ],
    )
    test_acc_col = resolve_column(
        frame,
        [
            "test_accuracy",
            "current_test_accuracy",
            "accuracy_test",
        ],
        required=False,
    )

    selected = frame[
        pd.to_numeric(
            frame[round_col],
            errors="coerce",
        )
        == selected_round
    ].copy()

    if selected.empty:
        raise RuntimeError(
            f"No client rows at selected round "
            f"{selected_round} in {path}"
        )

    output = pd.DataFrame({
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "selected_round": selected_round,
        "client_id": pd.to_numeric(
            selected[client_col],
            errors="raise",
        ).astype(int),
        "test_f1": pd.to_numeric(
            selected[test_f1_col],
            errors="coerce",
        ),
    })

    output["test_acc"] = (
        pd.to_numeric(
            selected[test_acc_col],
            errors="coerce",
        )
        if test_acc_col is not None
        else np.nan
    )

    return output


def summarize_mean_std(
    raw: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for group_keys, group in raw.groupby(
        group_columns,
        sort=True,
    ):
        if not isinstance(
            group_keys,
            tuple,
        ):
            group_keys = (group_keys,)

        row = dict(
            zip(group_columns, group_keys)
        )
        row["n"] = int(len(group))

        for metric in PRIMARY_METRICS:
            values = (
                group[metric]
                .to_numpy(dtype=float)
                * 100.0
            )
            row[
                f"{metric}_mean"
            ] = float(values.mean())
            row[
                f"{metric}_std"
            ] = float(
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            )

        row["upload_mean"] = float(
            group["upload"].mean()
        )
        row["download_mean"] = float(
            group["download"].mean()
        )
        rows.append(row)

    return pd.DataFrame(rows)


def paired_deltas(
    raw: pd.DataFrame,
    group_by_dataset: bool,
) -> pd.DataFrame:
    index_columns = (
        ["dataset", "seed"]
        if not group_by_dataset
        else ["seed"]
    )

    rows: list[dict[str, Any]] = []

    groups = (
        raw.groupby("dataset")
        if group_by_dataset
        else [("ALL", raw)]
    )

    for dataset_name, dataset_frame in groups:
        pivot = dataset_frame.pivot(
            index=index_columns,
            columns="method",
            values=PRIMARY_METRICS,
        )

        for metric in PRIMARY_METRICS:
            method_values = pivot[
                (
                    metric,
                    "v20-graph-spectral",
                )
            ]
            control_values = pivot[
                (
                    metric,
                    "v20-alpha0",
                )
            ]
            delta = (
                method_values
                - control_values
            ) * 100.0

            row: dict[str, Any] = {
                "dataset": dataset_name,
                "metric": metric,
                "n_pairs": int(len(delta)),
                "delta_mean_pp": float(
                    delta.mean()
                ),
                "delta_std_pp": float(
                    delta.std(ddof=1)
                    if len(delta) > 1
                    else 0.0
                ),
                "wins": int(
                    (delta > 1e-10).sum()
                ),
                "ties": int(
                    np.isclose(
                        delta,
                        0.0,
                        atol=1e-10,
                    ).sum()
                ),
                "losses": int(
                    (delta < -1e-10).sum()
                ),
            }

            if group_by_dataset:
                for seed, value in delta.items():
                    row[
                        f"seed{int(seed)}_delta_pp"
                    ] = float(value)

            rows.append(row)

    return pd.DataFrame(rows)


def paired_client_deltas(
    client_frame: pd.DataFrame,
) -> pd.DataFrame:
    pivot = client_frame.pivot_table(
        index=[
            "dataset",
            "seed",
            "client_id",
        ],
        columns="method",
        values="test_f1",
        aggfunc="first",
    ).reset_index()

    pivot["delta_test_f1_pp"] = 100.0 * (
        pivot["v20-graph-spectral"]
        - pivot["v20-alpha0"]
    )

    return pivot.sort_values(
        [
            "dataset",
            "seed",
            "delta_test_f1_pp",
        ],
        ascending=[True, True, True],
    )


def bootstrap_mean_ci(
    values: np.ndarray,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        return 0.0, 0.0

    generator = np.random.default_rng(seed)
    indices = generator.integers(
        0,
        len(values),
        size=(samples, len(values)),
    )
    bootstrap_means = values[indices].mean(
        axis=1
    )

    low, high = np.quantile(
        bootstrap_means,
        [0.025, 0.975],
    )

    return float(low), float(high)


def cross_dataset_statistics(
    raw: pd.DataFrame,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    pivot = raw.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=PRIMARY_METRICS,
    )

    rows: list[dict[str, Any]] = []

    for metric_index, metric in enumerate(
        PRIMARY_METRICS
    ):
        delta = (
            pivot[
                (
                    metric,
                    "v20-graph-spectral",
                )
            ]
            - pivot[
                (
                    metric,
                    "v20-alpha0",
                )
            ]
        ) * 100.0
        values = delta.to_numpy(dtype=float)
        low, high = bootstrap_mean_ci(
            values,
            samples=bootstrap_samples,
            seed=bootstrap_seed + metric_index,
        )
        std = float(
            values.std(ddof=1)
            if len(values) > 1
            else 0.0
        )
        dz = float(
            values.mean() / std
            if std > 1e-12
            else 0.0
        )

        rows.append({
            "metric": metric,
            "n_dataset_seed_pairs": int(
                len(values)
            ),
            "delta_mean_pp": float(
                values.mean()
            ),
            "delta_std_pp": std,
            "bootstrap_95ci_low_pp": low,
            "bootstrap_95ci_high_pp": high,
            "paired_cohen_dz": dz,
            "wins": int(
                (values > 1e-10).sum()
            ),
            "ties": int(
                np.isclose(
                    values,
                    0.0,
                    atol=1e-10,
                ).sum()
            ),
            "losses": int(
                (values < -1e-10).sum()
            ),
        })

    return pd.DataFrame(rows)


def dataset_decisions(
    paired_by_dataset: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for dataset, frame in (
        paired_by_dataset.groupby("dataset")
    ):
        indexed = frame.set_index("metric")

        test_delta = float(
            indexed.loc[
                "test_f1",
                "delta_mean_pp",
            ]
        )
        worst_delta = float(
            indexed.loc[
                "worst_f1",
                "delta_mean_pp",
            ]
        )
        last20_val_delta = float(
            indexed.loc[
                "last20_val_f1",
                "delta_mean_pp",
            ]
        )
        auc_delta = float(
            indexed.loc[
                "val_auc",
                "delta_mean_pp",
            ]
        )
        test_losses = int(
            indexed.loc[
                "test_f1",
                "losses",
            ]
        )
        worst_losses = int(
            indexed.loc[
                "worst_f1",
                "losses",
            ]
        )

        if (
            test_delta >= 0.30
            and worst_delta >= 1.00
            and last20_val_delta > 0.0
            and auc_delta > 0.0
            and test_losses == 0
            and worst_losses == 0
        ):
            decision = (
                "PASS_STRONG_DATASET"
            )
        elif (
            test_delta >= -0.50
            and worst_delta >= -0.50
            and last20_val_delta >= 0.0
            and auc_delta >= 0.0
            and test_losses <= 1
            and worst_losses <= 1
        ):
            decision = (
                "PASS_SAFE_MODEST"
            )
        else:
            decision = (
                "FAIL_OR_NEGATIVE_TRANSFER"
            )

        rows.append({
            "dataset": dataset,
            "test_delta_pp": test_delta,
            "worst_delta_pp": worst_delta,
            "last20_val_delta_pp": (
                last20_val_delta
            ),
            "val_auc_delta_pp": auc_delta,
            "test_negative_seeds": (
                test_losses
            ),
            "worst_negative_seeds": (
                worst_losses
            ),
            "decision": decision,
        })

    return pd.DataFrame(rows)


def format_report(
    raw: pd.DataFrame,
    mean_std: pd.DataFrame,
    paired_by_dataset: pd.DataFrame,
    cross_stats: pd.DataFrame,
    decisions: pd.DataFrame,
    mechanism: pd.DataFrame,
    client_deltas: pd.DataFrame,
) -> str:
    lines: list[str] = []

    lines.append("=" * 160)
    lines.append(
        "HYTG-SP-GIN v2.0 MULTI-DATASET 100-ROUND ANALYSIS"
    )
    lines.append("=" * 160)

    display = raw[
        [
            "dataset",
            "method",
            "seed",
            "selected_round",
            "val_f1",
            "test_f1",
            "worst_f1",
            "last20_val_f1",
            "val_auc",
            "last20_test_f1",
            "last20_worst_f1",
            "upload",
            "download",
        ]
    ].copy()

    percentage_columns = [
        column
        for column in display.columns
        if column not in {
            "dataset",
            "method",
            "seed",
            "selected_round",
            "upload",
            "download",
        }
    ]

    for column in percentage_columns:
        display[column] *= 100.0

    lines.append("\nPER-SEED GLOBAL RESULTS")
    lines.append("-" * 160)
    lines.append(
        display.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    lines.append(
        "\nMEAN ± STD BY DATASET AND METHOD"
    )
    lines.append("-" * 160)

    for _, row in mean_std.iterrows():
        lines.append(
            f"\n{row['dataset']} | "
            f"{row['method']}"
        )

        for metric in PRIMARY_METRICS:
            lines.append(
                f"  {metric:22s}: "
                f"{row[f'{metric}_mean']:.2f} "
                f"± {row[f'{metric}_std']:.2f}"
            )

        lines.append(
            f"  upload                : "
            f"{row['upload_mean']:.0f}"
        )
        lines.append(
            f"  download              : "
            f"{row['download_mean']:.0f}"
        )

    lines.append(
        "\nPAIRED DELTAS BY DATASET "
        "(GRAPH SPECTRAL MINUS ALPHA0)"
    )
    lines.append("-" * 160)

    for _, row in paired_by_dataset.iterrows():
        seed_values = [
            row.get(
                f"seed{seed}_delta_pp",
                np.nan,
            )
            for seed in DEFAULT_SEEDS
        ]
        lines.append(
            f"{row['dataset']:10s} "
            f"{row['metric']:22s}: "
            f"mean={row['delta_mean_pp']:+.2f} pp, "
            f"std={row['delta_std_pp']:.2f}, "
            f"W/T/L="
            f"{int(row['wins'])}/"
            f"{int(row['ties'])}/"
            f"{int(row['losses'])}, "
            f"per-seed="
            f"{[round(float(value), 2) for value in seed_values]}"
        )

    lines.append(
        "\nCROSS-DATASET PAIRED STATISTICS"
    )
    lines.append("-" * 160)
    lines.append(
        cross_stats.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    lines.append("\nDATASET DECISIONS")
    lines.append("-" * 160)
    lines.append(
        decisions.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    lines.append("\nSPECTRAL MECHANISM")
    lines.append("-" * 160)
    lines.append(
        mechanism.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    lines.append(
        "\nTOP CLIENT GAINS AND LOSSES "
        "(METHOD-SPECIFIC BEST-VAL ROUNDS)"
    )
    lines.append("-" * 160)

    for dataset in sorted(
        client_deltas["dataset"].unique()
    ):
        subset = client_deltas[
            client_deltas["dataset"]
            == dataset
        ]
        lines.append(f"\n{dataset} — five largest gains")
        lines.append(
            subset.nlargest(
                5,
                "delta_test_f1_pp",
            ).to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            )
        )
        lines.append(
            f"\n{dataset} — five largest losses"
        )
        lines.append(
            subset.nsmallest(
                5,
                "delta_test_f1_pp",
            ).to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            )
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()

    output_dir = (
        args.result_root
        / "analysis_hytg_sp_gin_v20_multidataset_100r"
    )
    bundle_path = (
        args.result_root
        / "hytg_sp_gin_v20_multidataset_100r_analysis_bundle.zip"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    global_rows: list[dict[str, Any]] = []
    mechanism_rows: list[dict[str, Any]] = []
    client_frames: list[pd.DataFrame] = []

    for dataset in args.datasets:
        dataset_lower = dataset.lower()

        for method, pattern in (
            METHOD_PATTERNS.items()
        ):
            for seed in args.seeds:
                result_dir = (
                    args.result_root
                    / pattern.format(
                        dataset_lower=dataset_lower,
                        rounds=args.rounds,
                        seed=seed,
                    )
                )

                if not result_dir.is_dir():
                    raise FileNotFoundError(
                        result_dir
                    )

                global_row = (
                    load_global_metrics(
                        dataset=dataset,
                        method=method,
                        seed=seed,
                        result_dir=result_dir,
                        expected_rounds=(
                            args.rounds
                        ),
                    )
                )
                global_rows.append(
                    global_row
                )
                mechanism_rows.append(
                    load_mechanism(
                        dataset=dataset,
                        method=method,
                        seed=seed,
                        result_dir=result_dir,
                    )
                )
                client_frames.append(
                    load_selected_client_metrics(
                        dataset=dataset,
                        method=method,
                        seed=seed,
                        result_dir=result_dir,
                        selected_round=int(
                            global_row[
                                "selected_round"
                            ]
                        ),
                    )
                )

    raw = pd.DataFrame(global_rows)
    mechanism = pd.DataFrame(
        mechanism_rows
    )
    client_frame = pd.concat(
        client_frames,
        ignore_index=True,
    )

    mean_std = summarize_mean_std(
        raw,
        group_columns=[
            "dataset",
            "method",
        ],
    )
    paired_by_dataset = paired_deltas(
        raw,
        group_by_dataset=True,
    )
    paired_all_pairs = paired_deltas(
        raw,
        group_by_dataset=False,
    )
    cross_stats = cross_dataset_statistics(
        raw,
        bootstrap_samples=(
            args.bootstrap_samples
        ),
        bootstrap_seed=(
            args.bootstrap_seed
        ),
    )
    decisions = dataset_decisions(
        paired_by_dataset
    )
    client_deltas = paired_client_deltas(
        client_frame
    )

    raw.to_csv(
        output_dir
        / "per_seed_global_results.csv",
        index=False,
    )
    mean_std.to_csv(
        output_dir
        / "mean_std_by_dataset_method.csv",
        index=False,
    )
    paired_by_dataset.to_csv(
        output_dir
        / "paired_deltas_by_dataset.csv",
        index=False,
    )
    paired_all_pairs.to_csv(
        output_dir
        / "paired_deltas_all_pairs.csv",
        index=False,
    )
    cross_stats.to_csv(
        output_dir
        / "cross_dataset_statistics.csv",
        index=False,
    )
    decisions.to_csv(
        output_dir
        / "dataset_decisions.csv",
        index=False,
    )
    mechanism.to_csv(
        output_dir
        / "spectral_mechanism_summary.csv",
        index=False,
    )
    client_frame.to_csv(
        output_dir
        / "per_client_selected_round.csv",
        index=False,
    )
    client_deltas.to_csv(
        output_dir
        / "paired_client_deltas.csv",
        index=False,
    )

    report = format_report(
        raw=raw,
        mean_std=mean_std,
        paired_by_dataset=(
            paired_by_dataset
        ),
        cross_stats=cross_stats,
        decisions=decisions,
        mechanism=mechanism,
        client_deltas=client_deltas,
    )

    summary_path = (
        output_dir / "summary.txt"
    )
    summary_path.write_text(
        report,
        encoding="utf-8",
    )
    print(report)

    with zipfile.ZipFile(
        bundle_path,
        mode="w",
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

    print("=" * 160)
    print("Saved analysis directory:")
    print(output_dir)
    print("\nSaved upload bundle:")
    print(bundle_path)


if __name__ == "__main__":
    main()
