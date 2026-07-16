#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


METHOD_PATTERNS = {
    "alpha0": (
        "topo10_hytg_sp_gin_v20_alpha0_100r_"
        "{dataset}_hytg_sp_gin_100r_seed_{seed}"
    ),
    "v20_graph_spectral": (
        "topo10_hytg_sp_gin_v20_graph_spectral_readout_100r_"
        "{dataset}_hytg_sp_gin_100r_seed_{seed}"
    ),
    "gcfl_plus": (
        "topo10_{full_prefix}_{dataset}_gcfl_plus_"
        "100r_seed_{seed}"
    ),
    "gcfl_plus_nosplit": (
        "topo10_{nosplit_prefix}_{dataset}_gcfl_plus_"
        "100r_seed_{seed}"
    ),
}

METRIC_COLUMNS = {
    "val_f1": ["current_val_macro_f1"],
    "test_f1": ["current_test_macro_f1"],
    "worst_f1": ["current_worst_test_macro_f1"],
    "val_acc": ["current_val_accuracy"],
    "test_acc": ["current_test_accuracy"],
    "worst_acc": ["current_worst_test_accuracy"],
}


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
        default=["PROTEINS", "NCI1", "DD"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        type=int,
        default=[1, 5, 10],
    )
    parser.add_argument(
        "--full-prefix",
        default="decisionv1",
    )
    parser.add_argument(
        "--nosplit-prefix",
        default="decisionv1nosplit",
    )
    return parser.parse_args()


def resolve_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
) -> str:
    for name in candidates:
        if name in frame.columns:
            return name
    raise KeyError(
        f"Missing {list(candidates)}; "
        f"available={frame.columns.tolist()}"
    )


def finite_float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite value: {value}")
    return result


def load_metrics(
    directory: Path,
    expected_rounds: int,
) -> tuple[pd.DataFrame, dict[str, str], str]:
    path = directory / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)
    round_col = resolve_column(
        frame,
        ["current_round", "curr_round", "round"],
    )
    frame = frame.copy()
    frame[round_col] = pd.to_numeric(
        frame[round_col],
        errors="raise",
    ).astype(int)
    frame = (
        frame.sort_values(round_col)
        .drop_duplicates(round_col, keep="last")
        .reset_index(drop=True)
    )

    if frame[round_col].nunique() < expected_rounds:
        raise RuntimeError(
            f"{path}: only {frame[round_col].nunique()} rounds"
        )

    columns = {
        key: resolve_column(frame, candidates)
        for key, candidates in METRIC_COLUMNS.items()
    }
    return frame, columns, round_col


def select_smoothed(
    frame: pd.DataFrame,
    columns: dict[str, str],
    round_col: str,
    window: int,
) -> dict[str, Any]:
    if window < 1:
        raise ValueError("Window must be positive")

    val_series = pd.to_numeric(
        frame[columns["val_f1"]],
        errors="raise",
    )
    score = val_series.rolling(
        window=window,
        min_periods=window,
    ).mean()

    valid = score.notna()
    if not valid.any():
        raise RuntimeError(
            f"Not enough rounds for window={window}"
        )

    maximum = float(score[valid].max())
    candidate_positions = np.flatnonzero(
        np.isclose(
            score.to_numpy(dtype=float),
            maximum,
            rtol=0.0,
            atol=1e-15,
            equal_nan=False,
        )
    )
    position = int(candidate_positions[0])
    selected = frame.iloc[position]

    return {
        "selection_window": window,
        "selection_score": maximum,
        "selected_round": int(selected[round_col]),
        **{
            key: finite_float(selected[column])
            for key, column in columns.items()
        },
    }


def summarize_mean_std(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [
        "val_f1",
        "test_f1",
        "worst_f1",
        "val_acc",
        "test_acc",
        "worst_acc",
    ]

    for (
        dataset,
        method,
        window,
    ), group in raw.groupby(
        ["dataset", "method", "selection_window"],
        sort=True,
    ):
        row = {
            "dataset": dataset,
            "method": method,
            "selection_window": int(window),
            "n": int(len(group)),
            "selected_round_mean": float(
                group["selected_round"].mean()
            ),
            "selected_round_std": float(
                group["selected_round"].std(ddof=1)
                if len(group) > 1
                else 0.0
            ),
        }
        for metric in metrics:
            values = (
                group[metric].to_numpy(dtype=float)
                * 100.0
            )
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            )
        rows.append(row)

    return pd.DataFrame(rows)


def paired_gaps(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = ["test_f1", "worst_f1", "val_f1"]
    comparisons = [
        ("v20_graph_spectral", "gcfl_plus"),
        ("gcfl_plus", "gcfl_plus_nosplit"),
        ("gcfl_plus_nosplit", "alpha0"),
        ("v20_graph_spectral", "alpha0"),
    ]
    rows = []

    for (
        dataset,
        window,
    ), group in raw.groupby(
        ["dataset", "selection_window"],
        sort=True,
    ):
        pivot = group.pivot(
            index="seed",
            columns="method",
            values=metrics,
        )

        for method_a, method_b in comparisons:
            for metric in metrics:
                delta = (
                    pivot[(metric, method_a)]
                    - pivot[(metric, method_b)]
                ) * 100.0

                rows.append({
                    "dataset": dataset,
                    "selection_window": int(window),
                    "comparison": (
                        f"{method_a}-minus-{method_b}"
                    ),
                    "metric": metric,
                    "delta_mean_pp": float(delta.mean()),
                    "delta_std_pp": float(
                        delta.std(ddof=1)
                        if len(delta) > 1
                        else 0.0
                    ),
                    "wins": int((delta > 1e-10).sum()),
                    "ties": int(
                        np.isclose(
                            delta,
                            0.0,
                            atol=1e-10,
                        ).sum()
                    ),
                    "losses": int((delta < -1e-10).sum()),
                    **{
                        f"seed{int(seed)}_delta_pp": float(value)
                        for seed, value in delta.items()
                    },
                })

    return pd.DataFrame(rows)


def selection_stability(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (
        dataset,
        method,
        seed,
    ), group in raw.groupby(
        ["dataset", "method", "seed"],
        sort=True,
    ):
        group = group.sort_values("selection_window")
        rows.append({
            "dataset": dataset,
            "method": method,
            "seed": int(seed),
            "round_min": int(group["selected_round"].min()),
            "round_max": int(group["selected_round"].max()),
            "round_range": int(
                group["selected_round"].max()
                - group["selected_round"].min()
            ),
            "test_f1_min": float(
                group["test_f1"].min() * 100.0
            ),
            "test_f1_max": float(
                group["test_f1"].max() * 100.0
            ),
            "test_f1_range_pp": float(
                (
                    group["test_f1"].max()
                    - group["test_f1"].min()
                )
                * 100.0
            ),
            "worst_f1_range_pp": float(
                (
                    group["worst_f1"].max()
                    - group["worst_f1"].min()
                )
                * 100.0
            ),
        })

    return pd.DataFrame(rows)


def ranking_table(summary: pd.DataFrame) -> pd.DataFrame:
    output = summary.copy()
    output["test_rank"] = (
        output.groupby(
            ["dataset", "selection_window"]
        )["test_f1_mean"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    output["worst_rank"] = (
        output.groupby(
            ["dataset", "selection_window"]
        )["worst_f1_mean"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    return output.sort_values(
        [
            "dataset",
            "selection_window",
            "test_rank",
            "method",
        ]
    )


def headline_flips(gaps: pd.DataFrame) -> pd.DataFrame:
    selected = gaps[
        (
            gaps["comparison"]
            == "v20_graph_spectral-minus-gcfl_plus"
        )
        & (gaps["metric"].isin(["test_f1", "worst_f1"]))
    ].copy()

    rows = []
    for (
        dataset,
        metric,
    ), group in selected.groupby(
        ["dataset", "metric"],
        sort=True,
    ):
        group = group.sort_values("selection_window")
        signs = np.sign(
            group["delta_mean_pp"].to_numpy(dtype=float)
        )
        rows.append({
            "dataset": dataset,
            "metric": metric,
            "window1_delta_pp": float(
                group.loc[
                    group["selection_window"] == 1,
                    "delta_mean_pp",
                ].iloc[0]
            ),
            "window5_delta_pp": float(
                group.loc[
                    group["selection_window"] == 5,
                    "delta_mean_pp",
                ].iloc[0]
            ),
            "window10_delta_pp": float(
                group.loc[
                    group["selection_window"] == 10,
                    "delta_mean_pp",
                ].iloc[0]
            ),
            "ranking_sign_flip": int(
                len(set(int(value) for value in signs)) > 1
            ),
        })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    output_dir = (
        args.result_root
        / "analysis_smoothed_val_selection_robustness"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset_name in args.datasets:
        dataset = dataset_name.lower()

        for method, pattern in METHOD_PATTERNS.items():
            for seed in args.seeds:
                directory = args.result_root / pattern.format(
                    dataset=dataset,
                    seed=seed,
                    full_prefix=args.full_prefix,
                    nosplit_prefix=args.nosplit_prefix,
                )
                frame, columns, round_col = load_metrics(
                    directory,
                    args.rounds,
                )

                for window in args.windows:
                    row = select_smoothed(
                        frame,
                        columns,
                        round_col,
                        window,
                    )
                    row.update({
                        "dataset": dataset_name,
                        "method": method,
                        "seed": seed,
                        "result_dir": str(directory),
                    })
                    rows.append(row)

    raw = pd.DataFrame(rows)
    summary = summarize_mean_std(raw)
    gaps = paired_gaps(raw)
    stability = selection_stability(raw)
    ranking = ranking_table(summary)
    flips = headline_flips(gaps)

    raw.to_csv(
        output_dir / "per_seed_smoothed_selection.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "mean_std_by_window.csv",
        index=False,
    )
    gaps.to_csv(
        output_dir / "paired_gaps_by_window.csv",
        index=False,
    )
    stability.to_csv(
        output_dir / "selection_stability.csv",
        index=False,
    )
    ranking.to_csv(
        output_dir / "method_ranking_by_window.csv",
        index=False,
    )
    flips.to_csv(
        output_dir / "headline_sign_flips.csv",
        index=False,
    )

    report = [
        "=" * 160,
        "5/10-ROUND TRAILING VALIDATION MACRO-F1 SELECTION ROBUSTNESS",
        "Each window uses a causal trailing mean with a complete window; ties choose the earliest round.",
        "=" * 160,
        "",
        "MEAN ± STD BY WINDOW",
        "-" * 160,
    ]

    for _, row in summary.iterrows():
        report.append(
            f"{row['dataset']:10s} window={int(row['selection_window']):2d} "
            f"{row['method']:24s} "
            f"Test={row['test_f1_mean']:.2f}±{row['test_f1_std']:.2f} "
            f"Worst={row['worst_f1_mean']:.2f}±{row['worst_f1_std']:.2f} "
            f"Val={row['val_f1_mean']:.2f}±{row['val_f1_std']:.2f} "
            f"round={row['selected_round_mean']:.1f}±"
            f"{row['selected_round_std']:.1f}"
        )

    report.extend([
        "",
        "V2.0 MINUS GCFL+ HEADLINE ROBUSTNESS",
        "-" * 160,
        flips.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
        "",
        "SELECTION INSTABILITY",
        "-" * 160,
        stability.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
        "",
    ])

    text = "\n".join(report)
    print(text)
    (output_dir / "summary.txt").write_text(
        text,
        encoding="utf-8",
    )

    bundle = (
        args.result_root
        / "smoothed_val_selection_robustness_bundle.zip"
    )
    with zipfile.ZipFile(
        bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(output_dir.parent),
                )

    print("Saved:", bundle)


if __name__ == "__main__":
    main()
