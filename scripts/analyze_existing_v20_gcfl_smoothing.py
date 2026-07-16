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
        "topo10_{prefix}_{dataset}_gcfl_plus_100r_seed_{seed}"
    ),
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
        "--prefix",
        default="decisionv1",
    )
    return parser.parse_args()


def resolve(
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


def finite(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite value: {value}")
    return result


def load_frame(
    directory: Path,
    expected_rounds: int,
) -> tuple[pd.DataFrame, dict[str, str], str]:
    path = directory / "metrics.csv"
    frame = pd.read_csv(path)
    round_col = resolve(
        frame,
        ["current_round", "curr_round", "round"],
    )
    columns = {
        "val_f1": resolve(
            frame,
            ["current_val_macro_f1"],
        ),
        "test_f1": resolve(
            frame,
            ["current_test_macro_f1"],
        ),
        "worst_f1": resolve(
            frame,
            ["current_worst_test_macro_f1"],
        ),
        "val_acc": resolve(
            frame,
            ["current_val_accuracy"],
        ),
        "test_acc": resolve(
            frame,
            ["current_test_accuracy"],
        ),
        "worst_acc": resolve(
            frame,
            ["current_worst_test_accuracy"],
        ),
    }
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
            f"{path}: incomplete, "
            f"{frame[round_col].nunique()} rounds"
        )
    return frame, columns, round_col


def select(
    frame: pd.DataFrame,
    columns: dict[str, str],
    round_col: str,
    window: int,
) -> dict[str, Any]:
    score = pd.to_numeric(
        frame[columns["val_f1"]],
        errors="raise",
    ).rolling(
        window,
        min_periods=window,
    ).mean()
    valid_positions = np.flatnonzero(score.notna().to_numpy())
    if not len(valid_positions):
        raise RuntimeError(
            f"Window {window} is longer than run"
        )
    maximum = float(score.iloc[valid_positions].max())
    tied = [
        int(position)
        for position in valid_positions
        if np.isclose(
            float(score.iloc[position]),
            maximum,
            rtol=0.0,
            atol=1e-15,
        )
    ]
    position = tied[0]
    row = frame.iloc[position]
    return {
        "selection_window": int(window),
        "selection_score": maximum,
        "selected_round": int(row[round_col]),
        **{
            key: finite(row[column])
            for key, column in columns.items()
        },
    }


def main() -> None:
    args = parse_args()
    output_dir = (
        args.result_root
        / "analysis_existing_v20_gcfl_smoothing"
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
                    prefix=args.prefix,
                )
                frame, columns, round_col = load_frame(
                    directory,
                    args.rounds,
                )
                for window in args.windows:
                    record = select(
                        frame,
                        columns,
                        round_col,
                        window,
                    )
                    record.update({
                        "dataset": dataset_name,
                        "method": method,
                        "seed": int(seed),
                        "result_dir": str(directory),
                    })
                    rows.append(record)

    raw = pd.DataFrame(rows)
    summary_rows = []
    gap_rows = []

    for (
        dataset,
        method,
        window,
    ), group in raw.groupby(
        ["dataset", "method", "selection_window"],
        sort=True,
    ):
        summary_rows.append({
            "dataset": dataset,
            "method": method,
            "selection_window": int(window),
            "selected_round_mean": float(
                group["selected_round"].mean()
            ),
            "selected_round_std": float(
                group["selected_round"].std(ddof=1)
                if len(group) > 1
                else 0.0
            ),
            "test_f1_mean": float(
                group["test_f1"].mean() * 100.0
            ),
            "test_f1_std": float(
                group["test_f1"].std(ddof=1) * 100.0
                if len(group) > 1
                else 0.0
            ),
            "worst_f1_mean": float(
                group["worst_f1"].mean() * 100.0
            ),
            "worst_f1_std": float(
                group["worst_f1"].std(ddof=1) * 100.0
                if len(group) > 1
                else 0.0
            ),
            "val_f1_mean": float(
                group["val_f1"].mean() * 100.0
            ),
            "val_f1_std": float(
                group["val_f1"].std(ddof=1) * 100.0
                if len(group) > 1
                else 0.0
            ),
        })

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
            values=["test_f1", "worst_f1"],
        )
        for method_a, method_b in [
            ("v20_graph_spectral", "gcfl_plus"),
            ("alpha0", "gcfl_plus"),
            ("v20_graph_spectral", "alpha0"),
        ]:
            for metric in ["test_f1", "worst_f1"]:
                delta = (
                    pivot[(metric, method_a)]
                    - pivot[(metric, method_b)]
                ) * 100.0
                gap_rows.append({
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

    summary = pd.DataFrame(summary_rows)
    gaps = pd.DataFrame(gap_rows)

    raw.to_csv(
        output_dir / "per_seed_selection.csv",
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

    focus = gaps[
        (
            gaps["comparison"]
            == "v20_graph_spectral-minus-gcfl_plus"
        )
    ].copy()

    report = [
        "=" * 150,
        "EXISTING V2.0 VS GCFL+ SMOOTHED VALIDATION SELECTION",
        "Windows use complete causal trailing validation Macro-F1 means.",
        "=" * 150,
        "",
        "MEAN ± STD",
        "-" * 150,
    ]
    for _, row in summary.iterrows():
        report.append(
            f"{row['dataset']:10s} "
            f"window={int(row['selection_window']):2d} "
            f"{row['method']:22s} "
            f"Test={row['test_f1_mean']:.2f}±"
            f"{row['test_f1_std']:.2f} "
            f"Worst={row['worst_f1_mean']:.2f}±"
            f"{row['worst_f1_std']:.2f} "
            f"round={row['selected_round_mean']:.1f}±"
            f"{row['selected_round_std']:.1f}"
        )

    report.extend([
        "",
        "V2.0 MINUS GCFL+",
        "-" * 150,
        focus.to_string(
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
        / "existing_v20_gcfl_smoothing_bundle.zip"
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
