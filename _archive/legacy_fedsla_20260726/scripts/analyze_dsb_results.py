#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def expand_paths(patterns: Sequence[str]) -> List[Path]:
    resolved: List[Path] = []
    seen = set()
    for pattern in patterns:
        matches = [
            Path(value)
            for value in glob.glob(pattern)
        ]
        if not matches and Path(pattern).exists():
            matches = [Path(pattern)]
        for path in matches:
            key = str(path.resolve())
            if key not in seen:
                resolved.append(path)
                seen.add(key)
    return sorted(resolved)


def infer_dataset_seed(run_name: str) -> Tuple[str, int]:
    lower = run_name.lower()
    dataset = "unknown"
    for candidate in (
        "proteins",
        "nci1",
        "dd",
        "enzymes",
        "bzr",
    ):
        if f"_{candidate}_" in f"_{lower}_":
            dataset = candidate.upper()
            break
    match = re.search(r"_seed_(\d+)$", lower)
    seed = int(match.group(1)) if match else -1
    return dataset, seed


def first_existing(
    columns: Sequence[str],
    candidates: Sequence[str],
) -> Optional[str]:
    present = set(columns)
    for candidate in candidates:
        if candidate in present:
            return candidate
    return None


def earliest_best_round(
    metrics: pd.DataFrame,
) -> Tuple[int, float]:
    round_col = first_existing(
        metrics.columns,
        ["round", "communication_round"],
    )
    val_col = first_existing(
        metrics.columns,
        [
            "val_macro_f1",
            "curr_val_macro_f1",
            "current_val_macro_f1",
        ],
    )
    if round_col is None or val_col is None:
        raise ValueError(
            "metrics.csv lacks round or validation Macro-F1"
        )
    work = metrics[
        [round_col, val_col]
    ].copy()
    work[round_col] = pd.to_numeric(
        work[round_col],
        errors="coerce",
    )
    work[val_col] = pd.to_numeric(
        work[val_col],
        errors="coerce",
    )
    work = work.dropna()
    best = float(work[val_col].max())
    selected = work[
        np.isclose(
            work[val_col],
            best,
            rtol=0.0,
            atol=1e-12,
        )
    ]
    return int(selected[round_col].min()), best


def summarize_run(
    result_dir: Path,
    method: str,
) -> Dict[str, object]:
    metrics_path = result_dir / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    metrics = pd.read_csv(metrics_path)
    selected_round, selected_val = (
        earliest_best_round(metrics)
    )
    round_col = first_existing(
        metrics.columns,
        ["round", "communication_round"],
    )
    selected_rows = metrics[
        pd.to_numeric(
            metrics[round_col],
            errors="coerce",
        )
        == selected_round
    ]
    selected_row = selected_rows.iloc[0]

    test_f1_col = first_existing(
        metrics.columns,
        [
            "test_macro_f1",
            "curr_test_macro_f1",
            "current_test_macro_f1",
        ],
    )
    test_acc_col = first_existing(
        metrics.columns,
        [
            "test_acc",
            "curr_test_acc",
            "current_test_acc",
        ],
    )
    dataset, seed = infer_dataset_seed(
        result_dir.name
    )
    row: Dict[str, object] = {
        "method": method,
        "run_name": result_dir.name,
        "dataset": dataset,
        "seed": seed,
        "selected_round": selected_round,
        "selected_val_macro_f1": selected_val,
        "selected_test_macro_f1": (
            float(selected_row[test_f1_col])
            if test_f1_col is not None
            else np.nan
        ),
        "selected_test_acc": (
            float(selected_row[test_acc_col])
            if test_acc_col is not None
            else np.nan
        ),
    }

    clients_path = (
        result_dir / "client_metrics.csv"
    )
    if clients_path.exists():
        clients = pd.read_csv(clients_path)
        client_round = first_existing(
            clients.columns,
            ["round", "communication_round"],
        )
        client_f1 = first_existing(
            clients.columns,
            [
                "test_macro_f1",
                "client_test_macro_f1",
                "macro_f1",
            ],
        )
        if (
            client_round is not None
            and client_f1 is not None
        ):
            selected_clients = clients[
                pd.to_numeric(
                    clients[client_round],
                    errors="coerce",
                )
                == selected_round
            ]
            values = pd.to_numeric(
                selected_clients[client_f1],
                errors="coerce",
            ).dropna()
            if len(values):
                row[
                    "selected_worst_client_macro_f1"
                ] = float(values.min())
                row[
                    "selected_client_macro_f1_std"
                ] = float(values.std(ddof=0))

    val_col = first_existing(
        metrics.columns,
        [
            "val_macro_f1",
            "curr_val_macro_f1",
            "current_val_macro_f1",
        ],
    )
    if val_col is not None:
        values = pd.to_numeric(
            metrics[val_col],
            errors="coerce",
        ).dropna()
        if len(values):
            row["val_macro_f1_auc"] = float(
                values.mean()
            )

    decisions_path = (
        result_dir / "dsb_decisions.csv"
    )
    if decisions_path.exists():
        decisions = pd.read_csv(decisions_path)
        accepted = pd.to_numeric(
            decisions.get(
                "accepted",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        ).dropna()
        selected = pd.to_numeric(
            decisions.get(
                "selected",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        ).fillna(0)
        alpha = pd.to_numeric(
            decisions.get(
                "alpha",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        )
        row["dsb_candidate_acceptance_rate"] = (
            float(accepted.mean())
            if len(accepted)
            else 0.0
        )
        row["dsb_selected_decision_count"] = int(
            (selected > 0.5).sum()
        )
        if len(alpha) and bool(
            (selected > 0.5).any()
        ):
            row["dsb_selected_alpha_mean"] = float(
                alpha[selected > 0.5].mean()
            )
        else:
            row["dsb_selected_alpha_mean"] = 0.0
    return row


def collect_runs(
    paths: Sequence[Path],
    method: str,
) -> pd.DataFrame:
    rows = []
    for path in paths:
        try:
            rows.append(
                summarize_run(path, method)
            )
        except Exception as exc:
            rows.append(
                {
                    "method": method,
                    "run_name": path.name,
                    "error": str(exc),
                }
            )
    return pd.DataFrame(rows)


def paired_comparison(
    baseline: pd.DataFrame,
    dsb: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["dataset", "seed"]
    metrics = [
        "selected_test_macro_f1",
        "selected_test_acc",
        "selected_worst_client_macro_f1",
        "selected_client_macro_f1_std",
        "val_macro_f1_auc",
    ]
    left_columns = keys + [
        column
        for column in metrics
        if column in baseline.columns
    ]
    right_columns = keys + [
        column
        for column in metrics
        if column in dsb.columns
    ]
    merged = baseline[left_columns].merge(
        dsb[right_columns],
        on=keys,
        how="inner",
        suffixes=("_baseline", "_dsb"),
    )
    for metric in metrics:
        left = f"{metric}_baseline"
        right = f"{metric}_dsb"
        if (
            left in merged.columns
            and right in merged.columns
        ):
            if metric in {
                "selected_client_macro_f1_std"
            }:
                merged[f"{metric}_improvement"] = (
                    merged[left] - merged[right]
                )
            else:
                merged[f"{metric}_improvement"] = (
                    merged[right] - merged[left]
                )
    return merged


def aggregate_paired(
    paired: pd.DataFrame,
) -> pd.DataFrame:
    if paired.empty:
        return pd.DataFrame()
    improvement_columns = [
        column
        for column in paired.columns
        if column.endswith("_improvement")
    ]
    rows = []
    for dataset, group in paired.groupby(
        "dataset"
    ):
        row: Dict[str, object] = {
            "dataset": dataset,
            "pair_count": int(len(group)),
        }
        for column in improvement_columns:
            values = pd.to_numeric(
                group[column],
                errors="coerce",
            ).dropna()
            row[f"{column}_mean"] = (
                float(values.mean())
                if len(values)
                else np.nan
            )
            row[f"{column}_median"] = (
                float(values.median())
                if len(values)
                else np.nan
            )
            row[f"{column}_win_rate"] = (
                float((values > 0).mean())
                if len(values)
                else np.nan
            )
        rows.append(row)

    overall: Dict[str, object] = {
        "dataset": "OVERALL",
        "pair_count": int(len(paired)),
    }
    for column in improvement_columns:
        values = pd.to_numeric(
            paired[column],
            errors="coerce",
        ).dropna()
        overall[f"{column}_mean"] = (
            float(values.mean())
            if len(values)
            else np.nan
        )
        overall[f"{column}_median"] = (
            float(values.median())
            if len(values)
            else np.nan
        )
        overall[f"{column}_win_rate"] = (
            float((values > 0).mean())
            if len(values)
            else np.nan
        )
    rows.append(overall)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--dsb",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        default="results/dsb_stage2_analysis",
    )
    args = parser.parse_args()

    baseline_paths = expand_paths(
        args.baseline
    )
    dsb_paths = expand_paths(args.dsb)
    baseline = collect_runs(
        baseline_paths,
        "hytg_sp_gin",
    )
    dsb = collect_runs(
        dsb_paths,
        "hytg_sp_gin_dsb",
    )
    paired = paired_comparison(
        baseline,
        dsb,
    )
    aggregate = aggregate_paired(paired)

    output = Path(args.output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )
    pd.concat(
        [baseline, dsb],
        ignore_index=True,
    ).to_csv(
        output / "dsb_run_summary.csv",
        index=False,
    )
    paired.to_csv(
        output / "dsb_paired_comparison.csv",
        index=False,
    )
    aggregate.to_csv(
        output / "dsb_aggregate_comparison.csv",
        index=False,
    )

    print(
        "\n=== DSB PAIRED COMPARISON ==="
    )
    print(
        aggregate.to_string(index=False)
        if not aggregate.empty
        else "No matched dataset-seed pairs."
    )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
