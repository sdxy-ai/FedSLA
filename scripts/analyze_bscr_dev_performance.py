#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


METHOD_LABELS = {
    "global_cheb": "Global-Cheb",
    "bsr": "Old BSR",
    "uniform_peer": "BSR-UniformPeer",
    "bscr": "FedSLA-BSCR",
}

METRIC_COLUMNS = {
    "round": ["current_round", "curr_round", "round", "round_idx"],
    "val_acc": [
        "current_val_accuracy", "curr_val_accuracy",
        "val_accuracy", "accuracy_val", "val_acc",
    ],
    "val_f1": [
        "current_val_macro_f1", "curr_val_macro_f1",
        "val_macro_f1", "macro_f1_val", "val_f1",
    ],
    "worst_val_acc": [
        "current_worst_val_accuracy", "curr_worst_val_accuracy",
        "worst_val_accuracy", "worst_val_acc",
    ],
    "worst_val_f1": [
        "current_worst_val_macro_f1", "curr_worst_val_macro_f1",
        "worst_val_macro_f1", "worst_val_f1",
    ],
    "std_val_acc": [
        "current_std_val_accuracy", "curr_std_val_accuracy",
        "std_val_accuracy", "val_client_acc_std",
    ],
}

CLIENT_COLUMNS = {
    "round": ["round", "current_round", "curr_round"],
    "client": ["client_id", "client", "client_idx", "cid"],
    "val_acc": ["val_accuracy", "accuracy_val", "current_val_accuracy", "val_acc"],
    "val_f1": ["val_macro_f1", "macro_f1_val", "current_val_macro_f1", "val_f1"],
}


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    exact = {str(column).lower(): str(column) for column in frame.columns}
    normalized = {normalize(column): str(column) for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    for candidate in candidates:
        key = normalize(candidate)
        if key in normalized:
            return normalized[key]
    if required:
        raise KeyError(
            f"Missing columns {list(candidates)}; available={list(frame.columns)}"
        )
    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def finite(row: pd.Series, column: Optional[str]) -> float:
    if column is None:
        return math.nan
    value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) and math.isfinite(float(value)) else math.nan


def select_by_val_accuracy(metrics: pd.DataFrame):
    columns = {
        name: find_column(
            metrics,
            candidates,
            required=name in {"round", "val_acc"},
        )
        for name, candidates in METRIC_COLUMNS.items()
    }
    work = metrics.copy()
    work["_round"] = numeric(work[columns["round"]])
    work["_val_acc"] = numeric(work[columns["val_acc"]])
    work = work.dropna(subset=["_round", "_val_acc"])
    if work.empty:
        raise ValueError("No valid validation rows")
    work = work.sort_values(
        ["_val_acc", "_round"],
        ascending=[False, True],
        kind="mergesort",
    )
    return work.iloc[0], columns


def client_val_stats(client_metrics: pd.DataFrame, selected_round: int) -> dict:
    round_col = find_column(client_metrics, CLIENT_COLUMNS["round"])
    client_col = find_column(client_metrics, CLIENT_COLUMNS["client"])
    acc_col = find_column(
        client_metrics, CLIENT_COLUMNS["val_acc"], required=False
    )
    f1_col = find_column(
        client_metrics, CLIENT_COLUMNS["val_f1"], required=False
    )
    selected = client_metrics[
        numeric(client_metrics[round_col]) == selected_round
    ]
    result = {
        "num_clients": int(selected[client_col].nunique()),
        "worst_val_acc": math.nan,
        "worst_val_macro_f1": math.nan,
        "val_client_acc_std": math.nan,
    }
    if acc_col:
        values = numeric(selected[acc_col]).dropna()
        if len(values):
            result["worst_val_acc"] = float(values.min())
            result["val_client_acc_std"] = float(values.std(ddof=0))
    if f1_col:
        values = numeric(selected[f1_col]).dropna()
        if len(values):
            result["worst_val_macro_f1"] = float(values.min())
    return result


def format_pm(mean: float, std: float) -> str:
    if not math.isfinite(mean):
        return "NA"
    return f"{100.0 * mean:.2f} ± {100.0 * std:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Development-only analysis: select the earliest maximum "
            "validation-accuracy round and do not inspect test metrics."
        )
    )
    parser.add_argument("--result-root", type=Path, default=Path("./results"))
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3, 4])
    parser.add_argument("--prefix", default="topo10_bscrdev")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["global_cheb", "bsr", "uniform_peer", "bscr"],
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    rows = []
    missing = []
    invalid = []
    dataset = args.dataset.lower()

    for method in args.methods:
        for seed in args.seeds:
            exp_name = (
                f"{args.prefix}_{dataset}_{method}_"
                f"{args.rounds}r_seed_{seed}"
            )
            exp_dir = args.result_root / exp_name
            metrics_path = exp_dir / "metrics.csv"
            clients_path = exp_dir / "client_metrics.csv"
            if not metrics_path.is_file() or not clients_path.is_file():
                print(f"[MISSING] {exp_dir}")
                missing.append(exp_name)
                continue

            metrics = pd.read_csv(metrics_path)
            clients = pd.read_csv(clients_path)
            selected, columns = select_by_val_accuracy(metrics)
            selected_round = int(finite(selected, columns["round"]))
            local = client_val_stats(clients, selected_round)

            def metric_or_fallback(name: str, fallback: str) -> float:
                value = finite(selected, columns[name])
                return value if math.isfinite(value) else float(local[fallback])

            client_round_col = find_column(
                clients, CLIENT_COLUMNS["round"]
            )
            complete = (
                len(metrics) == args.rounds
                and numeric(metrics[columns["round"]]).nunique() == args.rounds
                and len(clients) == args.rounds * args.clients
                and numeric(clients[client_round_col]).nunique() == args.rounds
                and local["num_clients"] == args.clients
            )
            if not complete:
                invalid.append(exp_name)
                print(
                    f"[INCOMPLETE] {exp_name}: metrics_rows={len(metrics)}, "
                    f"client_rows={len(clients)}, selected_clients={local['num_clients']}"
                )

            rows.append({
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "seed": seed,
                "experiment_dir": str(exp_dir),
                "selected_round": selected_round,
                "best_val_acc": finite(selected, columns["val_acc"]),
                "val_macro_f1_at_selected_round": finite(
                    selected, columns["val_f1"]
                ),
                "worst_val_acc": metric_or_fallback(
                    "worst_val_acc", "worst_val_acc"
                ),
                "worst_val_macro_f1": metric_or_fallback(
                    "worst_val_f1", "worst_val_macro_f1"
                ),
                "val_client_acc_std": metric_or_fallback(
                    "std_val_acc", "val_client_acc_std"
                ),
                "num_clients": local["num_clients"],
                "metrics_rows": len(metrics),
                "client_rows": len(clients),
                "complete": complete,
            })

    if not rows:
        raise SystemExit("No complete experiment was found.")

    per_seed = pd.DataFrame(rows)
    aggregate_rows = []
    metric_names = [
        "selected_round",
        "best_val_acc",
        "val_macro_f1_at_selected_round",
        "worst_val_acc",
        "worst_val_macro_f1",
        "val_client_acc_std",
    ]
    for method in args.methods:
        group = per_seed[per_seed["method"] == method]
        if group.empty:
            continue
        row = {
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "num_seeds": int(group["seed"].nunique()),
        }
        for metric in metric_names:
            values = numeric(group[metric]).dropna()
            row[f"{metric}_mean"] = (
                float(values.mean()) if len(values) else math.nan
            )
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
        aggregate_rows.append(row)

    aggregate = pd.DataFrame(aggregate_rows)
    out_dir = (
        args.result_root
        / f"analysis_{args.prefix}_{dataset}_{args.rounds}r_dev"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out_dir / "per_seed_validation.csv", index=False)
    aggregate.to_csv(out_dir / "aggregate_validation.csv", index=False)

    lines = [
        "| Method | Selected Round | Val Acc | Val Macro-F1 | "
        "Worst Val Acc | Worst Val Macro-F1 | Val Client Acc Std |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in aggregate.iterrows():
        lines.append(
            f"| {row.method_label} | "
            f"{row.selected_round_mean:.1f} ± {row.selected_round_std:.1f} | "
            f"{format_pm(row.best_val_acc_mean, row.best_val_acc_std)} | "
            f"{format_pm(row.val_macro_f1_at_selected_round_mean, row.val_macro_f1_at_selected_round_std)} | "
            f"{format_pm(row.worst_val_acc_mean, row.worst_val_acc_std)} | "
            f"{format_pm(row.worst_val_macro_f1_mean, row.worst_val_macro_f1_std)} | "
            f"{format_pm(row.val_client_acc_std_mean, row.val_client_acc_std_std)} |"
        )
    table = "\n".join(lines) + "\n"
    (out_dir / "validation_table.md").write_text(table, encoding="utf-8")
    print("\n" + table)

    indexed = aggregate.set_index("method")
    if "bscr" in indexed.index:
        bscr = indexed.loc["bscr"]
        print("[BSCR validation deltas]")
        for baseline in ["global_cheb", "bsr", "uniform_peer"]:
            if baseline not in indexed.index:
                continue
            other = indexed.loc[baseline]
            acc_delta = 100.0 * (
                bscr.best_val_acc_mean - other.best_val_acc_mean
            )
            f1_delta = 100.0 * (
                bscr.val_macro_f1_at_selected_round_mean
                - other.val_macro_f1_at_selected_round_mean
            )
            worst_f1_delta = 100.0 * (
                bscr.worst_val_macro_f1_mean
                - other.worst_val_macro_f1_mean
            )
            print(
                f"  vs {METHOD_LABELS.get(baseline, baseline):16s}: "
                f"Val Acc {acc_delta:+.2f} pp, "
                f"Val Macro-F1 {f1_delta:+.2f} pp, "
                f"Worst Val F1 {worst_f1_delta:+.2f} pp"
            )

    print(f"[DONE] {out_dir}")
    if args.strict and (missing or invalid):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())