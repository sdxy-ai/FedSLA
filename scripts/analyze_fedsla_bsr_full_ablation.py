#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze FedSLA-BSR full-method ablations.

Selection rule:
  - Select the earliest round with maximum current_val_accuracy.
  - Report all test/fairness metrics from that same round.
  - Never select using test metrics.

Expected experiment names:
  topo{clients}_fedsla_fullv1_{dataset}_{variant}_{rounds}r_seed_{seed}
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


VARIANT_LABELS = {
    "bsr_only": "BSR-only",
    "bsr_head": "BSR + Local Head",
    "bsr_adapter": "BSR + Adapter",
    "bsr_full": "FedSLA-BSR-Full",
}

COLS = {
    "round": ["current_round", "round", "curr_round"],
    "val_acc": ["current_val_accuracy", "curr_val_accuracy", "val_accuracy"],
    "test_acc": ["current_test_accuracy", "curr_test_accuracy", "test_accuracy"],
    "val_f1": ["current_val_macro_f1", "curr_val_macro_f1", "val_macro_f1"],
    "test_f1": ["current_test_macro_f1", "curr_test_macro_f1", "test_macro_f1"],
    "worst_acc": [
        "current_worst_test_accuracy", "worst_test_accuracy",
    ],
    "worst_f1": [
        "current_worst_test_macro_f1", "worst_test_macro_f1",
    ],
    "std_acc": [
        "current_std_test_accuracy", "std_test_accuracy",
    ],
    "upload": ["current_upload_params", "upload_params"],
    "download": ["current_download_params", "download_params"],
    "comm": ["current_total_comm_params", "total_comm_params"],
}


def find_col(df: pd.DataFrame, names: list[str], required: bool = True):
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    if required:
        raise KeyError(f"Missing {names}; available={list(df.columns)}")
    return None


def locate(root: Path, dataset: str, clients: int, rounds: int, variant: str, seed: int):
    ds = dataset.lower()
    candidates = [
        root / f"topo{clients}_fedsla_fullv1_{ds}_{variant}_{rounds}r_seed_{seed}",
        root / f"topo{clients}_fedsla_fullv1_{ds}_{variant}_{rounds}r_seed_{seed}_seed_{seed}",
    ]
    for path in candidates:
        if (path / "metrics.csv").exists():
            return path
    matches = sorted(
        p for p in root.glob(
            f"*topo{clients}*{ds}*{variant}*{rounds}r*seed*{seed}*"
        )
        if p.is_dir() and (p / "metrics.csv").exists()
    )
    return matches[0] if matches else None


def select(metrics: pd.DataFrame):
    rcol = find_col(metrics, COLS["round"])
    vcol = find_col(metrics, COLS["val_acc"])
    work = metrics.copy()
    work["_round"] = pd.to_numeric(work[rcol], errors="coerce")
    work["_val"] = pd.to_numeric(work[vcol], errors="coerce")
    work = work.dropna(subset=["_round", "_val"])
    if work.empty:
        raise ValueError("No valid validation rows")
    work = work.sort_values(
        ["_val", "_round"], ascending=[False, True], kind="mergesort"
    )
    return work.iloc[0]


def value(row, df, key):
    c = find_col(df, COLS[key], required=False)
    if c is None:
        return float("nan")
    try:
        x = float(row[c])
    except Exception:
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-root", type=Path, default=Path("./results"))
    ap.add_argument("--dataset", default="PROTEINS")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["bsr_only", "bsr_head", "bsr_adapter", "bsr_full"],
    )
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    out = args.output_dir or (
        args.result_root
        / f"analysis_topo{args.clients}_fedsla_full_{args.dataset.lower()}_{args.rounds}r"
    )
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    for variant in args.variants:
        for seed in args.seeds:
            exp = locate(
                args.result_root, args.dataset, args.clients,
                args.rounds, variant, seed
            )
            if exp is None:
                missing.append((variant, seed))
                print(f"[MISSING] {variant} seed={seed}")
                continue

            metrics = pd.read_csv(exp / "metrics.csv")
            clients = pd.read_csv(exp / "client_metrics.csv")
            selected = select(metrics)
            rcol = find_col(metrics, COLS["round"])
            best_round = int(selected[rcol])

            rows.append({
                "variant": variant,
                "label": VARIANT_LABELS.get(variant, variant),
                "seed": seed,
                "experiment_dir": str(exp),
                "metrics_rows": len(metrics),
                "client_rows": len(clients),
                "best_round": best_round,
                "best_val_acc": value(selected, metrics, "val_acc"),
                "test_acc": value(selected, metrics, "test_acc"),
                "best_val_macro_f1": value(selected, metrics, "val_f1"),
                "test_macro_f1": value(selected, metrics, "test_f1"),
                "worst_test_acc": value(selected, metrics, "worst_acc"),
                "worst_test_macro_f1": value(selected, metrics, "worst_f1"),
                "client_acc_std": value(selected, metrics, "std_acc"),
                "upload_params": value(selected, metrics, "upload"),
                "download_params": value(selected, metrics, "download"),
                "total_comm_params": value(selected, metrics, "comm"),
                "complete": (
                    len(metrics) == args.rounds
                    and len(clients) == args.rounds * args.clients
                ),
            })

    if not rows:
        raise SystemExit("No experiments found.")

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out / "per_seed_results.csv", index=False)

    metrics_to_aggregate = [
        "best_round", "best_val_acc", "test_acc",
        "best_val_macro_f1", "test_macro_f1",
        "worst_test_acc", "worst_test_macro_f1",
        "client_acc_std", "upload_params",
        "download_params", "total_comm_params",
    ]

    agg_rows = []
    for variant in args.variants:
        group = per_seed[per_seed["variant"] == variant]
        if group.empty:
            continue
        row = {
            "variant": variant,
            "label": VARIANT_LABELS.get(variant, variant),
            "num_seeds": int(group["seed"].nunique()),
            "all_complete": bool(group["complete"].all()),
        }
        for metric in metrics_to_aggregate:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
        agg_rows.append(row)

    aggregate = pd.DataFrame(agg_rows)
    aggregate.to_csv(out / "aggregate_results.csv", index=False)

    # Validation-only ranking for configuration selection.
    validation_ranking = aggregate.sort_values(
        ["best_val_acc_mean", "best_val_macro_f1_mean"],
        ascending=[False, False],
    )
    validation_ranking.to_csv(out / "validation_only_ranking.csv", index=False)

    lines = [
        "| Variant | Best Val Acc | Test Acc | Test Macro-F1 | "
        "Worst Acc | Worst Macro-F1 | Client Acc Std | Comm./Round |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in aggregate.iterrows():
        def ms(name):
            return (
                f"{100*r[name + '_mean']:.2f} ± "
                f"{100*r[name + '_std']:.2f}"
            )
        lines.append(
            f"| {r['label']} | {ms('best_val_acc')} | {ms('test_acc')} | "
            f"{ms('test_macro_f1')} | {ms('worst_test_acc')} | "
            f"{ms('worst_test_macro_f1')} | {ms('client_acc_std')} | "
            f"{r['total_comm_params_mean']:,.0f} |"
        )
    (out / "paper_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print()
    print("Validation-only ranking (do not use test metrics for selection):")
    print(
        validation_ranking[
            ["label", "best_val_acc_mean", "best_val_macro_f1_mean"]
        ].to_string(index=False)
    )
    print(f"\n[DONE] {out}")

    if args.strict and (missing or not bool(per_seed["complete"].all())):
        raise SystemExit(3)


if __name__ == "__main__":
    main()