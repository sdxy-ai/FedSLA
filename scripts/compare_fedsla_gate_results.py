#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare FedSLA / Global-Cheb / FedSLA-Gate experiments.

Usage examples:

1) Compare all debug BPN experiments:
python scripts/compare_fedsla_gate_results.py --root results --contains debug_bpn

2) Compare topology PROTEINS experiments:
python scripts/compare_fedsla_gate_results.py --root results --contains debug_topo_proteins

3) Compare topology NCI1 experiments:
python scripts/compare_fedsla_gate_results.py --root results --contains debug_topo_nci1

4) Compare all FedSLA-Gate related runs:
python scripts/compare_fedsla_gate_results.py --root results --contains fedsla_gate

5) Save markdown table:
python scripts/compare_fedsla_gate_results.py --root results --contains debug_bpn --out results/bpn_compare.md
"""

import argparse
import re
from pathlib import Path

import pandas as pd


def find_col(df, candidates, default=None):
    """Find the first existing column from candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    return default


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def fmt_mean_std(mean, std, digits=4):
    if mean is None or pd.isna(mean):
        return "-"
    if std is None or pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def normalize_exp_name(name):
    """
    Normalize experiment name for multi-seed grouping.

    Examples:
      main_bpn_fedsla_gate_seed0_seed_0 -> main_bpn_fedsla_gate
      main_bpn_fedsla_gate_seed1_seed_1 -> main_bpn_fedsla_gate
    """
    name = re.sub(r"_seed_\d+$", "", name)
    name = re.sub(r"_seed\d+$", "", name)
    name = re.sub(r"-seed-\d+$", "", name)
    name = re.sub(r"seed\d+$", "", name)
    name = name.rstrip("_-")
    return name


def infer_seed(name):
    patterns = [
        r"_seed_(\d+)$",
        r"_seed(\d+)$",
        r"-seed-(\d+)$",
        r"seed(\d+)$",
    ]
    for p in patterns:
        m = re.search(p, name)
        if m:
            return int(m.group(1))
    return None


def read_one_metrics(metrics_path):
    exp_dir = metrics_path.parent
    exp_name = exp_dir.name

    df = pd.read_csv(metrics_path)
    if df.empty:
        return None

    last = df.iloc[-1]

    round_col = find_col(df, ["round", "communication_round", "current_round"])
    best_round_col = find_col(
        df,
        [
            "best_round",
            "best_test_round",
            "best_accuracy_round",
            "best_test_accuracy_round",
        ],
    )

    best_acc_col = find_col(
        df,
        [
            "best_test_accuracy",
            "best_accuracy_test",
            "best_test_acc",
            "best_acc_test",
            "best_test",
        ],
    )

    best_f1_col = find_col(
        df,
        [
            "best_test_macro_f1",
            "best_macro_f1_test",
            "best_test_f1",
            "best_macro_f1",
        ],
    )

    best_worst_col = find_col(
        df,
        [
            "best_worst_test_accuracy",
            "best_test_worst_accuracy",
            "best_worst_acc",
            "best_worst_test_acc",
        ],
    )

    current_acc_col = find_col(
        df,
        [
            "current_test_accuracy",
            "curr_test_accuracy",
            "current_test_acc",
            "curr_test_acc",
        ],
    )

    current_f1_col = find_col(
        df,
        [
            "current_test_macro_f1",
            "curr_test_macro_f1",
            "current_macro_f1",
            "curr_macro_f1",
        ],
    )

    upload_col = find_col(
        df,
        [
            "num_upload_params",
            "upload_params",
            "current_upload",
            "current_upload_params",
            "avg_upload_params",
        ],
    )

    adapter_params_col = find_col(
        df,
        [
            "adapter_params",
            "adapter_params_avg",
            "current_adapter_params_avg",
            "avg_adapter_params",
        ],
    )

    gate_mean_col = find_col(
        df,
        [
            "current_adapter_gate_mean",
            "adapter_gate_mean",
            "gate_mean",
        ],
    )

    gate_min_col = find_col(
        df,
        [
            "current_adapter_gate_min",
            "adapter_gate_min",
            "gate_min",
        ],
    )

    gate_max_col = find_col(
        df,
        [
            "current_adapter_gate_max",
            "adapter_gate_max",
            "gate_max",
        ],
    )

    gate_score_col = find_col(
        df,
        [
            "current_adapter_gate_score_mean",
            "adapter_gate_score_mean",
            "gate_score_mean",
        ],
    )


    supa_active_col = find_col(
        df,
        [
            "current_supa_active",
            "supa_active",
        ],
    )

    supa_self_weight_mean_col = find_col(
        df,
        [
            "current_supa_self_weight_mean",
            "supa_self_weight_mean",
        ],
    )

    supa_self_weight_min_col = find_col(
        df,
        [
            "current_supa_self_weight_min",
            "supa_self_weight_min",
        ],
    )

    supa_self_weight_max_col = find_col(
        df,
        [
            "current_supa_self_weight_max",
            "supa_self_weight_max",
        ],
    )

    supa_entropy_mean_col = find_col(
        df,
        [
            "current_supa_entropy_mean",
            "supa_entropy_mean",
        ],
    )

    supa_fingerprint_dim_col = find_col(
        df,
        [
            "current_supa_fingerprint_dim",
            "supa_fingerprint_dim",
        ],
    )

    # Best round fallback:
    # If best_round is not directly saved, infer it by the max best/current test accuracy column.
    if best_round_col is not None:
        best_round = safe_float(last[best_round_col])
    else:
        if best_acc_col is not None:
            idx = df[best_acc_col].astype(float).idxmax()
            best_round = safe_float(df.loc[idx, round_col]) if round_col else int(idx)
        elif current_acc_col is not None:
            idx = df[current_acc_col].astype(float).idxmax()
            best_round = safe_float(df.loc[idx, round_col]) if round_col else int(idx)
        else:
            best_round = None

    row = {
        "exp": exp_name,
        "group": normalize_exp_name(exp_name),
        "seed": infer_seed(exp_name),
        "metrics_path": str(metrics_path),
        "best_round": best_round,
        "best_acc": safe_float(last[best_acc_col]) if best_acc_col else None,
        "best_macro_f1": safe_float(last[best_f1_col]) if best_f1_col else None,
        "best_worst_acc": safe_float(last[best_worst_col]) if best_worst_col else None,
        "current_acc": safe_float(last[current_acc_col]) if current_acc_col else None,
        "current_macro_f1": safe_float(last[current_f1_col]) if current_f1_col else None,
        "upload": safe_float(last[upload_col]) if upload_col else None,
        "adapter_params": safe_float(last[adapter_params_col]) if adapter_params_col else None,
        "gate_mean": safe_float(last[gate_mean_col]) if gate_mean_col else None,
        "gate_min": safe_float(last[gate_min_col]) if gate_min_col else None,
        "gate_max": safe_float(last[gate_max_col]) if gate_max_col else None,
        "gate_score_mean": safe_float(last[gate_score_col]) if gate_score_col else None,
    }

    return row


def collect_results(root, contains=None):
    root = Path(root)
    metrics_files = sorted(root.rglob("metrics.csv"))

    rows = []
    for metrics_path in metrics_files:
        exp_name = metrics_path.parent.name

        if contains:
            if isinstance(contains, str):
                contains_list = [contains]
            else:
                contains_list = contains

            matched = any(key in exp_name for key in contains_list)
            if not matched:
                continue

        try:
            row = read_one_metrics(metrics_path)
            if row is not None:
                rows.append(row)
        except Exception as e:
            print(f"[WARN] Failed to read {metrics_path}: {e}")

    return pd.DataFrame(rows)


def make_run_table(df):
    if df.empty:
        return df

    table = df.copy()

    preferred_cols = [
        "exp",
        "seed",
        "best_round",
        "best_acc",
        "best_macro_f1",
        "best_worst_acc",
        "current_acc",
        "current_macro_f1",
        "upload",
        "adapter_params",
        "gate_mean",
        "gate_min",
        "gate_max",
        "gate_score_mean",
        "supa_active",
        "supa_self_w_mean",
        "supa_self_w_min",
        "supa_self_w_max",
        "supa_entropy",
        "supa_fp_dim",
    ]

    existing_cols = [c for c in preferred_cols if c in table.columns]
    table = table[existing_cols]

    sort_cols = []
    if "best_acc" in table.columns:
        sort_cols.append("best_acc")
    if "best_macro_f1" in table.columns:
        sort_cols.append("best_macro_f1")

    if sort_cols:
        table = table.sort_values(sort_cols, ascending=False)

    return table


def make_group_table(df):
    if df.empty:
        return df

    metrics = [
        "best_acc",
        "best_macro_f1",
        "best_worst_acc",
        "current_acc",
        "current_macro_f1",
        "upload",
        "adapter_params",
        "gate_mean",
        "gate_min",
        "gate_max",
        "gate_score_mean",
        "supa_active",
        "supa_self_w_mean",
        "supa_self_w_min",
        "supa_self_w_max",
        "supa_entropy",
        "supa_fp_dim",
    ]

    rows = []
    for group, g in df.groupby("group"):
        row = {
            "group": group,
            "num_runs": len(g),
            "seeds": ",".join(
                str(int(x)) for x in sorted(g["seed"].dropna().unique())
            )
            if "seed" in g.columns
            else "",
        }

        for m in metrics:
            if m not in g.columns:
                continue
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            if len(vals) == 0:
                row[m] = "-"
            elif len(vals) == 1:
                row[m] = fmt_mean_std(vals.mean(), None)
            else:
                row[m] = fmt_mean_std(vals.mean(), vals.std(ddof=1))

        rows.append(row)

    table = pd.DataFrame(rows)

    # Sort by best_acc when possible.
    if "best_acc" in table.columns:
        numeric_best = (
            table["best_acc"]
            .astype(str)
            .str.extract(r"([0-9.]+)")
            .astype(float)[0]
        )
        table = table.assign(_sort_best_acc=numeric_best)
        table = table.sort_values("_sort_best_acc", ascending=False)
        table = table.drop(columns=["_sort_best_acc"])

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="results")
    parser.add_argument(
        "--contains",
        type=str,
        nargs="*",
        default=None,
        help="Only include experiments whose folder name contains these keywords.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional markdown output path.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional CSV output path for per-run results.",
    )
    args = parser.parse_args()

    df = collect_results(args.root, args.contains)

    if df.empty:
        print("No metrics.csv found.")
        print(f"root = {args.root}")
        print(f"contains = {args.contains}")
        return

    run_table = make_run_table(df)
    group_table = make_group_table(df)

    print("\n# Per-run comparison\n")
    print(run_table.to_markdown(index=False))

    print("\n# Grouped mean/std comparison\n")
    print(group_table.to_markdown(index=False))

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        run_table.to_csv(csv_path, index=False)
        print(f"\nSaved CSV to: {csv_path}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("# Per-run comparison\n\n")
            f.write(run_table.to_markdown(index=False))
            f.write("\n\n# Grouped mean/std comparison\n\n")
            f.write(group_table.to_markdown(index=False))
            f.write("\n")

        print(f"\nSaved markdown to: {out_path}")


if __name__ == "__main__":
    main()