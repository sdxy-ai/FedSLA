#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd


GROUPS = {
    "FedAvg-GIN": ["strict_bpn_fedavg_gin"],
    "FedProx-GIN": ["strict_bpn_fedprox_gin_mu1e3"],
    "FedSSP-official-strict": ["fair_bpn_fedssp_official_strict"],
    "Global-Cheb": ["strict_bpn_global_cheb_k7"],
    "FedSLA-alpha0": ["strict_bpn_fedsla_alpha0_k7_r1"],
    "FedSLA-SUPA-v2": ["strict_bpn_fedsla_supa_v2_center_adapt_beta01_tau05"],
}


CANDIDATES = {
    "best_round": ["best_round"],
    "best_acc": ["best_test_accuracy", "best_acc"],
    "best_macro_f1": ["best_test_macro_f1", "best_macro_f1"],
    "best_worst_acc": ["best_worst_test_accuracy", "best_worst_acc"],
    "current_acc": ["current_test_accuracy", "curr_test_accuracy", "current_acc"],
    "current_macro_f1": ["current_test_macro_f1", "curr_test_macro_f1", "current_macro_f1"],
    "upload": ["current_upload_params", "upload_params", "upload"],
    "download": ["current_download_params", "download_params", "download"],
}


def parse_seed(exp):
    m = re.search(r"seed[_-](\d+)", exp)
    if m:
        return int(m.group(1))
    m = re.search(r"seed(\d+)", exp)
    if m:
        return int(m.group(1))
    return np.nan


def find_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


def read_one(path):
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    if df.empty:
        return None

    last = df.iloc[-1]
    exp = path.parent.name

    row = {
        "exp": exp,
        "seed": parse_seed(exp),
        "path": str(path),
    }

    for out, names in CANDIDATES.items():
        col = find_col(df, names)
        row[out] = last[col] if col else np.nan

    return row


def fmt(vals):
    vals = pd.Series(vals).dropna().astype(float)
    if len(vals) == 0:
        return "-"
    if len(vals) == 1:
        return f"{vals.iloc[0]:.4f}"
    return f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="paper_tables")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in sorted(root.rglob("metrics.csv")):
        one = read_one(p)
        if one is not None:
            rows.append(one)

    all_df = pd.DataFrame(rows)
    if all_df.empty:
        print("No metrics.csv found.")
        return

    summary = []

    for method, patterns in GROUPS.items():
        mask = pd.Series(False, index=all_df.index)
        for pat in patterns:
            mask = mask | all_df["exp"].str.contains(pat, regex=False)

        sub = all_df[mask].drop_duplicates(subset=["exp"]).copy()

        if sub.empty:
            summary.append({
                "method": method,
                "num_runs": 0,
                "seeds": "-",
                "best_acc": "-",
                "best_macro_f1": "-",
                "best_worst_acc": "-",
                "current_acc": "-",
                "current_macro_f1": "-",
                "upload": "-",
                "download": "-",
            })
            continue

        seeds = sorted([int(x) for x in sub["seed"].dropna().unique()])

        summary.append({
            "method": method,
            "num_runs": len(sub),
            "seeds": ",".join(map(str, seeds)),
            "best_acc": fmt(sub["best_acc"]),
            "best_macro_f1": fmt(sub["best_macro_f1"]),
            "best_worst_acc": fmt(sub["best_worst_acc"]),
            "current_acc": fmt(sub["current_acc"]),
            "current_macro_f1": fmt(sub["current_macro_f1"]),
            "upload": fmt(sub["upload"]),
            "download": fmt(sub["download"]),
        })

    out = pd.DataFrame(summary)

    csv_path = out_dir / "table_bpn_strict_all.csv"
    md_path = out_dir / "table_bpn_strict_all.md"

    out.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(out.to_markdown(index=False))

    print(out.to_markdown(index=False))
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()