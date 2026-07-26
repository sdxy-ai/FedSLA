#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd


def find_col(df, names):
    for name in names:
        if name in df.columns:
            return name
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="results")
    parser.add_argument("--contains", type=str, nargs="*", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    files = sorted(root.rglob("metrics.csv"))

    rows = []

    for path in files:
        exp = path.parent.name

        if args.contains:
            if not any(key in exp for key in args.contains):
                continue

        df = pd.read_csv(path)
        if df.empty:
            continue

        last = df.iloc[-1]

        cols = {
            "active": find_col(df, ["current_supa_active"]),
            "beta": find_col(df, ["current_supa_beta"]),
            "beta_mean": find_col(df, ["current_supa_beta_mean"]),
            "beta_min": find_col(df, ["current_supa_beta_min"]),
            "beta_max": find_col(df, ["current_supa_beta_max"]),
            "tau": find_col(df, ["current_supa_tau"]),
            "fp_dim": find_col(df, ["current_supa_fingerprint_dim"]),
            "self_w_mean": find_col(df, ["current_supa_self_weight_mean"]),
            "self_w_min": find_col(df, ["current_supa_self_weight_min"]),
            "self_w_max": find_col(df, ["current_supa_self_weight_max"]),
            "entropy": find_col(df, ["current_supa_entropy_mean"]),
            "center": find_col(df, ["current_supa_center_fingerprint"]),
            "mask_self": find_col(df, ["current_supa_mask_self"]),
            "adaptive": find_col(df, ["current_supa_adaptive_beta"]),
        }

        if not any(cols.values()):
            continue

        row = {"exp": exp}

        for key, col in cols.items():
            row[key] = last[col] if col else None

        rows.append(row)

    if not rows:
        print("No SUPA stats found.")
        return

    out = pd.DataFrame(rows)
    out = out.sort_values(["active", "exp"], ascending=[False, True])

    print(out.to_string(index=False))


if __name__ == "__main__":
    main()