#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics")
    parser.add_argument(
        "--expected-fp-dim",
        type=int,
        default=14,
    )
    args = parser.parse_args()

    path = Path(args.metrics)
    df = pd.read_csv(path)

    required = [
        "current_supa_active",
        "current_supa_fingerprint_dim",
        "current_supa_beta_mean",
        "current_supa_self_weight_mean",
        "current_supa_effective_cross_transfer_mean",
    ]
    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise SystemExit(
            f"Missing SUPA-v3 columns: {missing}"
        )

    active = df[df["current_supa_active"] > 0.5]

    if active.empty:
        raise SystemExit("SUPA-v3 was never active.")

    fp_dims = set(
        active[
            "current_supa_fingerprint_dim"
        ].astype(int)
    )

    if fp_dims != {args.expected_fp_dim}:
        raise SystemExit(
            f"Unexpected fingerprint dimensions: {fp_dims}"
        )

    print("rows:", len(df))
    print("active rounds:", len(active))
    print("fingerprint dim:", fp_dims)
    print(
        "beta mean:",
        active["current_supa_beta_mean"].mean(),
    )
    print(
        "self weight mean:",
        active["current_supa_self_weight_mean"].mean(),
    )
    print(
        "effective cross transfer:",
        active[
            "current_supa_effective_cross_transfer_mean"
        ].mean(),
    )
    print("PASS: SUPA-v3 diagnostics are valid.")


if __name__ == "__main__":
    main()