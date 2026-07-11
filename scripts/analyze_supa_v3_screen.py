#!/usr/bin/env python3

import argparse
import re
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument(
        "--out",
        default="paper_tables/supa_v3_screen.csv",
    )
    args = parser.parse_args()

    root = Path(args.root)
    pattern = (
        f"screen_bpn_supa_v3_b*_rho*_seed"
        f"{args.seed}_seed_{args.seed}/metrics.csv"
    )
    rows = []

    for path in sorted(root.glob(pattern)):
        df = pd.read_csv(path)

        if len(df) < args.rounds:
            continue

        last = df.iloc[-1]
        name = path.parent.name
        match = re.search(
            r"_b([0-9p]+)_rho([0-9p]+)_seed",
            name,
        )

        if match is None:
            continue

        rows.append(
            {
                "experiment": name,
                "beta_max": float(
                    match.group(1).replace("p", ".")
                ),
                "self_weight": float(
                    match.group(2).replace("p", ".")
                ),
                "best_round": int(last["best_round"]),
                "best_val_accuracy": float(
                    last["best_val_accuracy"]
                ),
                "best_worst_val_accuracy": float(
                    last["best_worst_val_accuracy"]
                ),
                "best_std_val_accuracy": float(
                    last["best_std_val_accuracy"]
                ),
                "supa_beta_mean": float(
                    last.get(
                        "current_supa_beta_mean",
                        float("nan"),
                    )
                ),
                "supa_effective_cross": float(
                    last.get(
                        "current_supa_effective_cross_transfer_mean",
                        float("nan"),
                    )
                ),
                "supa_fp_dim": float(
                    last.get(
                        "current_supa_fingerprint_dim",
                        float("nan"),
                    )
                ),
            }
        )

    if not rows:
        raise SystemExit("No complete SUPA-v3 screen runs found.")

    result = pd.DataFrame(rows)

    # Validation-only selection:
    # 1. retain configurations within 0.5 percentage points of best val Acc;
    # 2. maximize worst-client val Acc;
    # 3. minimize client val Acc standard deviation.
    best_val = result["best_val_accuracy"].max()
    candidates = result[
        result["best_val_accuracy"] >= best_val - 0.005
    ].copy()
    candidates = candidates.sort_values(
        [
            "best_worst_val_accuracy",
            "best_std_val_accuracy",
            "best_val_accuracy",
        ],
        ascending=[False, True, False],
    )
    selected = candidates.iloc[0]["experiment"]

    result["selected_by_validation"] = (
        result["experiment"] == selected
    )
    result = result.sort_values(
        [
            "selected_by_validation",
            "best_val_accuracy",
            "best_worst_val_accuracy",
        ],
        ascending=[False, False, False],
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)

    print(result.to_markdown(index=False))
    print(f"\nSelected by validation: {selected}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()