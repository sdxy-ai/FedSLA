#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


METRIC_TOKENS = ("accuracy", "macro_f1", "loss")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--alpha-prefix",
        default="gcflactualv2_dev_alpha0",
    )
    parser.add_argument(
        "--gcfl-prefix",
        default="pairv2nosplit",
    )
    parser.add_argument("--gcfl-rounds", type=int, default=100)
    return parser.parse_args()


def resolve(frame: pd.DataFrame, names: Iterable[str]) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise KeyError(f"Missing {list(names)}")


def compare(
    alpha_path: Path,
    gcfl_path: Path,
    rounds: int,
    client_level: bool,
):
    alpha = pd.read_csv(alpha_path)
    gcfl = pd.read_csv(gcfl_path)

    alpha_round = resolve(alpha, ["current_round", "curr_round", "round"])
    gcfl_round = resolve(gcfl, ["current_round", "curr_round", "round"])

    rename_alpha = {alpha_round: "_round"}
    rename_gcfl = {gcfl_round: "_round"}
    keys = ["_round"]

    if client_level:
        alpha_client = resolve(
            alpha,
            ["client_id", "client", "client_idx", "cid"],
        )
        gcfl_client = resolve(
            gcfl,
            ["client_id", "client", "client_idx", "cid"],
        )
        rename_alpha[alpha_client] = "_client"
        rename_gcfl[gcfl_client] = "_client"
        keys.append("_client")

    alpha = alpha.rename(columns=rename_alpha)
    gcfl = gcfl.rename(columns=rename_gcfl)
    alpha = alpha[alpha["_round"] < rounds]
    gcfl = gcfl[gcfl["_round"] < rounds]

    numeric = [
        column
        for column in alpha.columns
        if (
            column not in keys
            and column in gcfl.columns
            and any(
                token in column.lower()
                for token in METRIC_TOKENS
            )
            and pd.api.types.is_numeric_dtype(alpha[column])
            and pd.api.types.is_numeric_dtype(gcfl[column])
        )
    ]

    merged = alpha[[*keys, *numeric]].merge(
        gcfl[[*keys, *numeric]],
        on=keys,
        suffixes=("_alpha", "_gcfl"),
        validate="one_to_one",
    ).sort_values(keys)

    rows = []
    for column in numeric:
        delta = np.abs(
            merged[f"{column}_alpha"].to_numpy(float)
            - merged[f"{column}_gcfl"].to_numpy(float)
        )
        positions = np.flatnonzero(delta > 1e-12)

        if len(positions):
            first = merged.iloc[positions[0]]
            first_round = int(first["_round"])
            first_client = (
                int(first["_client"])
                if client_level
                else -1
            )
        else:
            first_round = -1
            first_client = -1

        rows.append({
            "column": column,
            "first_difference_round": first_round,
            "first_difference_client": first_client,
            "max_abs_difference": float(delta.max() if len(delta) else 0.0),
            "mean_abs_difference": float(delta.mean() if len(delta) else 0.0),
        })

    return pd.DataFrame(rows).sort_values(
        ["first_difference_round", "max_abs_difference"],
        ascending=[True, False],
    )


def main():
    args = parse_args()
    dataset = args.dataset.lower()
    output_dir = (
        args.result_root / "analysis_alpha0_gcfl_trajectory_v2"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    for seed in args.seeds:
        alpha_dir = args.result_root / (
            f"{args.alpha_prefix}_{dataset}_hytg_sp_gin_"
            f"{args.rounds}r_seed_{seed}"
        )
        gcfl_dir = args.result_root / (
            f"topo{args.clients}_{args.gcfl_prefix}_{dataset}_"
            f"gcfl_plus_{args.gcfl_rounds}r_seed_{seed}"
        )

        global_diff = compare(
            alpha_dir / "metrics.csv",
            gcfl_dir / "metrics.csv",
            args.rounds,
            client_level=False,
        )
        client_diff = compare(
            alpha_dir / "client_metrics.csv",
            gcfl_dir / "client_metrics.csv",
            args.rounds,
            client_level=True,
        )

        global_diff.to_csv(
            output_dir / f"seed{seed}_global_diff.csv",
            index=False,
        )
        client_diff.to_csv(
            output_dir / f"seed{seed}_client_diff.csv",
            index=False,
        )

        for level, frame in [
            ("global", global_diff),
            ("client", client_diff),
        ]:
            differing = frame[
                frame["first_difference_round"] >= 0
            ]
            if differing.empty:
                first_round = -1
                first_column = ""
            else:
                ordered = differing.sort_values(
                    ["first_difference_round", "max_abs_difference"],
                    ascending=[True, False],
                )
                first_round = int(
                    ordered.iloc[0]["first_difference_round"]
                )
                first_column = str(
                    ordered.iloc[0]["column"]
                )

            summaries.append({
                "seed": int(seed),
                "level": level,
                "first_difference_round": first_round,
                "first_difference_column": first_column,
                "max_abs_difference": float(
                    frame["max_abs_difference"].max()
                ),
            })

    summary = pd.DataFrame(summaries)
    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
    )
    print(summary.to_string(index=False))
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()
