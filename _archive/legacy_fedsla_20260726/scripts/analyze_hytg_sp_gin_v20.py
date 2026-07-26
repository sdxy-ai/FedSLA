from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    path = (
        args.result_dir
        / "hytg_clusters.jsonl"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    rows = []

    for record in records:
        round_id = int(record["round"])

        for item in record.get(
            "spectral_readouts",
            [],
        ):
            rows.append({
                "round": round_id,
                "client_id": int(
                    item["client_id"]
                ),
                "gamma_cap": float(
                    item["gamma_cap"]
                ),
                "selected_gamma": float(
                    item["selected_gamma"]
                ),
                "accepted": int(
                    item["accepted"]
                ),
                "accept_reason": str(
                    item["accept_reason"]
                ),
                "val_macro_f1_gain": float(
                    item[
                        "val_macro_f1_gain"
                    ]
                ),
                "val_loss_gain": float(
                    item[
                        "val_loss_relative_gain"
                    ]
                ),
                "f1_gain_ema": float(
                    item["f1_gain_ema"]
                ),
                "loss_gain_ema": float(
                    item["loss_gain_ema"]
                ),
                "parameter_count": int(
                    item["parameter_count"]
                ),
                "parameter_norm": float(
                    item["parameter_norm"]
                ),
                "response_norm": float(
                    item["response_norm"]
                ),
                "order_response_norms": str(
                    [
                        round(float(value), 6)
                        for value in item.get(
                            "order_response_norms",
                            [],
                        )
                    ]
                ),
                "normalized_drift": float(
                    item["normalized_drift"]
                ),
            })

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise RuntimeError(
            "No spectral_readouts found"
        )

    client_summary = (
        frame.groupby("client_id")
        .agg(
            acceptance_rate=(
                "accepted",
                "mean",
            ),
            gamma_cap_mean=(
                "gamma_cap",
                "mean",
            ),
            selected_gamma_mean=(
                "selected_gamma",
                "mean",
            ),
            selected_gamma_max=(
                "selected_gamma",
                "max",
            ),
            val_macro_f1_gain_mean=(
                "val_macro_f1_gain",
                "mean",
            ),
            val_macro_f1_gain_min=(
                "val_macro_f1_gain",
                "min",
            ),
            val_loss_gain_mean=(
                "val_loss_gain",
                "mean",
            ),
            f1_gain_ema_last=(
                "f1_gain_ema",
                "last",
            ),
            loss_gain_ema_last=(
                "loss_gain_ema",
                "last",
            ),
            parameter_count=(
                "parameter_count",
                "max",
            ),
            response_norm_last=(
                "response_norm",
                "last",
            ),
            normalized_drift_mean=(
                "normalized_drift",
                "mean",
            ),
        )
        .reset_index()
    )

    round_summary = (
        frame.groupby("round")
        .agg(
            acceptance_rate=(
                "accepted",
                "mean",
            ),
            gamma_cap_mean=(
                "gamma_cap",
                "mean",
            ),
            selected_gamma_mean=(
                "selected_gamma",
                "mean",
            ),
            val_macro_f1_gain_mean=(
                "val_macro_f1_gain",
                "mean",
            ),
            val_loss_gain_mean=(
                "val_loss_gain",
                "mean",
            ),
            response_norm_mean=(
                "response_norm",
                "mean",
            ),
        )
        .reset_index()
    )

    reason_summary = (
        frame.groupby("accept_reason")
        .size()
        .rename("count")
        .reset_index()
        .sort_values(
            "count",
            ascending=False,
        )
    )

    print("Per-client summary:")
    print(
        client_summary.to_string(
            index=False
        )
    )

    print("\nPer-round summary:")
    print(
        round_summary.to_string(
            index=False
        )
    )

    print("\nDecision reasons:")
    print(
        reason_summary.to_string(
            index=False
        )
    )

    print("\nLast-round order response norms:")
    last_round = int(
        frame["round"].max()
    )
    print(
        frame[
            frame["round"] == last_round
        ][
            [
                "client_id",
                "selected_gamma",
                "accepted",
                "accept_reason",
                "val_macro_f1_gain",
                "val_loss_gain",
                "response_norm",
                "order_response_norms",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
