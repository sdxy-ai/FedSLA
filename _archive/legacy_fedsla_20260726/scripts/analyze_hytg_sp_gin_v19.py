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
            "spectral_calibrations",
            [],
        ):
            coefficients = item.get(
                "coefficients",
                [],
            )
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
                "val_relative_gain": float(
                    item["val_relative_gain"]
                ),
                "gain_ema": float(
                    item["gain_ema"]
                ),
                "parameter_count": int(
                    item["parameter_count"]
                ),
                "parameter_norm": float(
                    item["parameter_norm"]
                ),
                "coefficient_norm": float(
                    np.linalg.norm(
                        np.asarray(
                            coefficients,
                            dtype=float,
                        )
                    )
                ),
                "coefficients": str(
                    [
                        round(float(value), 6)
                        for value in coefficients
                    ]
                ),
                "normalized_drift": float(
                    item["normalized_drift"]
                ),
            })

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise RuntimeError(
            "No spectral_calibrations found"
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
            val_gain_mean=(
                "val_relative_gain",
                "mean",
            ),
            val_gain_min=(
                "val_relative_gain",
                "min",
            ),
            gain_ema_last=(
                "gain_ema",
                "last",
            ),
            parameter_count=(
                "parameter_count",
                "max",
            ),
            parameter_norm_last=(
                "parameter_norm",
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
            val_gain_mean=(
                "val_relative_gain",
                "mean",
            ),
            gain_ema_mean=(
                "gain_ema",
                "mean",
            ),
        )
        .reset_index()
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

    print("\nLast-round coefficients:")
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
                "val_relative_gain",
                "gain_ema",
                "coefficients",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
