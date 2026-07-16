#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        required=True,
        type=Path,
    )
    args = parser.parse_args()

    path = args.result_dir / "hytg_clusters.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    rows = []
    for record in records:
        for item in record.get("adapter_gates", []):
            rows.append({
                "round": int(record["round"]),
                "client_id": int(item["client_id"]),
                "applied_gate": float(
                    item["applied_gate"]
                ),
                "next_gate": float(item["next_gate"]),
                "spectral_distance": float(
                    item["spectral_distance"]
                ),
                "normalized_drift": float(
                    item["normalized_drift"]
                ),
                "adapter_parameter_count": int(
                    item["adapter_parameter_count"]
                ),
                "adapter_parameter_norm": float(
                    item["adapter_parameter_norm"]
                ),
            })

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No adapter diagnostics found")

    print("=" * 110)
    print("Per-round gate trajectory")
    print("=" * 110)
    trajectory = (
        frame.groupby("round")
        .agg(
            gate_mean=("applied_gate", "mean"),
            gate_max=("applied_gate", "max"),
            next_gate_mean=("next_gate", "mean"),
            next_gate_max=("next_gate", "max"),
            drift_mean=("normalized_drift", "mean"),
            adapter_norm_mean=(
                "adapter_parameter_norm",
                "mean",
            ),
        )
        .reset_index()
    )
    print(trajectory.to_string(index=False))

    print("\n" + "=" * 110)
    print("Per-client summary")
    print("=" * 110)
    client = (
        frame.groupby("client_id")
        .agg(
            gate_mean=("applied_gate", "mean"),
            gate_max=("applied_gate", "max"),
            positive_rate=(
                "applied_gate",
                lambda values: float(
                    np.mean(np.asarray(values) > 0.0)
                ),
            ),
            normalized_drift_mean=(
                "normalized_drift",
                "mean",
            ),
            adapter_norm_final=(
                "adapter_parameter_norm",
                "last",
            ),
            adapter_params=(
                "adapter_parameter_count",
                "last",
            ),
        )
        .reset_index()
    )
    print(client.to_string(index=False))

    output = args.result_dir / "adapter_gate_diagnostics.csv"
    frame.to_csv(output, index=False)
    print(f"\nSaved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
