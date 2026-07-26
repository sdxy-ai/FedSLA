#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze client-level utility gates "
            "for FedSLA-HyTG."
        )
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    source = (
        args.result_dir
        / "hytg_clusters.jsonl"
    )
    if not source.is_file():
        raise SystemExit(
            f"Missing log: {source}"
        )

    rounds = []
    clients = []

    for line in source.read_text(
        encoding="utf-8",
    ).splitlines():
        if not line.strip():
            continue

        record = json.loads(line)
        summary = record.get(
            "summary",
            {},
        )
        round_index = int(
            record["round"]
        )

        rounds.append(
            {
                "round": round_index,
                "cluster_count": int(
                    summary.get(
                        "hytg_cluster_count",
                        1,
                    )
                ),
                "utility_eligible_ratio": float(
                    summary.get(
                        "hytg_utility_eligible_ratio",
                        0.0,
                    )
                ),
                "utility_gate_mean": float(
                    summary.get(
                        "hytg_utility_gate_mean",
                        0.0,
                    )
                ),
                "utility_gate_min": float(
                    summary.get(
                        "hytg_utility_gate_min",
                        0.0,
                    )
                ),
                "utility_gate_max": float(
                    summary.get(
                        "hytg_utility_gate_max",
                        0.0,
                    )
                ),
                "utility_active_ratio": float(
                    summary.get(
                        "hytg_utility_active_ratio",
                        0.0,
                    )
                ),
                "utility_gain_mean": float(
                    summary.get(
                        "hytg_utility_gain_mean",
                        0.0,
                    )
                ),
                "utility_positive_ratio": float(
                    summary.get(
                        "hytg_utility_positive_ratio",
                        0.0,
                    )
                ),
                "global_score_mean": float(
                    summary.get(
                        "hytg_utility_global_score_mean",
                        0.0,
                    )
                ),
                "cluster_score_mean": float(
                    summary.get(
                        "hytg_utility_cluster_score_mean",
                        0.0,
                    )
                ),
                "selected_score_mean": float(
                    summary.get(
                        "hytg_utility_selected_score_mean",
                        0.0,
                    )
                ),
                "global_loss_mean": float(
                    summary.get(
                        "hytg_utility_global_loss_mean",
                        0.0,
                    )
                ),
                "cluster_loss_mean": float(
                    summary.get(
                        "hytg_utility_cluster_loss_mean",
                        0.0,
                    )
                ),
                "selected_loss_mean": float(
                    summary.get(
                        "hytg_utility_selected_loss_mean",
                        0.0,
                    )
                ),
                "loss_gain_mean": float(
                    summary.get(
                        "hytg_utility_loss_gain_mean",
                        0.0,
                    )
                ),
                "candidate_distance_mean": float(
                    summary.get(
                        "hytg_candidate_state_distance_mean",
                        0.0,
                    )
                ),
                "candidate_distance_max": float(
                    summary.get(
                        "hytg_candidate_state_distance_max",
                        0.0,
                    )
                ),
            }
        )

        for item in record.get(
            "utility_by_client",
            [],
        ):
            clients.append(
                {
                    "round": round_index,
                    "client_id": int(
                        item["client_id"]
                    ),
                    "eligible": float(
                        item.get(
                            "eligible",
                            0.0,
                        )
                    ),
                    "gate": float(
                        item.get(
                            "gate",
                            0.0,
                        )
                    ),
                    "raw_gate": float(
                        item.get(
                            "raw_gate",
                            0.0,
                        )
                    ),
                    "gain": float(
                        item.get(
                            "gain",
                            0.0,
                        )
                    ),
                    "global_score": float(
                        item.get(
                            "global_score",
                            float("nan"),
                        )
                    ),
                    "cluster_score": float(
                        item.get(
                            "cluster_score",
                            float("nan"),
                        )
                    ),
                    "selected_score": float(
                        item.get(
                            "selected_score",
                            0.0,
                        )
                    ),
                    "global_loss": float(
                        item.get(
                            "global_loss",
                            0.0,
                        )
                    ),
                    "cluster_loss": float(
                        item.get(
                            "cluster_loss",
                            0.0,
                        )
                    ),
                    "selected_loss": float(
                        item.get(
                            "selected_loss",
                            0.0,
                        )
                    ),
                    "loss_gain": float(
                        item.get(
                            "loss_gain",
                            0.0,
                        )
                    ),
                }
            )

    round_frame = pd.DataFrame(
        rounds
    )
    client_frame = pd.DataFrame(
        clients
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    round_frame.to_csv(
        args.output_dir
        / "hytg_utility_rounds.csv",
        index=False,
    )
    client_frame.to_csv(
        args.output_dir
        / "hytg_utility_clients.csv",
        index=False,
    )

    print("=" * 132)
    print("FedSLA-HyTG utility trajectory")
    print("=" * 132)
    print(
        round_frame.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    if not client_frame.empty:
        eligible = client_frame[
            client_frame["eligible"] > 0.5
        ]
        print("\nUtility-eligible client rounds:")
        if eligible.empty:
            print("none")
        else:
            print(
                eligible.groupby(
                    "client_id"
                ).agg(
                    active_ratio=(
                        "gate",
                        lambda values: (
                            values > 1e-12
                        ).mean(),
                    ),
                    mean_gate=(
                        "gate",
                        "mean",
                    ),
                    mean_gain=(
                        "gain",
                        "mean",
                    ),
                    max_gain=(
                        "gain",
                        "max",
                    ),
                    mean_loss_gain=(
                        "loss_gain",
                        "mean",
                    ),
                    max_loss_gain=(
                        "loss_gain",
                        "max",
                    ),
                ).reset_index().to_string(
                    index=False,
                    float_format=lambda value: (
                        f"{value:.6f}"
                    ),
                )
            )

    print(f"\nSaved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())