#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect HyTG-SP-GIN probe dynamics, "
            "split events, and cluster trajectory."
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
            f"Missing file: {source}"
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
        clusters = record.get(
            "cluster_indices",
            [],
        )
        events = record.get(
            "split_events",
            [],
        )
        rejected = record.get(
            "rejected_splits",
            [],
        )

        rounds.append(
            {
                "round": round_index,
                "cluster_count": len(clusters),
                "cluster_sizes": "-".join(
                    str(len(cluster))
                    for cluster in clusters
                ),
                "split_count": len(events),
                "rejected_split_count": len(rejected),
                "accepted_gain": (
                    float(events[0]["split_gain"])
                    if events
                    else 0.0
                ),
                "dispersion_mean": float(
                    summary.get(
                        "hytg_dispersion_mean",
                        0.0,
                    )
                ),
                "signature_dim": int(
                    summary.get(
                        "hytg_signature_dim",
                        0,
                    )
                ),
                "signature_norm_mean": float(
                    summary.get(
                        "hytg_signature_norm_mean",
                        0.0,
                    )
                ),
                "signature_norm_max": float(
                    summary.get(
                        "hytg_signature_norm_max",
                        0.0,
                    )
                ),
                "entropy_before_mean": float(
                    summary.get(
                        "sp_entropy_before_mean",
                        0.0,
                    )
                ),
                "entropy_after_mean": float(
                    summary.get(
                        "sp_entropy_after_mean",
                        0.0,
                    )
                ),
                "entropy_delta_mean": float(
                    summary.get(
                        "sp_entropy_delta_mean",
                        0.0,
                    )
                ),
            }
        )

        for item in record.get(
            "client_probe_diagnostics",
            [],
        ):
            clients.append(
                {
                    "round": round_index,
                    "client_id": int(
                        item["client_id"]
                    ),
                    "signature_norm": float(
                        item.get(
                            "signature_norm",
                            0.0,
                        )
                    ),
                    "entropy_before": float(
                        item.get(
                            "entropy_before",
                            0.0,
                        )
                    ),
                    "entropy_after": float(
                        item.get(
                            "entropy_after",
                            0.0,
                        )
                    ),
                    "entropy_delta": float(
                        item.get(
                            "entropy_after",
                            0.0,
                        )
                        - item.get(
                            "entropy_before",
                            0.0,
                        )
                    ),
                    "graph_count": int(
                        item.get(
                            "graph_count",
                            0,
                        )
                    ),
                }
            )

    round_frame = pd.DataFrame(rounds)
    client_frame = pd.DataFrame(clients)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    round_frame.to_csv(
        args.output_dir
        / "hytg_sp_probe_rounds.csv",
        index=False,
    )
    client_frame.to_csv(
        args.output_dir
        / "hytg_sp_probe_clients.csv",
        index=False,
    )

    print("=" * 132)
    print("HyTG-SP-GIN probe trajectory")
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
        print("\nClient-level probe summary:")
        print(
            client_frame.groupby(
                "client_id"
            ).agg(
                signature_norm_mean=(
                    "signature_norm",
                    "mean",
                ),
                signature_norm_max=(
                    "signature_norm",
                    "max",
                ),
                entropy_delta_mean=(
                    "entropy_delta",
                    "mean",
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
