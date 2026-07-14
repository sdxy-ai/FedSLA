#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze FedSLA-HyTG cluster evolution and "
            "private-adapter activation."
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
            f"Missing cluster log: {source}"
        )

    rows = []
    split_rows = []

    with source.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            clusters = record.get(
                "cluster_indices",
                [],
            )
            summary = record.get(
                "summary",
                {},
            )
            sizes = sorted(
                [
                    len(cluster)
                    for cluster in clusters
                ],
                reverse=True,
            )
            row = {
                "round": int(record["round"]),
                "cluster_count": len(clusters),
                "cluster_sizes": "-".join(
                    str(value)
                    for value in sizes
                ),
                "split_count": len(
                    record.get(
                        "split_events",
                        [],
                    )
                ),
                "dispersion_mean": float(
                    summary.get(
                        "hytg_dispersion_mean",
                        0.0,
                    )
                ),
                "dispersion_max": float(
                    summary.get(
                        "hytg_dispersion_max",
                        0.0,
                    )
                ),
                "update_norm_mean": float(
                    summary.get(
                        "hytg_update_norm_mean",
                        0.0,
                    )
                ),
                "adapter_scale_mean": float(
                    summary.get(
                        "hytg_adapter_scale_mean",
                        0.0,
                    )
                ),
                "adapter_active_ratio": float(
                    summary.get(
                        "hytg_adapter_active_ratio",
                        0.0,
                    )
                ),
                "adapter_eligible_ratio": float(
                    summary.get(
                        "hytg_adapter_eligible_ratio",
                        0.0,
                    )
                ),
                "signature_dim": int(
                    summary.get(
                        "hytg_signature_dim",
                        0,
                    )
                ),
            }
            rows.append(row)

            for event in record.get(
                "split_events",
                [],
            ):
                split_rows.append(
                    {
                        "round": int(
                            record["round"]
                        ),
                        "parent": "-".join(
                            map(
                                str,
                                event["parent"],
                            )
                        ),
                        "first": "-".join(
                            map(
                                str,
                                event["first"],
                            )
                        ),
                        "second": "-".join(
                            map(
                                str,
                                event["second"],
                            )
                        ),
                        "dispersion": float(
                            event["dispersion"]
                        ),
                    }
                )

    if not rows:
        raise SystemExit(
            f"No records in {source}"
        )

    frame = pd.DataFrame(rows)
    splits = pd.DataFrame(split_rows)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    frame.to_csv(
        args.output_dir
        / "hytg_cluster_trajectory.csv",
        index=False,
    )
    splits.to_csv(
        args.output_dir
        / "hytg_split_events.csv",
        index=False,
    )

    last = frame.iloc[-1]
    first_split = (
        int(splits["round"].min())
        if not splits.empty
        else None
    )
    last_window = frame.iloc[
        -min(10, len(frame)):
    ]

    report = {
        "rounds": int(len(frame)),
        "final_cluster_count": int(
            last["cluster_count"]
        ),
        "final_cluster_sizes": str(
            last["cluster_sizes"]
        ),
        "first_split_round": first_split,
        "total_split_events": int(
            len(splits)
        ),
        "last10_dispersion_mean": float(
            last_window[
                "dispersion_mean"
            ].mean()
        ),
        "last10_adapter_scale_mean": float(
            last_window[
                "adapter_scale_mean"
            ].mean()
        ),
        "last10_adapter_active_ratio": float(
            last_window[
                "adapter_active_ratio"
            ].mean()
        ),
        "last10_adapter_eligible_ratio": float(
            last_window[
                "adapter_eligible_ratio"
            ].mean()
        ),
    }
    (
        args.output_dir
        / "hytg_cluster_summary.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 84)
    print("FedSLA-HyTG cluster trajectory")
    print("=" * 84)
    print(
        frame.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )
    print("-" * 84)
    print(
        f"Final clusters : "
        f"{report['final_cluster_count']}"
    )
    print(
        f"Final sizes    : "
        f"{report['final_cluster_sizes']}"
    )
    print(
        f"First split    : "
        f"{report['first_split_round']}"
    )
    print(
        f"Split events   : "
        f"{report['total_split_events']}"
    )
    print(
        "Last-10 adapter eligible ratio: "
        f"{report['last10_adapter_eligible_ratio']:.6f}"
    )
    print(
        "Last-10 adapter active ratio  : "
        f"{report['last10_adapter_active_ratio']:.6f}"
    )
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())