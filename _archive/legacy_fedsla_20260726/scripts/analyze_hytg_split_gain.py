#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def client_text(values) -> str:
    return "-".join(
        str(value)
        for value in values
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze accepted and rejected HyTG "
            "split candidates."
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

    accepted = []
    rejected = []
    trajectory = []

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

        trajectory.append(
            {
                "round": round_index,
                "cluster_count": int(
                    summary.get(
                        "hytg_cluster_count",
                        len(
                            record.get(
                                "cluster_indices",
                                [],
                            )
                        ),
                    )
                ),
                "candidate_count": int(
                    summary.get(
                        "hytg_split_candidate_count",
                        0,
                    )
                ),
                "rejected_count": int(
                    summary.get(
                        "hytg_split_rejected_count",
                        0,
                    )
                ),
                "accepted_gain_mean": float(
                    summary.get(
                        "hytg_split_gain_mean",
                        0.0,
                    )
                ),
                "required_gain": float(
                    summary.get(
                        "hytg_split_gain_min_required",
                        0.0,
                    )
                ),
            }
        )

        event_groups = [
            (
                "accepted",
                record.get(
                    "split_events",
                    [],
                ),
                accepted,
            ),
            (
                "rejected",
                record.get(
                    "rejected_splits",
                    [],
                ),
                rejected,
            ),
        ]

        for status, events, target in event_groups:
            for event in events:
                child = event.get(
                    "child_dispersions",
                    [
                        float("nan"),
                        float("nan"),
                    ],
                )
                target.append(
                    {
                        "status": status,
                        "round": round_index,
                        "parent": client_text(
                            event["parent"]
                        ),
                        "first": client_text(
                            event["first"]
                        ),
                        "second": client_text(
                            event["second"]
                        ),
                        "parent_dispersion": float(
                            event.get(
                                "dispersion",
                                float("nan"),
                            )
                        ),
                        "first_dispersion": float(
                            child[0]
                        ),
                        "second_dispersion": float(
                            child[1]
                        ),
                        "weighted_child_dispersion": float(
                            event.get(
                                "weighted_child_dispersion",
                                float("nan"),
                            )
                        ),
                        "split_gain": float(
                            event.get(
                                "split_gain",
                                float("nan"),
                            )
                        ),
                        "required_gain": float(
                            event.get(
                                "required_gain",
                                float("nan"),
                            )
                        ),
                    }
                )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trajectory_frame = pd.DataFrame(
        trajectory
    )
    accepted_frame = pd.DataFrame(
        accepted
    )
    rejected_frame = pd.DataFrame(
        rejected
    )

    trajectory_frame.to_csv(
        args.output_dir
        / "hytg_split_gain_trajectory.csv",
        index=False,
    )
    accepted_frame.to_csv(
        args.output_dir
        / "hytg_accepted_splits.csv",
        index=False,
    )
    rejected_frame.to_csv(
        args.output_dir
        / "hytg_rejected_splits.csv",
        index=False,
    )

    print("=" * 108)
    print("HyTG split-gain trajectory")
    print("=" * 108)
    print(
        trajectory_frame.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    print("\n[accepted splits]")
    if accepted_frame.empty:
        print("none")
    else:
        print(
            accepted_frame.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

    print("\n[rejected splits]")
    if rejected_frame.empty:
        print("none")
    else:
        print(
            rejected_frame.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

    print(
        f"\nSaved: {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())