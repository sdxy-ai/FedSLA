#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Audit formal GCFL+ clustering results.

Expected protocol:
    topology-skew
    10 clients
    100 rounds
    datasets: PROTEINS, NCI1, DD
    seeds: 0, 1, 2

Output:
    results/analysis_gcfl_cluster_audit.csv
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


RESULT_PATTERN = (
    "topo10_decisionv1_*_gcfl_plus_100r_seed_*/"
    "gcfl_clusters.jsonl"
)

EXPECTED_CLIENTS = set(range(10))
EXPECTED_ROUNDS = 100

RUN_PATTERN = re.compile(
    r"topo10_decisionv1_"
    r"(?P<dataset>proteins|nci1|dd)_"
    r"gcfl_plus_100r_seed_(?P<seed>\d+)$",
    re.IGNORECASE,
)


def load_records(path: Path) -> list[dict]:
    records = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = line.strip()

        if not line:
            continue

        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid JSON in {path}, line {line_number}: {exc}"
            ) from exc

    return records


def validate_partition(
    clusters: list[list[int]],
    *,
    run_name: str,
    round_id: int,
) -> None:
    flattened = [
        int(client)
        for cluster in clusters
        for client in cluster
    ]

    client_set = set(flattened)

    if client_set != EXPECTED_CLIENTS:
        raise RuntimeError(
            f"Invalid client coverage in {run_name}, round {round_id}.\n"
            f"Expected: {sorted(EXPECTED_CLIENTS)}\n"
            f"Found:    {sorted(client_set)}"
        )

    if len(flattened) != len(client_set):
        raise RuntimeError(
            f"Duplicated client membership in {run_name}, "
            f"round {round_id}: {flattened}"
        )

    if any(len(cluster) == 0 for cluster in clusters):
        raise RuntimeError(
            f"Empty cluster found in {run_name}, round {round_id}"
        )


def analyze_file(path: Path) -> tuple[dict, list[dict]]:
    run_name = path.parent.name
    match = RUN_PATTERN.fullmatch(run_name)

    if match is None:
        raise RuntimeError(
            f"Unexpected GCFL+ directory name: {run_name}"
        )

    dataset = match.group("dataset").upper()
    seed = int(match.group("seed"))

    records = load_records(path)

    if len(records) != EXPECTED_ROUNDS:
        raise RuntimeError(
            f"{run_name}: expected {EXPECTED_ROUNDS} records, "
            f"found {len(records)}"
        )

    cluster_counts: list[int] = []
    split_flag_rounds: list[int] = []
    should_split_rounds: list[int] = []
    multi_cluster_rounds: list[int] = []
    transitions: list[dict] = []

    eps1_values = set()
    eps2_values = set()
    seq_length_values = set()
    standardize_values = set()

    previous_count = None

    for expected_round, record in enumerate(records):
        round_id = int(record.get("round", expected_round))

        if round_id != expected_round:
            raise RuntimeError(
                f"{run_name}: expected round {expected_round}, "
                f"found {round_id}"
            )

        clusters = record.get("cluster_indices")

        if not isinstance(clusters, list) or not clusters:
            raise RuntimeError(
                f"{run_name}, round {round_id}: "
                "'cluster_indices' is missing or invalid"
            )

        validate_partition(
            clusters,
            run_name=run_name,
            round_id=round_id,
        )

        cluster_count = len(clusters)
        cluster_counts.append(cluster_count)

        if cluster_count > 1:
            multi_cluster_rounds.append(round_id)

        if bool(record.get("split_happened", False)):
            split_flag_rounds.append(round_id)

        cluster_stats = record.get("cluster_stats", [])

        if isinstance(cluster_stats, list):
            if any(
                bool(stat.get("should_split", False))
                for stat in cluster_stats
                if isinstance(stat, dict)
            ):
                should_split_rounds.append(round_id)

        if (
            previous_count is not None
            and cluster_count != previous_count
        ):
            transitions.append({
                "round": round_id,
                "from_clusters": previous_count,
                "to_clusters": cluster_count,
            })

        previous_count = cluster_count

        eps1_values.add(record.get("eps1"))
        eps2_values.add(record.get("eps2"))
        seq_length_values.add(record.get("seq_length"))
        standardize_values.add(record.get("standardize"))

    transition_text = "; ".join(
        (
            f"r{item['round']}:"
            f"{item['from_clusters']}->{item['to_clusters']}"
        )
        for item in transitions
    )

    final_clusters = records[-1]["cluster_indices"]
    final_sizes = sorted(
        [len(cluster) for cluster in final_clusters],
        reverse=True,
    )

    singleton_count = sum(
        size == 1 for size in final_sizes
    )

    summary = {
        "run": run_name,
        "dataset": dataset,
        "seed": seed,
        "rounds": len(records),
        "initial_clusters": cluster_counts[0],
        "final_clusters": cluster_counts[-1],
        "max_clusters": max(cluster_counts),
        "first_multi_cluster_round": (
            min(multi_cluster_rounds)
            if multi_cluster_rounds
            else None
        ),
        "first_split_flag_round": (
            min(split_flag_rounds)
            if split_flag_rounds
            else None
        ),
        "split_flag_round_count": len(split_flag_rounds),
        "first_should_split_round": (
            min(should_split_rounds)
            if should_split_rounds
            else None
        ),
        "cluster_count_change_events": len(transitions),
        "transitions": transition_text,
        "final_cluster_sizes": str(final_sizes),
        "final_singleton_clusters": singleton_count,
        "split_happened": (
            max(cluster_counts) > 1
            or bool(split_flag_rounds)
        ),
        "eps1": str(sorted(eps1_values, key=str)),
        "eps2": str(sorted(eps2_values, key=str)),
        "seq_length": str(
            sorted(seq_length_values, key=str)
        ),
        "standardize": str(
            sorted(standardize_values, key=str)
        ),
        "source_file": str(path.resolve()),
    }

    trajectory_rows = []

    for record, cluster_count in zip(
        records,
        cluster_counts,
    ):
        round_id = int(record["round"])
        clusters = record["cluster_indices"]

        trajectory_rows.append({
            "run": run_name,
            "dataset": dataset,
            "seed": seed,
            "round": round_id,
            "cluster_count": cluster_count,
            "split_happened": bool(
                record.get("split_happened", False)
            ),
            "should_split": any(
                bool(stat.get("should_split", False))
                for stat in record.get("cluster_stats", [])
                if isinstance(stat, dict)
            ),
            "cluster_sizes": str(
                sorted(
                    [len(cluster) for cluster in clusters],
                    reverse=True,
                )
            ),
        })

    return summary, trajectory_rows


def main() -> None:
    result_root = Path("results")

    paths = sorted(
        result_root.glob(RESULT_PATTERN)
    )

    print("GCFL+ log files found:", len(paths))

    if len(paths) != 9:
        raise RuntimeError(
            "Expected exactly 9 formal GCFL+ logs "
            "(3 datasets × 3 seeds), "
            f"but found {len(paths)}"
        )

    summaries = []
    trajectories = []

    for path in paths:
        summary, trajectory = analyze_file(path)
        summaries.append(summary)
        trajectories.extend(trajectory)

    summary_df = pd.DataFrame(summaries).sort_values(
        ["dataset", "seed"]
    )
    trajectory_df = pd.DataFrame(
        trajectories
    ).sort_values(
        ["dataset", "seed", "round"]
    )

    summary_path = (
        result_root
        / "analysis_gcfl_cluster_audit.csv"
    )
    trajectory_path = (
        result_root
        / "analysis_gcfl_cluster_trajectory.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )
    trajectory_df.to_csv(
        trajectory_path,
        index=False,
    )

    print("\n" + "=" * 130)
    print("GCFL+ CLUSTER AUDIT")
    print("=" * 130)

    display_columns = [
        "dataset",
        "seed",
        "initial_clusters",
        "final_clusters",
        "max_clusters",
        "first_multi_cluster_round",
        "first_split_flag_round",
        "cluster_count_change_events",
        "final_singleton_clusters",
        "split_happened",
        "transitions",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False
        )
    )

    print("\n" + "=" * 130)
    print("DATASET SUMMARY")
    print("=" * 130)

    dataset_summary = (
        summary_df.groupby("dataset")
        .agg(
            runs=("seed", "count"),
            split_runs=(
                "split_happened",
                "sum",
            ),
            final_clusters_mean=(
                "final_clusters",
                "mean",
            ),
            final_clusters_std=(
                "final_clusters",
                "std",
            ),
            max_clusters_mean=(
                "max_clusters",
                "mean",
            ),
            first_split_round_mean=(
                "first_multi_cluster_round",
                "mean",
            ),
            final_singletons_mean=(
                "final_singleton_clusters",
                "mean",
            ),
        )
        .reset_index()
    )

    print(
        dataset_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print("\nSaved:")
    print(" ", summary_path)
    print(" ", trajectory_path)


if __name__ == "__main__":
    main()
