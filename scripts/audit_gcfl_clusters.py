#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Audit GCFL+ cluster logs.

The script does not assume that the log must use:
    cluster_count
    num_clusters
    n_clusters

It inspects nested dictionaries and supports:
    - explicit cluster-count fields
    - list-of-clusters representations
    - client-to-cluster assignments
    - cluster dictionaries
    - split-event booleans or counters
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


RESULT_PATTERN = (
    "topo10_decisionv1_*_gcfl_plus_100r_seed_*/"
    "gcfl_clusters.jsonl"
)

CLIENTS = 10


EXPLICIT_COUNT_KEYS = {
    "cluster_count",
    "num_clusters",
    "n_clusters",
    "current_cluster_count",
    "current_num_clusters",
    "number_of_clusters",
}

CLUSTER_CONTAINER_KEYS = {
    "clusters",
    "cluster_list",
    "cluster_lists",
    "cluster_indices",
    "cluster_members",
    "cluster_groups",
    "groups",
    "partitions",
}

ASSIGNMENT_KEYS = {
    "cluster_assignments",
    "cluster_assignment",
    "cluster_labels",
    "client_cluster_ids",
    "client_clusters",
    "client_to_cluster",
    "cluster_map",
    "membership",
}

SPLIT_BOOL_KEYS = {
    "split_happened",
    "did_split",
    "split_triggered",
    "is_split",
    "performed_split",
}

SPLIT_COUNT_KEYS = {
    "split_count",
    "split_events",
    "num_split_events",
    "n_splits",
    "cumulative_splits",
}


def walk(
    obj: Any,
    prefix: str = "",
) -> Iterator[tuple[str, Any]]:
    """Recursively yield path/value pairs."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path, value
            yield from walk(value, path)

    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            path = f"{prefix}[{index}]"
            yield from walk(value, path)


def leaf_name(path: str) -> str:
    name = path.rsplit(".", 1)[-1]
    return name.split("[", 1)[0].lower()


def is_scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list, tuple, set))


def unique_scalar_count(values: list[Any]) -> int | None:
    if not values:
        return None

    if not all(is_scalar(value) for value in values):
        return None

    try:
        return len(set(values))
    except TypeError:
        return None


def infer_from_container(
    key: str,
    value: Any,
) -> tuple[int | None, str | None]:
    """
    Infer cluster count from a known cluster container.
    """

    key = key.lower()

    # Example:
    # clusters = [[0, 1, 2], [3, 4, 5]]
    if isinstance(value, list):
        if not value:
            return None, None

        if all(
            isinstance(item, (list, tuple, set, dict))
            for item in value
        ):
            return len(value), "list_of_clusters"

        # Assignment vector:
        # cluster_assignments = [0, 0, 1, 1, ...]
        if key in ASSIGNMENT_KEYS:
            count = unique_scalar_count(value)
            if count is not None:
                return count, "assignment_vector"

        # A flat list under "clusters" may mean that all listed
        # clients belong to one cluster.
        if (
            key in CLUSTER_CONTAINER_KEYS
            and len(value) == CLIENTS
            and all(is_scalar(item) for item in value)
        ):
            return 1, "single_flat_cluster"

    # Example:
    # clusters = {"0": [0,1,2], "1": [3,4]}
    if isinstance(value, dict):
        if not value:
            return None, None

        values = list(value.values())

        if all(
            isinstance(item, (list, tuple, set))
            for item in values
        ):
            return len(value), "cluster_dictionary"

        # Example:
        # client_to_cluster = {"0": 0, "1": 0, "2": 1}
        if key in ASSIGNMENT_KEYS:
            count = unique_scalar_count(values)
            if count is not None:
                return count, "assignment_dictionary"

    return None, None


def infer_cluster_count(
    record: dict[str, Any],
) -> tuple[int | None, str | None]:
    """
    Return:
        cluster_count, source_field
    """

    # 1. Explicit numeric fields.
    for path, value in walk(record):
        key = leaf_name(path)

        if (
            key in EXPLICIT_COUNT_KEYS
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            return int(value), path

    # 2. Cluster containers or assignment fields.
    for path, value in walk(record):
        key = leaf_name(path)

        if (
            key in CLUSTER_CONTAINER_KEYS
            or key in ASSIGNMENT_KEYS
        ):
            count, representation = infer_from_container(
                key,
                value,
            )

            if count is not None:
                return count, f"{path} ({representation})"

    return None, None


def infer_split_event(
    record: dict[str, Any],
) -> tuple[bool, list[str]]:
    split = False
    sources: list[str] = []

    for path, value in walk(record):
        key = leaf_name(path)

        if key in SPLIT_BOOL_KEYS:
            if bool(value):
                split = True
                sources.append(f"{path}={value}")

        elif key in SPLIT_COUNT_KEYS:
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            ):
                split = True
                sources.append(f"{path}={value}")

    return split, sources


def candidate_fields(
    record: dict[str, Any],
) -> list[tuple[str, str, str]]:
    """
    Show fields potentially related to clustering when automatic
    inference cannot resolve the schema.
    """
    results = []

    for path, value in walk(record):
 sources.append(f"{path}={value}")

        elif key in SPLIT_COUNT_KEYS:
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            ):
                split = True
                sources.append(f"{path}={value}")

    return split, sources


def candidate_fields(
    record: dict[str, Any],
) -> list[        lower = path.lower()

        if any(
            token in lower
            for token in (
                "cluster",
                "split",
                "group",
                "partition",
                "membership",
            )
        ):
            preview = repr(value)

            if len(preview) > 180:
                preview = preview[:177] + "..."

            results.append(
                (
                    path,
                    type(value).__name__,
                    preview,
                )
            )

    return results


def audit_file(path: Path) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    counts: list[int] = []
    sources: list[str] = []
    split_rounds: list[int] = []
    explicit_split_rounds: list[int] = []

    for index, record in enumerate(records):
        count, source = infer_cluster_count(record)

        if count is not None:
            counts.append(count)
            sources.append(source or "unknown")

            if count > 1:
                split_rounds.append(index)

        explicit_split, _ = infer_split_event(record)

        if explicit_split:
            explicit_split_rounds.append(index)

    resolved = bool(counts)

    result = {
        "file": str(path),
        "run": path.parent.name,
        "rows": len(records),
        "resolved": resolved,
        "first_clusters": counts[0] if counts else None,
        "last_clusters": counts[-1] if counts else None,
        "max_clusters": max(counts) if counts else None,
        "cluster_count_rows": len(counts),
        "first_multi_cluster_round": (
            min(split_rounds)
            if split_rounds
            else None
        ),
        "explicit_split_rounds": explicit_split_rounds,
        "split_happened": bool(
            split_rounds
            or explicit_split_rounds
        ),
        "sources": sorted(set(sources)),
    }

    if not resolved and records:
        result["candidate_fields_first"] = candidate_fields(
            records[0]
        )
        result["candidate_fields_last"] = candidate_fields(
            records[-1]
        )

    return result


def main() -> None:
    paths = sorted(
        Path("results").glob(
            RESULT_PATTERN
        )
    )

    print("files:", len(paths))

    if len(paths) != 9:
        print(
            "WARNING: expected 9 GCFL+ files "
            "(3 datasets × 3 seeds)."
        )

    unresolved = []

    for path in paths:
        result = audit_file(path)

        print("\n" + "=" * 110)
        print(result["run"])
        print("=" * 110)

        print("rows                       :", result["rows"])
        print("schema_resolved            :", result["resolved"])
        print("cluster_count_rows         :", result["cluster_count_rows"])
        print("first_clusters             :", result["first_clusters"])
        print("last_clusters              :", result["last_clusters"])
        print("max_clusters               :", result["max_clusters"])
        print(
            "first_multi_cluster_round  :",
            result["first_multi_cluster_round"],
        )
        print(
            "explicit_split_rounds      :",
            result["explicit_split_rounds"][:20],
        )
        print("split_happened             :", result["split_happened"])
        print("count_sources              :", result["sources"])

        if not result["resolved"]:
            unresolved.append(result["run"])

            print("\nCandidate fields in first record:")

            for field, value_type, preview in result.get(
                "candidate_fields_first",
                [],
            ):
                print(
                    f"  {field:<60} "
                    f"{value_type:<12} "
                    f"{preview}"
                )

            print("\nCandidate fields in last record:")

            for field, value_type, preview in result.get(
                "candidate_fields_last",
                [],
            ):
                print(
                    f"  {field:<60} "
                    f"{value_type:<12} "
                    f"{preview}"
                )

    print("\n" + "=" * 110)
    print("SUMMARY")
    print("=" * 110)
    print("total files :", len(paths))
    print("unresolved  :", len(unresolved))

    if unresolved:
        print("unresolved runs:")
        for run in unresolved:
            print("  -", run)


if __name__ == "__main__":
    main()
