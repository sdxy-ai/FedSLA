#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openfgl.flcore.fedsla_hytg.utils import (  # noqa: E402
    split_cluster_min_cut,
)


def two_group_distances() -> np.ndarray:
    size = 10
    distances = np.full(
        (size, size),
        4.0,
        dtype=np.float64,
    )
    np.fill_diagonal(distances, 0.0)

    first = range(0, 4)
    second = range(4, 10)
    for group in [first, second]:
        for i in group:
            for j in group:
                if i != j:
                    distances[i, j] = (
                        0.15
                        + 0.01 * abs(i - j)
                    )
    return distances


def near_singleton_trap() -> np.ndarray:
    size = 10
    distances = np.full(
        (size, size),
        1.0,
        dtype=np.float64,
    )
    np.fill_diagonal(distances, 0.0)

    for i in range(1, size):
        for j in range(1, size):
            if i != j:
                distances[i, j] = (
                    0.20
                    + 0.005 * abs(i - j)
                )

    distances[0, 1] = distances[1, 0] = 0.45
    distances[0, 2] = distances[2, 0] = 0.48
    return distances


def validate(
    client_ids,
    split,
    minimum,
):
    assert split is not None
    first, second = split
    assert len(first) >= minimum
    assert len(second) >= minimum
    assert sorted(first + second) == sorted(client_ids)
    assert not set(first) & set(second)


def main() -> int:
    ids = list(range(10))

    split = split_cluster_min_cut(
        ids,
        two_group_distances(),
        min_cluster_size=2,
    )
    validate(ids, split, 2)
    groups = {
        frozenset(split[0]),
        frozenset(split[1]),
    }
    expected = {
        frozenset(range(0, 4)),
        frozenset(range(4, 10)),
    }
    assert groups == expected, (
        f"Expected 4/6 planted groups, got {split}"
    )
    print(
        "PASS 1/2: recovered planted 4-vs-6 groups"
    )

    trap_split = split_cluster_min_cut(
        ids,
        near_singleton_trap(),
        min_cluster_size=2,
    )
    validate(ids, trap_split, 2)
    assert min(
        len(trap_split[0]),
        len(trap_split[1]),
    ) >= 2
    print(
        "PASS 2/2: singleton trap obeyed "
        "min_cluster_size"
    )

    print(
        "ALL HYTG CONSTRAINED-SPLIT TESTS PASSED"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())