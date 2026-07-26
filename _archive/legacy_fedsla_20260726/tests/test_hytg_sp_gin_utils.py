#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from openfgl.flcore.hytg_sp_gin.utils import (
    constrained_spectral_split,
    update_dispersion,
    vector_dtw_distance,
)


def main() -> int:
    first = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ]
    )
    assert vector_dtw_distance(
        first,
        first.clone(),
        standardize=False,
    ) == 0.0

    size = 10
    distances = np.full(
        (size, size),
        4.0,
        dtype=np.float64,
    )
    np.fill_diagonal(distances, 0.0)
    for group in [range(4), range(4, 10)]:
        for i in group:
            for j in group:
                if i != j:
                    distances[i, j] = 0.1

    split = constrained_spectral_split(
        list(range(size)),
        distances,
        min_cluster_size=2,
    )
    assert split is not None
    assert min(len(split[0]), len(split[1])) >= 2
    assert sorted(split[0] + split[1]) == list(range(size))

    aligned = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([2.0, 0.0]),
    ]
    opposed = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([-1.0, 0.0]),
    ]
    assert update_dispersion(
        aligned,
        [1, 1],
    ) < update_dispersion(
        opposed,
        [1, 1],
    )

    print(
        "ALL HYTG-SP-GIN UTILITY TESTS PASSED"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
