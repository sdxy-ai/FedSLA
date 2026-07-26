
#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openfgl.flcore.fedsla_hytg.client import (  # noqa: E402
    FedSLAHyTGClient,
)
from openfgl.flcore.fedsla_hytg.server import (  # noqa: E402
    FedSLAHyTGServer,
)
from openfgl.flcore.fedsla_hytg.utils import (  # noqa: E402
    pairwise_dtw,
    split_cluster_min_cut,
    update_dispersion,
    vector_dtw_distance,
    weighted_average_states,
)


def test_weighted_average():
    first = {
        "w": torch.tensor([1.0, 3.0]),
        "counter": torch.tensor(1),
    }
    second = {
        "w": torch.tensor([5.0, 7.0]),
        "counter": torch.tensor(2),
    }
    averaged = weighted_average_states(
        [first, second],
        [1, 3],
        mode="sample",
    )
    expected = torch.tensor([4.0, 6.0])
    assert torch.allclose(
        averaged["w"],
        expected,
        atol=1e-8,
    )
    assert int(averaged["counter"].item()) == 1


def test_dtw_and_cut():
    histories = {
        0: [
            torch.tensor([0.01, 0.80, 0.10]),
            torch.tensor([0.02, 0.78, 0.12]),
            torch.tensor([0.03, 0.76, 0.14]),
        ],
        1: [
            torch.tensor([0.02, 0.79, 0.11]),
            torch.tensor([0.03, 0.77, 0.13]),
            torch.tensor([0.04, 0.75, 0.15]),
        ],
        2: [
            torch.tensor([0.20, 0.10, 0.75]),
            torch.tensor([0.22, 0.12, 0.73]),
            torch.tensor([0.24, 0.14, 0.71]),
        ],
        3: [
            torch.tensor([0.21, 0.11, 0.74]),
            torch.tensor([0.23, 0.13, 0.72]),
            torch.tensor([0.25, 0.15, 0.70]),
        ],
    }
    distances = pairwise_dtw(
        [0, 1, 2, 3],
        histories,
        sequence_length=3,
        standardize=False,
    )
    assert distances.shape == (4, 4)
    assert distances[0, 1] < distances[0, 2]
    assert distances[2, 3] < distances[1, 3]

    split = split_cluster_min_cut(
        [0, 1, 2, 3],
        distances,
        min_cluster_size=2,
    )
    assert split is not None
    groups = {
        frozenset(split[0]),
        frozenset(split[1]),
    }
    assert groups == {
        frozenset({0, 1}),
        frozenset({2, 3}),
    }


def test_dispersion():
    aligned = update_dispersion(
        [
            torch.tensor([1.0, 0.0]),
            torch.tensor([0.9, 0.0]),
        ],
        [10, 10],
    )
    opposed = update_dispersion(
        [
            torch.tensor([1.0, 0.0]),
            torch.tensor([-1.0, 0.0]),
        ],
        [10, 10],
    )
    assert aligned < 0.1
    assert opposed > 0.9


def main() -> int:
    test_weighted_average()
    print("PASS 1/3: weighted cluster aggregation")

    test_dtw_and_cut()
    print("PASS 2/3: temporal spectral DTW and min-cut")

    test_dispersion()
    print("PASS 3/3: update-dispersion trigger")

    assert FedSLAHyTGClient is not None
    assert FedSLAHyTGServer is not None
    print("ALL FedSLA-HyTG-v1 UNIT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
