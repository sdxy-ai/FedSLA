#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch

from openfgl.flcore.hytg_sp_gin_psa.psa_utils import (
    normalized_order_energy,
    parse_layer_indices,
    total_variation_distance,
)


def main() -> None:
    assert parse_layer_indices("layer1", 2) == (0,)
    assert parse_layer_indices("layer2", 2) == (1,)
    assert parse_layer_indices("all", 2) == (0, 1)
    assert parse_layer_indices("all_readout", 2) == (0, 1)

    basis = [
        torch.ones(4, 3),
        torch.full((4, 3), 2.0),
        torch.full((4, 3), 3.0),
    ]
    energy = normalized_order_energy(basis)
    assert energy.shape == (3,)
    torch.testing.assert_close(
        energy.sum(),
        torch.tensor(1.0),
    )
    assert (
        total_variation_distance(
            energy,
            energy,
        )
        == 0.0
    )
    print("PASS: PSA utilities")


if __name__ == "__main__":
    main()
