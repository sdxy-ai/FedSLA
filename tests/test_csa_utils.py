#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch

from openfgl.flcore.hytg_sp_gin_csa.utils import (
    response_to_low_rank_factors,
    standardized_distances,
)


def main() -> None:
    torch.manual_seed(7)
    latent = torch.randn(4, 8) * 0.1
    response = torch.tanh(latent)
    order, channel = response_to_low_rank_factors(
        response,
        rank=4,
    )
    reconstructed = torch.tanh(order @ channel)
    torch.testing.assert_close(
        reconstructed,
        response,
        rtol=1e-4,
        atol=1e-5,
    )

    target = torch.tensor([2.1, 2.2])
    sources = [
        torch.tensor([0.0, 0.0]),
        torch.tensor([2.0, 2.0]),
        torch.tensor([5.0, 5.0]),
    ]
    distances = standardized_distances(
        target,
        sources,
    )
    assert int(torch.argmin(distances)) == 1
    print("PASS: CSA utilities")


if __name__ == "__main__":
    main()
