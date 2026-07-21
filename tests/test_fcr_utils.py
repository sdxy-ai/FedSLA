#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch

from openfgl.flcore.hytg_sp_gin_fca.utils import (
    normalized_graph_order_energy,
)
from openfgl.flcore.hytg_sp_gin_fcr.utils import (
    map_agreement_to_share,
    pairwise_order_agreement,
)


def main() -> None:
    basis = [
        torch.tensor([[1.0], [2.0], [3.0]]),
        torch.tensor([[2.0], [1.0], [1.0]]),
    ]
    batch = torch.tensor([0, 0, 1], dtype=torch.long)
    energy = normalized_graph_order_energy(basis, batch)
    assert energy.shape == (2, 2)
    torch.testing.assert_close(
        energy.sum(dim=1), torch.ones(2),
    )

    updates = [
        torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        torch.tensor([[1.0, 0.0], [-1.0, 0.0]]),
        torch.tensor([[1.0, 0.0], [-1.0, 0.0]]),
    ]
    agreement, negative, _ = pairwise_order_agreement(updates)
    assert agreement[0] > 0.99
    assert negative[0] == 0.0
    assert agreement[1] < 0.0
    assert negative[1] > 0.0
    share = map_agreement_to_share(
        agreement,
        threshold=0.1,
        temperature=0.15,
        floor=0.05,
    )
    assert share[0] > share[1]
    print("PASS: FCA/FCR utilities")


if __name__ == "__main__":
    main()
