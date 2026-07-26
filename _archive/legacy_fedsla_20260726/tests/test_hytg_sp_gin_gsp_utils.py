#!/usr/bin/env python3
from __future__ import annotations

import torch

from openfgl.flcore.hytg_sp_gin_gsp.gsp_utils import (
    graph_structure_statistics,
    instance_spectral_fingerprint,
)


def main() -> None:
    base = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    higher = [
        torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
        torch.tensor([[0.0, 1.0], [2.0, 0.0]]),
    ]
    size = torch.tensor([3.0, 4.0])
    degree = torch.tensor([2.0, 1.5])
    fingerprint = instance_spectral_fingerprint(
        base,
        higher,
        graph_size=size,
        mean_degree=degree,
    )
    assert fingerprint.shape == (2, 6), fingerprint.shape
    assert torch.isfinite(fingerprint).all()
    energy_sum = fingerprint[:, :2].sum(dim=1)
    assert torch.allclose(energy_sum, torch.ones_like(energy_sum))

    batch = torch.tensor([0, 0, 1, 1, 1])
    edge_index = torch.tensor(
        [[0, 1, 2, 3], [1, 0, 3, 4]]
    )
    nodes, mean_degree = graph_structure_statistics(
        batch,
        edge_index,
    )
    assert nodes.tolist() == [2.0, 3.0]
    assert torch.isfinite(mean_degree).all()
    print("PASS: GSP utility functions")


if __name__ == "__main__":
    main()
