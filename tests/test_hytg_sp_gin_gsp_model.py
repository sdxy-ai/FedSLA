#!/usr/bin/env python3
from __future__ import annotations

import torch

from openfgl.flcore.hytg_sp_gin_gsp.model import (
    GraphConditionedSpectralReadout,
)


def main() -> None:
    module = GraphConditionedSpectralReadout(
        hidden_dim=8,
        order_count=5,
        rank=2,
        num_experts=3,
        expert_rank=1,
        router_hidden_dim=6,
        expert_strength=0.25,
    )
    base = torch.randn(4, 8)
    higher = [torch.randn(4, 8) for _ in range(4)]

    parent_response = module.response_matrix().detach().clone()
    output = module(
        base,
        higher,
        graph_size=torch.tensor([5, 6, 7, 8]),
        mean_degree=torch.tensor([2.0, 2.5, 3.0, 3.5]),
    )
    assert output.shape == base.shape
    assert torch.isfinite(output).all()

    fingerprint = module.last_details()["fingerprint"]
    responses, weights = module.graph_response_matrices(fingerprint)
    expected = parent_response.unsqueeze(0).expand_as(responses)
    assert torch.equal(responses, expected)
    assert torch.allclose(
        weights.sum(dim=1),
        torch.ones(weights.size(0)),
    )

    with torch.no_grad():
        module.expert_channel_factors[0].fill_(0.05)
    changed, _ = module.graph_response_matrices(fingerprint)
    assert not torch.equal(changed, expected)

    module.set_instance_enabled(False)
    disabled, _ = module.graph_response_matrices(fingerprint)
    assert torch.equal(disabled, expected)
    print("PASS: GSP model identity, routing, and intervention")


if __name__ == "__main__":
    main()
