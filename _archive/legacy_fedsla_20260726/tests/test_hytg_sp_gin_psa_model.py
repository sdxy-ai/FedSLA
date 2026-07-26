#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from openfgl.flcore.hytg_sp_gin.model import (
    GraphSpectralReadoutGIN,
)
from openfgl.flcore.hytg_sp_gin_psa.model import (
    upgrade_model_to_psa,
)


def graph() -> Data:
    return Data(
        x=torch.tensor(
            [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.2],
                [0.4, 0.1, 1.0],
                [0.3, 0.8, 0.0],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(
            [
                [0, 1, 1, 2, 2, 3, 3, 0],
                [1, 0, 2, 1, 3, 2, 0, 3],
            ],
            dtype=torch.long,
        ),
        batch=torch.zeros(
            4,
            dtype=torch.long,
        ),
        y=torch.tensor(
            [1],
            dtype=torch.long,
        ),
    )


def main() -> None:
    data = graph()
    torch.manual_seed(17)
    parent = GraphSpectralReadoutGIN(
        input_dim=3,
        hid_dim=64,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
        spectral_order=5,
        spectral_rank=2,
    )
    rng_before = (
        torch.get_rng_state().clone()
    )
    psa = upgrade_model_to_psa(
        parent,
        placement="all",
        adapter_kind="spectral",
        psa_order=5,
        psa_rank=2,
        psa_max_residual_ratio=0.25,
    )
    rng_after = (
        torch.get_rng_state().clone()
    )
    torch.testing.assert_close(
        rng_after,
        rng_before,
        rtol=0.0,
        atol=0.0,
    )

    parent.train()
    psa.train()
    parent.set_spectral_gate(0.0)
    psa.set_spectral_gate(0.0)

    torch.manual_seed(23)
    parent_embedding, parent_logits = parent(
        data
    )
    parent_rng = (
        torch.get_rng_state().clone()
    )

    torch.manual_seed(23)
    psa_embedding, psa_logits = psa(
        data
    )
    psa_rng = (
        torch.get_rng_state().clone()
    )

    torch.testing.assert_close(
        psa_embedding,
        parent_embedding,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        psa_logits,
        parent_logits,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        psa_rng,
        parent_rng,
        rtol=0.0,
        atol=0.0,
    )

    active = set(
        psa.active_private_parameter_names()
    )
    optimizer = torch.optim.Adam(
        [
            parameter
            for name, parameter
            in psa.named_parameters()
            if name in active
        ],
        lr=0.01,
    )
    shared_before = {
        name: parameter.detach().clone()
        for name, parameter
        in psa.named_parameters()
        if name.startswith(
            "graph_convs."
        )
    }

    for name, parameter in (
        psa.named_parameters()
    ):
        parameter.requires_grad_(
            name in active
        )

    psa.eval()
    psa.set_spectral_gate(0.2)
    for _ in range(2):
        optimizer.zero_grad(
            set_to_none=True
        )
        _, logits = psa(data)
        loss = F.cross_entropy(
            logits,
            data.y,
        )
        loss.backward()
        optimizer.step()

    for name, parameter in (
        psa.named_parameters()
    ):
        if name in shared_before:
            torch.testing.assert_close(
                parameter,
                shared_before[name],
                rtol=0.0,
                atol=0.0,
            )

    if psa.spectral_response_norm() <= 0.0:
        raise AssertionError(
            "PSA response remained zero"
        )

    rows = psa.layer_spectral_diagnostics(
        data,
        gate=0.2,
    )
    assert len(rows) == 2
    assert all(
        "residual_ratio" in row
        for row in rows
    )
    print(
        "PASS: PSA model identity, "
        "private update, diagnostics"
    )


if __name__ == "__main__":
    main()
