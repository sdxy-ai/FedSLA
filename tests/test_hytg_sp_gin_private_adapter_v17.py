#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch_geometric.data import Data

from openfgl.flcore.gcfl_plus.models import CrossDomainGIN
from openfgl.flcore.hytg_sp_gin.model import (
    ProbeGIN,
    SpectralAdapterGIN,
)


def main() -> int:
    input_dim = 3
    hidden_dim = 64
    output_dim = 2
    layers = 2

    torch.manual_seed(4)
    baseline = ProbeGIN(
        input_dim=input_dim,
        hid_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=layers,
        dropout=0.5,
    )

    torch.manual_seed(4)
    adapted = SpectralAdapterGIN(
        input_dim=input_dim,
        hid_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=layers,
        dropout=0.5,
        adapter_rank=4,
        adapter_dropout=0.1,
        adapter_max_residual_ratio=1.0,
    )

    # The base modules are initialized identically. Adapter parameters are the
    # only extra trainable parameters.
    adapted_base = {
        key: value
        for key, value in adapted.state_dict().items()
        if not key.startswith("spectral_adapters.")
        and key != "spectral_adapter_gate"
    }
    assert set(adapted_base) == set(baseline.state_dict())
    for key, value in baseline.state_dict().items():
        assert torch.equal(value, adapted_base[key]), key

    # Only graph_convs are shared and their keys match the GCFL+ server model.
    server_model = CrossDomainGIN(
        nhid=hidden_dim,
        nlayer=layers,
    )
    client_shared = {
        name: parameter
        for name, parameter in adapted.named_parameters()
        if name.startswith("graph_convs.")
    }
    server_shared = dict(server_model.named_parameters())
    assert list(client_shared) == list(server_shared)
    for key in client_shared:
        assert client_shared[key].shape == server_shared[key].shape

    adapter_parameters = {
        name: parameter
        for name, parameter in adapted.named_parameters()
        if name.startswith("spectral_adapters.")
    }
    assert adapter_parameters
    assert adapted.adapter_parameter_count() == sum(
        parameter.numel()
        for parameter in adapter_parameters.values()
    )

    # Zero up projections make the adapters exact no-ops.
    up_parameters = [
        parameter
        for name, parameter in adapter_parameters.items()
        if name.endswith("up.weight")
    ]
    assert up_parameters
    assert all(
        torch.count_nonzero(parameter).item() == 0
        for parameter in up_parameters
    )

    data = Data(
        x=torch.randn(5, input_dim),
        edge_index=torch.tensor(
            [
                [0, 1, 1, 2, 2, 3, 3, 4],
                [1, 0, 2, 1, 3, 2, 4, 3],
            ],
            dtype=torch.long,
        ),
        batch=torch.zeros(5, dtype=torch.long),
    )

    baseline.eval()
    adapted.eval()
    adapted.set_adapter_gate(0.0)

    with torch.no_grad():
        base_embedding, base_logits = baseline(data)
        adapted_embedding, adapted_logits = adapted(data)

    assert torch.equal(base_embedding, adapted_embedding)
    assert torch.equal(base_logits, adapted_logits)

    print("PASS: zero-gate model exactly matches ProbeGIN")
    print("PASS: shared graph_convs keys match GCFL+")
    print(
        "PASS: private adapter parameters =",
        adapted.adapter_parameter_count(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
