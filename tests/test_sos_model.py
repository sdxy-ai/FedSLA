#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
from torch_geometric.data import Data

from openfgl.flcore.hytg_sp_gin.model import GraphSpectralReadoutGIN
from openfgl.flcore.hytg_sp_gin_sos.model import upgrade_model_to_sos


def graph() -> Data:
    return Data(
        x=torch.tensor(
            [[1.0, 0.0, 0.5], [0.0, 1.0, 0.2], [0.4, 0.1, 1.0], [0.3, 0.8, 0.0]],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(
            [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
            dtype=torch.long,
        ),
        batch=torch.zeros(4, dtype=torch.long),
        y=torch.tensor([1], dtype=torch.long),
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
    rng_before = torch.get_rng_state().clone()
    sos = upgrade_model_to_sos(parent)
    torch.testing.assert_close(torch.get_rng_state(), rng_before)

    parent.eval()
    sos.eval()
    parent.set_spectral_gate(0.2)
    sos.set_spectral_gate(0.2)
    sos.set_order_mask([1, 1, 1, 1])
    parent_embedding, parent_logits = parent(data)
    sos_embedding, sos_logits = sos(data)
    torch.testing.assert_close(sos_embedding, parent_embedding)
    torch.testing.assert_close(sos_logits, parent_logits)

    sos.set_order_mask([0, 0, 0, 0])
    sos.set_spectral_gate(0.2)
    empty_embedding, empty_logits = sos(data)
    sos.set_spectral_gate(0.0)
    base_embedding, base_logits = sos(data)
    torch.testing.assert_close(empty_embedding, base_embedding)
    torch.testing.assert_close(empty_logits, base_logits)
    print("PASS: SOS model full-mask identity and empty-mask base branch")


if __name__ == "__main__":
    main()
