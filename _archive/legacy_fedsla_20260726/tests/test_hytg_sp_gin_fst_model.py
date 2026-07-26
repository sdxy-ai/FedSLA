from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch_geometric.data import Data

from openfgl.flcore.hytg_sp_gin.model import GraphSpectralReadoutGIN
from openfgl.flcore.hytg_sp_gin_fst.fst_utils import DEFAULT_BANDS, band_shaping_operator
from openfgl.flcore.hytg_sp_gin_fst.model import GraphSpectralReadoutGINFST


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
        batch=torch.zeros(4, dtype=torch.long),
        y=torch.tensor([1], dtype=torch.long),
    )


def main() -> None:
    data = graph()
    torch.manual_seed(19)
    original = GraphSpectralReadoutGIN(
        input_dim=3,
        hid_dim=64,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
        spectral_order=5,
        spectral_rank=2,
        spectral_max_residual_ratio=1.0,
    )
    torch.manual_seed(19)
    fst = GraphSpectralReadoutGINFST(
        input_dim=3,
        hid_dim=64,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
        spectral_order=5,
        spectral_rank=2,
        spectral_max_residual_ratio=1.0,
    )
    incompatible = fst.load_state_dict(original.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert all(key.endswith("order_mixing") for key in incompatible.missing_keys)

    # Make the private response nonzero without consuming random values.
    with torch.no_grad():
        original.spectral_readout.channel_factors.fill_(0.02)
        fst.spectral_readout.channel_factors.copy_(
            original.spectral_readout.channel_factors
        )

    original.eval()
    fst.eval()
    original.set_spectral_gate(0.2)
    fst.set_spectral_gate(0.2)
    fst.reset_spectral_order_mixing()

    base_embedding, base_logits = original(data)
    fst_embedding, fst_logits = fst(data)
    torch.testing.assert_close(base_embedding, fst_embedding, atol=1e-7, rtol=0)
    torch.testing.assert_close(base_logits, fst_logits, atol=1e-7, rtol=0)

    operator = band_shaping_operator(
        5,
        band=DEFAULT_BANDS[2],
        desired_scale_value=2.0,
        strength=0.1,
    )
    fst.set_spectral_order_mixing(operator)
    shaped_embedding, shaped_logits = fst(data)
    assert torch.isfinite(shaped_logits).all()
    assert not torch.allclose(shaped_embedding, base_embedding, atol=1e-8, rtol=0)

    fst.reset_spectral_order_mixing()
    reset_embedding, reset_logits = fst(data)
    torch.testing.assert_close(base_embedding, reset_embedding, atol=1e-7, rtol=0)
    torch.testing.assert_close(base_logits, reset_logits, atol=1e-7, rtol=0)
    print("ALL HYTG-SP-GIN-FST MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
