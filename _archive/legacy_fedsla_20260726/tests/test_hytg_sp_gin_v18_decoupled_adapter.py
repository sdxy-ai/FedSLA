from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from openfgl.flcore.hytg_sp_gin.model import SpectralAdapterGIN


def graph() -> Data:
    return Data(
        x=torch.tensor([[1.,0.,.5],[0.,1.,.2],[.4,.1,1.],[.3,.8,0.]]),
        edge_index=torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]]),
        batch=torch.zeros(4, dtype=torch.long),
        y=torch.tensor([1]),
    )


def main() -> None:
    torch.manual_seed(7)
    model = SpectralAdapterGIN(3, 8, 2, 2, .5, 2, 0.0, 1.0)
    base_names = [n for n,_ in model.named_parameters() if not n.startswith("spectral_adapters.")]
    adapter_params = [p for n,p in model.named_parameters() if n.startswith("spectral_adapters.")]
    optim = torch.optim.Adam(adapter_params, lr=1e-3)
    before = {n: dict(model.named_parameters())[n].detach().clone() for n in base_names}
    rng_before = torch.get_rng_state().clone()

    for n,p in model.named_parameters():
        p.requires_grad_(n.startswith("spectral_adapters."))
    model.eval()
    model.set_adapter_gate(.2)

    with torch.random.fork_rng(devices=[], enabled=True):
        optim.zero_grad(set_to_none=True)
        _, logits = model(graph())
        loss = F.cross_entropy(logits, graph().y)
        loss.backward()
        optim.step()

    rng_after = torch.get_rng_state().clone()
    torch.testing.assert_close(rng_after, rng_before, rtol=0, atol=0)
    for name in base_names:
        torch.testing.assert_close(dict(model.named_parameters())[name], before[name], rtol=0, atol=0)
    print("PASS: isolated Adapter stage preserves base parameters and external RNG")


if __name__ == "__main__":
    main()
