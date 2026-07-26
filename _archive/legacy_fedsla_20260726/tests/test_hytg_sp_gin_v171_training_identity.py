from __future__ import annotations

import sys
from pathlib import Path

# Ensure the current OpenFGL repository takes precedence over any installed
# package with the same name.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from openfgl.flcore.hytg_sp_gin.model import (
    ProbeGIN,
    SpectralAdapterGIN,
)

def make_graph() -> Data:
    x = torch.tensor(
        [
            [1.0, 0.0, 0.5],
            [0.0, 1.0, 0.2],
            [0.4, 0.1, 1.0],
            [0.3, 0.8, 0.0],
        ],
        dtype=torch.float32,
    )
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 0],
            [1, 0, 2, 1, 3, 2, 0, 3],
        ],
        dtype=torch.long,
    )
    batch = torch.zeros(4, dtype=torch.long)
    return Data(
        x=x,
        edge_index=edge_index,
        batch=batch,
    )


def copy_baseline_state(
    source: ProbeGIN,
    target: SpectralAdapterGIN,
) -> None:
    target_state = target.state_dict()
    source_state = source.state_dict()

    for name, value in source_state.items():
        if name not in target_state:
            raise AssertionError(
                f"Missing baseline state in adapter model: {name}"
            )
        target_state[name] = value.detach().clone()

    target.load_state_dict(
        target_state,
        strict=True,
    )


def main() -> None:
    torch.manual_seed(20260714)
    baseline = ProbeGIN(
        input_dim=3,
        hid_dim=8,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
    )

    torch.manual_seed(20260714)
    adapter = SpectralAdapterGIN(
        input_dim=3,
        hid_dim=8,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
        adapter_rank=2,
        adapter_dropout=0.0,
    )
    copy_baseline_state(
        baseline,
        adapter,
    )
    adapter.set_adapter_gate(0.0)

    baseline.train()
    adapter.train()
    data = make_graph()

    torch.manual_seed(17)
    base_embedding, base_logits = baseline(data)

    torch.manual_seed(17)
    adapter_embedding, adapter_logits = adapter(data)

    torch.testing.assert_close(
        adapter_embedding,
        base_embedding,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        adapter_logits,
        base_logits,
        rtol=0.0,
        atol=0.0,
    )

    labels = torch.tensor([1], dtype=torch.long)

    baseline.zero_grad(set_to_none=True)
    adapter.zero_grad(set_to_none=True)

    torch.manual_seed(23)
    _, base_logits = baseline(data)
    base_loss = F.cross_entropy(
        base_logits,
        labels,
    )
    base_loss.backward()

    torch.manual_seed(23)
    _, adapter_logits = adapter(data)
    adapter_loss = F.cross_entropy(
        adapter_logits,
        labels,
    )
    adapter_loss.backward()

    adapter_parameters = dict(
        adapter.named_parameters()
    )

    for name, parameter in baseline.named_parameters():
        target = adapter_parameters[name]
        if parameter.grad is None:
            assert target.grad is None
        else:
            torch.testing.assert_close(
                target.grad,
                parameter.grad,
                rtol=0.0,
                atol=0.0,
            )

    for name, parameter in adapter.named_parameters():
        if not name.startswith(
            "spectral_adapters."
        ):
            continue
        if parameter.grad is not None:
            torch.testing.assert_close(
                parameter.grad,
                torch.zeros_like(
                    parameter.grad
                ),
                rtol=0.0,
                atol=0.0,
            )

    print(
        "PASS: gate=0 preserves train-mode outputs, "
        "dropout RNG, and baseline gradients exactly"
    )


if __name__ == "__main__":
    main()
