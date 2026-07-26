from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def baseline_state(model: ProbeGIN):
    return {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }


def copy_baseline_state(
    source: ProbeGIN,
    target: SpectralAdapterGIN,
) -> None:
    target_state = target.state_dict()

    for name, value in source.state_dict().items():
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
    seed = 20260714

    # Construction identity: shared/private baseline parameters and the global
    # RNG state after construction must match exactly.
    torch.manual_seed(seed)
    baseline = ProbeGIN(
        input_dim=3,
        hid_dim=8,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
    )
    baseline_rng_after_init = torch.get_rng_state().clone()
    baseline_shared_state = baseline_state(baseline)

    torch.manual_seed(seed)
    adapter = SpectralAdapterGIN(
        input_dim=3,
        hid_dim=8,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
        adapter_rank=2,
        adapter_dropout=0.0,
    )
    adapter_rng_after_init = torch.get_rng_state().clone()

    torch.testing.assert_close(
        adapter_rng_after_init,
        baseline_rng_after_init,
        rtol=0.0,
        atol=0.0,
    )

    adapter_state = adapter.state_dict()
    for name, value in baseline_shared_state.items():
        torch.testing.assert_close(
            adapter_state[name],
            value,
            rtol=0.0,
            atol=0.0,
        )

    adapter.set_adapter_gate(0.0)
    baseline.train()
    adapter.train()
    data = make_graph()

    # Since post-construction RNG states are identical, the first training
    # forward should also consume the same dropout stream without manual
    # reseeding between models.
    torch.set_rng_state(
        baseline_rng_after_init.clone()
    )
    base_embedding, base_logits = baseline(data)
    rng_after_baseline_forward = torch.get_rng_state().clone()

    torch.set_rng_state(
        adapter_rng_after_init.clone()
    )
    adapter_embedding, adapter_logits = adapter(data)
    rng_after_adapter_forward = torch.get_rng_state().clone()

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
    torch.testing.assert_close(
        rng_after_adapter_forward,
        rng_after_baseline_forward,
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
        assert parameter.grad is None

    print(
        "PASS: alpha=0 preserves initialization RNG, train-mode "
        "outputs, dropout RNG, and baseline gradients exactly"
    )


if __name__ == "__main__":
    main()
