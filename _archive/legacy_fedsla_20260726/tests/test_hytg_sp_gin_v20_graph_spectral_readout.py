from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from openfgl.flcore.hytg_sp_gin.model import (
    GraphSpectralReadoutGIN,
    ProbeGIN,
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


def copy_base_state(
    source: ProbeGIN,
    target: GraphSpectralReadoutGIN,
) -> None:
    state = target.state_dict()

    for name, value in (
        source.state_dict().items()
    ):
        state[name] = value.detach().clone()

    target.load_state_dict(
        state,
        strict=True,
    )


def main() -> None:
    data = graph()

    torch.manual_seed(17)
    baseline = ProbeGIN(
        input_dim=3,
        hid_dim=64,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
    )
    baseline_rng = (
        torch.get_rng_state().clone()
    )

    torch.manual_seed(17)
    spectral = GraphSpectralReadoutGIN(
        input_dim=3,
        hid_dim=64,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
        spectral_order=5,
        spectral_rank=2,
        spectral_max_residual_ratio=1.0,
    )
    spectral_rng = (
        torch.get_rng_state().clone()
    )

    # The deterministic private initialization must not advance RNG.
    torch.testing.assert_close(
        spectral_rng,
        baseline_rng,
        rtol=0.0,
        atol=0.0,
    )

    copy_base_state(
        baseline,
        spectral,
    )

    expected_count = (
        (5 - 1) * 2
        + 2 * 64
    )
    assert (
        spectral.spectral_parameter_count()
        == expected_count
    ), spectral.spectral_parameter_count()
    assert expected_count == 136

    # Zero gate: exact training-mode output and RNG identity.
    baseline.train()
    spectral.train()
    spectral.set_spectral_gate(0.0)

    torch.manual_seed(23)
    base_embedding, base_logits = baseline(
        data
    )
    base_forward_rng = (
        torch.get_rng_state().clone()
    )

    torch.manual_seed(23)
    spectral_embedding, spectral_logits = (
        spectral(data)
    )
    spectral_forward_rng = (
        torch.get_rng_state().clone()
    )

    torch.testing.assert_close(
        spectral_embedding,
        base_embedding,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        spectral_logits,
        base_logits,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        spectral_forward_rng,
        base_forward_rng,
        rtol=0.0,
        atol=0.0,
    )

    # Spectral-only training changes only private U/V and preserves RNG.
    base_names = [
        name
        for name, _ in (
            spectral.named_parameters()
        )
        if not name.startswith(
            "spectral_readout."
        )
    ]
    spectral_parameters = [
        parameter
        for name, parameter in (
            spectral.named_parameters()
        )
        if name.startswith(
            "spectral_readout."
        )
    ]
    optimizer = torch.optim.Adam(
        spectral_parameters,
        lr=0.01,
    )

    before_base = {
        name: dict(
            spectral.named_parameters()
        )[name].detach().clone()
        for name in base_names
    }
    before_private = {
        name: parameter.detach().clone()
        for name, parameter in (
            spectral.named_parameters()
        )
        if name.startswith(
            "spectral_readout."
        )
    }
    rng_before = (
        torch.get_rng_state().clone()
    )

    for name, parameter in (
        spectral.named_parameters()
    ):
        parameter.requires_grad_(
            name.startswith(
                "spectral_readout."
            )
        )

    spectral.eval()
    spectral.set_spectral_gate(0.2)

    with torch.random.fork_rng(
        devices=[],
        enabled=True,
    ):
        for _ in range(2):
            optimizer.zero_grad(
                set_to_none=True
            )
            _, logits = spectral(data)
            loss = F.cross_entropy(
                logits,
                data.y,
            )
            loss.backward()
            optimizer.step()

    rng_after = (
        torch.get_rng_state().clone()
    )
    torch.testing.assert_close(
        rng_after,
        rng_before,
        rtol=0.0,
        atol=0.0,
    )

    parameters = dict(
        spectral.named_parameters()
    )

    for name in base_names:
        torch.testing.assert_close(
            parameters[name],
            before_base[name],
            rtol=0.0,
            atol=0.0,
        )

    private_changed = any(
        not torch.equal(
            parameters[name].detach(),
            old_value,
        )
        for name, old_value
        in before_private.items()
    )

    if not private_changed:
        raise AssertionError(
            "Low-rank graph spectral readout did not update"
        )

    if spectral.spectral_response_norm() <= 0.0:
        raise AssertionError(
            "Learned response matrix remains zero"
        )

    with torch.no_grad():
        spectral.set_spectral_gate(0.0)
        base_graph, base_logits = spectral(
            data
        )
        spectral.set_spectral_gate(0.2)
        personalized_graph, personalized_logits = (
            spectral(data)
        )

    if torch.equal(
        base_graph,
        personalized_graph,
    ):
        raise AssertionError(
            "Graph-level spectral readout had no effect"
        )

    print(
        "PASS: gate=0 preserves ProbeGIN exactly; "
        "K=5/r=2/h=64 uses 136 private parameters; "
        "spectral-only training changes only the graph-level "
        "low-rank readout and preserves external RNG"
    )


if __name__ == "__main__":
    main()
