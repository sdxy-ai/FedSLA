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
    ProbeGIN,
    SpectralCalibrationGIN,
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
    target: SpectralCalibrationGIN,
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
        hid_dim=8,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
    )

    torch.manual_seed(17)
    spectral = SpectralCalibrationGIN(
        input_dim=3,
        hid_dim=8,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
        calibration_order=5,
        calibration_max_residual_ratio=1.0,
    )

    copy_base_state(
        baseline,
        spectral,
    )

    assert (
        spectral.spectral_parameter_count()
        == 4
    )

    # Gate zero must preserve the exact training-mode base path and RNG.
    baseline.train()
    spectral.train()
    spectral.set_spectral_gate(0.0)

    torch.manual_seed(23)
    base_embedding, base_logits = baseline(
        data
    )
    base_rng = torch.get_rng_state().clone()

    torch.manual_seed(23)
    spectral_embedding, spectral_logits = (
        spectral(data)
    )
    spectral_rng = (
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
        spectral_rng,
        base_rng,
        rtol=0.0,
        atol=0.0,
    )

    # Spectral-only optimization must preserve all base parameters and the
    # external RNG, while changing at least one spectral coefficient.
    base_names = [
        name
        for name, _ in (
            spectral.named_parameters()
        )
        if not name.startswith(
            "spectral_calibrator."
        )
    ]
    spectral_parameters = [
        parameter
        for name, parameter in (
            spectral.named_parameters()
        )
        if name.startswith(
            "spectral_calibrator."
        )
    ]
    optimizer = torch.optim.Adam(
        spectral_parameters,
        lr=0.05,
    )

    before_base = {
        name: dict(
            spectral.named_parameters()
        )[name].detach().clone()
        for name in base_names
    }
    before_coefficients = (
        spectral
        .spectral_calibrator
        .coefficients
        .detach()
        .clone()
    )
    rng_before = (
        torch.get_rng_state().clone()
    )

    for name, parameter in (
        spectral.named_parameters()
    ):
        parameter.requires_grad_(
            name.startswith(
                "spectral_calibrator."
            )
        )

    spectral.eval()
    spectral.set_spectral_gate(0.2)

    with torch.random.fork_rng(
        devices=[],
        enabled=True,
    ):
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

    after_coefficients = (
        spectral
        .spectral_calibrator
        .coefficients
        .detach()
    )

    if torch.equal(
        before_coefficients,
        after_coefficients,
    ):
        raise AssertionError(
            "Spectral coefficients did not update"
        )

    print(
        "PASS: zero gate preserves base GIN; "
        "spectral-only training changes only "
        "K-1 private coefficients and preserves RNG"
    )


if __name__ == "__main__":
    main()
