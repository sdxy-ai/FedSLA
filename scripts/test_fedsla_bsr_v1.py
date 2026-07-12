#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the repository root is importable when this file is executed as:
#     python scripts/test_fedsla_bsr_v1.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from openfgl.flcore.fedsla.bsr_utils import (
    build_band_masks,
    build_chebyshev_response_matrix,
    combine_classifier_routes,
    compute_band_betas,
    compute_band_routes,
    parse_band_edges,
    project_chebyshev_response,
    reconstruct_chebyshev_coefficients,
    route_diversity_l1,
)
from openfgl.flcore.fedsla.server import (
    FedSLAServer,
)


def main() -> None:
    edges = parse_band_edges(
        "0,0.6666667,1.3333333,2"
    )
    lambdas, matrix = (
        build_chebyshev_response_matrix(
            21,
            7,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )
    )
    masks = build_band_masks(
        lambdas,
        edges,
    )

    coverage = torch.stack(
        [
            mask.to(torch.int64)
            for mask in masks
        ],
        dim=0,
    ).sum(dim=0)

    assert len(masks) == 3
    assert torch.all(coverage == 1)
    print(
        "PASS 1/4: band coverage"
    )

    torch.manual_seed(0)
    theta = torch.randn(
        7,
        5,
        3,
        dtype=torch.float64,
    )
    response = project_chebyshev_response(
        theta,
        matrix,
    )
    recovered, response_error = (
        reconstruct_chebyshev_coefficients(
            matrix,
            response,
            theta,
            ridge=1e-3,
        )
    )
    coefficient_error = (
        torch.norm(recovered - theta)
        / (
            torch.norm(theta)
            + 1e-12
        )
    )

    assert float(
        coefficient_error.item()
    ) < 1e-8
    assert response_error < 1e-8
    print(
        "PASS 2/4: response reconstruction"
    )

    delta_theta = torch.randn(
        3,
        7,
        4,
        2,
        dtype=torch.float64,
    )
    delta_response = (
        project_chebyshev_response(
            delta_theta,
            matrix,
        )
    )
    routes, energy, _ = (
        compute_band_routes(
            delta_response,
            masks,
            [0.1, 0.2, 0.7],
            tau=0.5,
            similarity_mode="hybrid",
            direction_weight=0.5,
            energy_tau=0.25,
            include_sample_weight=True,
            mask_self=False,
        )
    )

    assert routes.shape == (3, 3, 3)
    assert energy.shape == (3, 3)
    assert torch.allclose(
        routes.sum(dim=2),
        torch.ones(
            3,
            3,
            dtype=routes.dtype,
        ),
        atol=1e-10,
    )
    assert torch.allclose(
        energy.sum(dim=1),
        torch.ones(
            3,
            dtype=energy.dtype,
        ),
        atol=1e-10,
    )

    fallback = torch.tensor(
        [0.03, 0.04, 0.05],
        dtype=routes.dtype,
    )
    beta, entropy = compute_band_betas(
        routes,
        beta_max=0.1,
        beta_min=0.0,
        band_gate=True,
        conf_threshold=0.0,
        fallback_client_beta=fallback,
    )

    assert beta.shape == (3, 3)
    assert entropy.shape == (3, 3)

    cls_route, cls_beta = (
        combine_classifier_routes(
            routes,
            beta,
            energy,
            "energy_weighted",
        )
    )

    assert cls_route is not None
    assert cls_beta is not None
    assert torch.allclose(
        cls_route.sum(dim=1),
        torch.ones(
            3,
            dtype=routes.dtype,
        ),
        atol=1e-10,
    )
    assert route_diversity_l1(
        routes
    ) >= 0.0
    print(
        "PASS 3/4: routes and gates"
    )

    assert hasattr(
        FedSLAServer,
        "_execute_single",
    )
    assert hasattr(
        FedSLAServer,
        "_execute_bsr",
    )

    server = FedSLAServer.__new__(
        FedSLAServer
    )
    assert server._is_bsr_classifier_key(
        "conv2.bias"
    )
    assert server._is_bsr_classifier_key(
        "fc.weight"
    )
    assert not server._is_bsr_classifier_key(
        "conv2.Theta_g"
    )
    print(
        "PASS 4/4: server dispatch"
    )

    print(
        "ALL BSR-v1 UNIT TESTS PASSED"
    )


if __name__ == "__main__":
    main()