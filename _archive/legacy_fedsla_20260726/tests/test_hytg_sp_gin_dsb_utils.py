from __future__ import annotations

import torch

from openfgl.flcore.hytg_sp_gin_dsb.dsb_utils import (
    align_factor_pair_to_reference,
    canonicalize_factor_pair,
    dct_order_basis,
    interpolate_shared_basis,
    weighted_basis_barycenter,
)


def assert_close(
    first: torch.Tensor,
    second: torch.Tensor,
    tolerance: float = 1e-5,
) -> None:
    if not torch.allclose(
        first,
        second,
        rtol=tolerance,
        atol=tolerance,
    ):
        raise AssertionError(
            f"max error={float((first-second).abs().max())}"
        )


def test_canonicalization_preserves_product() -> None:
    torch.manual_seed(1)
    u = torch.randn(4, 2)
    v = torch.randn(2, 8)
    canonical_u, canonical_v = (
        canonicalize_factor_pair(u, v)
    )
    assert_close(
        u @ v,
        canonical_u @ canonical_v,
    )


def test_alignment_preserves_product() -> None:
    torch.manual_seed(2)
    u = torch.randn(4, 2)
    v = torch.randn(2, 8)
    reference = torch.randn(4, 2)
    aligned_u, aligned_v = (
        align_factor_pair_to_reference(
            u,
            v,
            reference,
        )
    )
    assert_close(
        u @ v,
        aligned_u @ aligned_v,
    )


def test_barycenter_is_finite() -> None:
    basis = dct_order_basis(5, 2)
    rotation = torch.tensor(
        [[0.0, -1.0], [1.0, 0.0]],
        dtype=torch.float32,
    )
    second = basis @ rotation
    mean = weighted_basis_barycenter(
        [basis, second],
        [1.0, 1.0],
        reference_basis=basis,
    )
    if mean.shape != basis.shape:
        raise AssertionError("unexpected barycenter shape")
    if not torch.isfinite(mean).all():
        raise AssertionError("non-finite barycenter")


def test_alpha_zero_preserves_product() -> None:
    torch.manual_seed(3)
    u = torch.randn(4, 2)
    v = torch.randn(2, 8)
    shared = torch.randn(4, 2)
    candidate_u, candidate_v = (
        interpolate_shared_basis(
            u,
            v,
            shared,
            0.0,
        )
    )
    assert_close(
        u @ v,
        candidate_u @ candidate_v,
    )


if __name__ == "__main__":
    test_canonicalization_preserves_product()
    test_alignment_preserves_product()
    test_barycenter_is_finite()
    test_alpha_zero_preserves_product()
    print(
        "ALL HYTG-SP-GIN-DSB UTILITY TESTS PASSED"
    )
