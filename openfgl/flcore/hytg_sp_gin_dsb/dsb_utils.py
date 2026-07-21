from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch


def _as_float_matrix(value: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 tensor")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")
    return tensor


def dct_order_basis(
    order_count: int,
    rank: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic DCT-II basis used by the audited parent readout."""
    if order_count < 2:
        raise ValueError("order_count must be at least 2")
    if rank < 1 or rank > order_count - 1:
        raise ValueError("rank must be in [1, order_count-1]")
    rows = order_count - 1
    order_index = torch.arange(rows, dtype=dtype).unsqueeze(1)
    rank_index = torch.arange(rank, dtype=dtype).unsqueeze(0)
    basis = torch.cos(
        math.pi
        * (order_index + 0.5)
        * rank_index
        / float(rows)
    )
    basis[:, 0] *= math.sqrt(1.0 / rows)
    if rank > 1:
        basis[:, 1:] *= math.sqrt(2.0 / rows)
    return basis


def canonicalize_basis(
    order_basis: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Remove per-column scale and sign ambiguity from an order basis."""
    basis = _as_float_matrix(order_basis, "order_basis").clone()
    if eps <= 0:
        raise ValueError("eps must be positive")
    norms = torch.linalg.vector_norm(basis, dim=0).clamp_min(float(eps))
    basis = basis / norms.unsqueeze(0)
    pivots = torch.argmax(torch.abs(basis), dim=0)
    signs = torch.sign(
        basis[pivots, torch.arange(basis.shape[1])]
    )
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return basis * signs.unsqueeze(0)


def canonicalize_factor_pair(
    order_basis: torch.Tensor,
    channel_loading: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize U,V while preserving the product U@V.

    U has shape [K-1,r] and V has shape [r,d]. Column norms and signs are
    moved from U into the corresponding rows of V.
    """
    basis = _as_float_matrix(order_basis, "order_basis").clone()
    loading = _as_float_matrix(channel_loading, "channel_loading").clone()
    if basis.shape[1] != loading.shape[0]:
        raise ValueError(
            "order_basis second dimension must equal "
            "channel_loading first dimension"
        )
    if eps <= 0:
        raise ValueError("eps must be positive")

    norms = torch.linalg.vector_norm(basis, dim=0).clamp_min(float(eps))
    basis = basis / norms.unsqueeze(0)
    loading = loading * norms.unsqueeze(1)

    pivots = torch.argmax(torch.abs(basis), dim=0)
    signs = torch.sign(
        basis[pivots, torch.arange(basis.shape[1])]
    )
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    basis = basis * signs.unsqueeze(0)
    loading = loading * signs.unsqueeze(1)
    return basis, loading


def orthogonal_procrustes(
    source_basis: torch.Tensor,
    target_basis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align source latent coordinates to target coordinates.

    Returns source@Q and Q. Reflection is allowed because latent coordinates
    have no orientation semantics.
    """
    source = _as_float_matrix(source_basis, "source_basis")
    target = _as_float_matrix(target_basis, "target_basis")
    if source.shape != target.shape:
        raise ValueError(
            f"basis shape mismatch: {tuple(source.shape)} vs {tuple(target.shape)}"
        )
    cross = source.T @ target
    left, _, right_h = torch.linalg.svd(cross, full_matrices=False)
    rotation = left @ right_h
    return source @ rotation, rotation


def align_factor_pair_to_reference(
    order_basis: torch.Tensor,
    channel_loading: torch.Tensor,
    reference_basis: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize U,V and rotate them toward a reference without changing UV."""
    basis, loading = canonicalize_factor_pair(
        order_basis,
        channel_loading,
        eps=eps,
    )
    reference = canonicalize_basis(reference_basis, eps=eps)
    aligned_basis, rotation = orthogonal_procrustes(basis, reference)
    aligned_loading = rotation.T @ loading
    return aligned_basis, aligned_loading


def align_basis_to_target(
    source_basis: torch.Tensor,
    target_basis: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    source = canonicalize_basis(source_basis, eps=eps)
    target = canonicalize_basis(target_basis, eps=eps)
    return orthogonal_procrustes(source, target)


def interpolate_shared_basis(
    local_basis: torch.Tensor,
    local_loading: torch.Tensor,
    shared_basis: torch.Tensor,
    alpha: float,
    *,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shrink a local continuous spectral basis toward an aligned shared basis."""
    alpha_value = float(alpha)
    if not 0.0 <= alpha_value <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    local_u, local_v = canonicalize_factor_pair(
        local_basis,
        local_loading,
        eps=eps,
    )
    aligned_shared, _ = align_basis_to_target(
        shared_basis,
        local_u,
        eps=eps,
    )
    candidate_u = (
        (1.0 - alpha_value) * local_u
        + alpha_value * aligned_shared
    )
    # Recanonicalization preserves candidate_u@local_v while preventing scale
    # drift from accumulating across communication rounds.
    return canonicalize_factor_pair(candidate_u, local_v, eps=eps)


def weighted_basis_barycenter(
    bases: Sequence[torch.Tensor],
    weights: Optional[Sequence[float]] = None,
    *,
    reference_basis: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Procrustes-aligned weighted mean of continuous order bases."""
    if not bases:
        raise ValueError("bases must be non-empty")
    canonical = [canonicalize_basis(value, eps=eps) for value in bases]
    shape = canonical[0].shape
    if any(value.shape != shape for value in canonical):
        raise ValueError("all bases must have the same shape")

    reference = (
        canonicalize_basis(reference_basis, eps=eps)
        if reference_basis is not None
        else canonical[0]
    )
    if reference.shape != shape:
        raise ValueError("reference basis shape mismatch")

    if weights is None:
        resolved_weights = torch.ones(len(canonical), dtype=torch.float64)
    else:
        if len(weights) != len(canonical):
            raise ValueError("weights length mismatch")
        resolved_weights = torch.as_tensor(weights, dtype=torch.float64)
        if not torch.isfinite(resolved_weights).all():
            raise ValueError("weights contain non-finite values")
        if bool((resolved_weights < 0).any()):
            raise ValueError("weights must be non-negative")
    if float(resolved_weights.sum().item()) <= 0.0:
        resolved_weights = torch.ones_like(resolved_weights)
    resolved_weights = resolved_weights / resolved_weights.sum()

    aligned: List[torch.Tensor] = []
    for basis in canonical:
        value, _ = orthogonal_procrustes(basis, reference)
        aligned.append(value)

    mean = torch.zeros_like(reference)
    for weight, value in zip(resolved_weights.tolist(), aligned):
        mean = mean + float(weight) * value
    return canonicalize_basis(mean, eps=eps)


def basis_cosine_similarity(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> float:
    a = canonicalize_basis(first, eps=eps).reshape(-1)
    b = canonicalize_basis(second, eps=eps).reshape(-1)
    value = torch.dot(a, b) / (
        torch.linalg.vector_norm(a)
        * torch.linalg.vector_norm(b)
        + float(eps)
    )
    return float(value.item())


def paired_gain_statistics(
    base_losses: torch.Tensor,
    candidate_losses: torch.Tensor,
    *,
    lcb_z: float = 1.0,
) -> Dict[str, float]:
    """Paired gain is base NLL minus candidate NLL."""
    base = torch.as_tensor(base_losses, dtype=torch.float64).reshape(-1)
    candidate = torch.as_tensor(
        candidate_losses, dtype=torch.float64
    ).reshape(-1)
    if base.numel() == 0 or base.numel() != candidate.numel():
        raise ValueError("loss vectors must be non-empty and aligned")
    gain = base - candidate
    count = int(gain.numel())
    mean = float(gain.mean().item())
    if count > 1:
        std = float(gain.std(unbiased=True).item())
        se = std / math.sqrt(count)
    else:
        std = 0.0
        se = float("inf")
    return {
        "n": float(count),
        "mean_gain": mean,
        "std_gain": std,
        "se_gain": se,
        "lcb_gain": mean - float(lcb_z) * se,
        "positive_rate": float((gain > 0).double().mean().item()),
    }


def parse_float_candidates(
    raw_value: str,
    *,
    include_zero: bool = False,
) -> Tuple[float, ...]:
    values: List[float] = []
    for token in str(raw_value).split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if not 0.0 <= value <= 1.0:
            raise ValueError("all candidates must be in [0,1]")
        values.append(value)
    if include_zero:
        values.append(0.0)
    if not values:
        raise ValueError("candidate list is empty")
    return tuple(sorted(set(values)))
