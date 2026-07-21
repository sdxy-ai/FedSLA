from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import math
import torch


@dataclass(frozen=True)
class Band:
    """Closed-open interval on the normalized Laplacian spectrum [0, 2]."""

    name: str
    low: float
    high: float


DEFAULT_BANDS: Tuple[Band, ...] = (
    Band("low", 0.0, 2.0 / 3.0),
    Band("mid", 2.0 / 3.0, 4.0 / 3.0),
    Band("high", 4.0 / 3.0, 2.0 + 1e-12),
)


def parse_bands(raw: str) -> Tuple[Band, ...]:
    """Parse ``name:low:high|...`` and validate a non-overlapping cover."""

    text = str(raw).strip()
    if not text:
        return DEFAULT_BANDS

    bands = []
    names = set()
    for token in text.split("|"):
        parts = [part.strip() for part in token.split(":")]
        if len(parts) != 3:
            raise ValueError(
                "FST_BANDS must use name:low:high|name:low:high syntax"
            )
        name, low_raw, high_raw = parts
        if not name or name in names:
            raise ValueError(f"Invalid or duplicate FST band name: {name!r}")
        low = float(low_raw)
        high = float(high_raw)
        if not (0.0 <= low < high <= 2.0 + 1e-9):
            raise ValueError(
                f"Invalid FST band {name}: expected 0 <= low < high <= 2"
            )
        bands.append(Band(name, low, high + (1e-12 if high >= 2.0 else 0.0)))
        names.add(name)

    ordered = sorted(bands, key=lambda band: (band.low, band.high, band.name))
    for left, right in zip(ordered, ordered[1:]):
        if left.high > right.low + 1e-9:
            raise ValueError(
                f"FST bands overlap: {left.name} and {right.name}"
            )
    return tuple(ordered)


def normalize_profile(
    values: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return a finite non-negative profile summing to one."""

    tensor = torch.as_tensor(values, dtype=torch.float32).reshape(-1).cpu()
    if tensor.numel() == 0:
        raise ValueError("Cannot normalize an empty FST profile")
    tensor = torch.where(torch.isfinite(tensor), tensor, torch.zeros_like(tensor))
    tensor = tensor.clamp_min(0.0)
    total = float(tensor.sum().item())
    if total <= eps:
        tensor = torch.ones_like(tensor)
        total = float(tensor.sum().item())
    return tensor / total


def chebyshev_design(
    order_count: int,
    *,
    grid_size: int = 65,
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return lambda grid and T_1,...,T_{K-1} design matrix.

    HyTG-SP-GIN uses ``L_tilde = L - I``. Therefore an eigenvalue lambda of
    the normalized Laplacian maps to x=lambda-1 in [-1, 1]. The private
    residual omits the identity term, so only orders 1,...,K-1 are returned.
    """

    if order_count < 2:
        raise ValueError("order_count must be at least 2")
    if grid_size < max(9, order_count + 2):
        raise ValueError("grid_size is too small for the requested order")

    lam = torch.linspace(0.0, 2.0, int(grid_size), dtype=dtype)
    x = lam - 1.0
    values = [torch.ones_like(x), x]
    for _ in range(2, int(order_count)):
        values.append(2.0 * x * values[-1] - values[-2])
    design = torch.stack(values[1:int(order_count)], dim=1)
    return lam, design


def raw_band_energy_profile(
    response_matrix: torch.Tensor,
    *,
    bands: Sequence[Band] = DEFAULT_BANDS,
    grid_size: int = 65,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute channel-rotation-invariant frequency-band energy proportions.

    ``response_matrix`` has shape [K-1, hidden_dim]. Its columns can have
    client-specific channel semantics, so the method aggregates squared energy
    across channels before cross-client comparison.
    """

    response = torch.as_tensor(response_matrix).detach().to(
        device="cpu", dtype=torch.float64
    )
    if response.ndim != 2:
        raise ValueError("response_matrix must have shape [K-1, hidden_dim]")
    if response.shape[0] < 1 or response.shape[1] < 1:
        raise ValueError("response_matrix must be non-empty")

    order_count = int(response.shape[0]) + 1
    lam, design = chebyshev_design(
        order_count,
        grid_size=grid_size,
        dtype=torch.float64,
    )
    frequency_response = design @ response
    point_energy = frequency_response.square().mean(dim=1)

    energies = []
    for band in bands:
        mask = (lam >= float(band.low)) & (lam < float(band.high))
        if not bool(mask.any()):
            raise ValueError(f"Band {band.name!r} has no grid samples")
        energies.append(point_energy[mask].mean())

    return normalize_profile(torch.stack(energies).to(torch.float32), eps=eps)


def profile_distance(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Per-band absolute log-ratio distance."""

    source_n = normalize_profile(source, eps=eps).to(torch.float64)
    target_n = normalize_profile(target, eps=eps).to(torch.float64)
    if source_n.numel() != target_n.numel():
        raise ValueError("FST profiles have different dimensions")
    return torch.abs(
        torch.log(source_n.clamp_min(eps))
        - torch.log(target_n.clamp_min(eps))
    ).to(torch.float32)


def band_similarity(
    source_value: float,
    target_value: float,
    *,
    temperature: float = 0.5,
    eps: float = 1e-12,
) -> float:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    distance = abs(
        math.log(max(float(source_value), eps))
        - math.log(max(float(target_value), eps))
    )
    return float(math.exp(-distance / float(temperature)))


def desired_band_scale(
    source_value: float,
    target_value: float,
    *,
    eps: float = 1e-12,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
) -> float:
    """Energy-matching amplitude scale before conservative strength shrinkage."""

    if min_scale <= 0.0 or max_scale < min_scale:
        raise ValueError("Invalid desired scale range")
    ratio = math.sqrt(
        max(float(source_value), eps) / max(float(target_value), eps)
    )
    return float(min(max_scale, max(min_scale, ratio)))


def band_shaping_operator(
    order_count: int,
    *,
    band: Band,
    desired_scale_value: float,
    strength: float = 0.1,
    grid_size: int = 65,
    ridge: float = 1e-4,
    min_point_scale: float = 0.75,
    max_point_scale: float = 1.25,
) -> torch.Tensor:
    """Project a smooth frequency-domain gain into Chebyshev order space.

    The returned matrix M acts only on the target client's private response:
    ``C_effective = M @ C_local``. No hidden-channel vector is transferred.
    """

    if order_count < 2:
        raise ValueError("order_count must be at least 2")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0,1]")
    if ridge <= 0.0:
        raise ValueError("ridge must be positive")
    if min_point_scale <= 0.0 or max_point_scale < min_point_scale:
        raise ValueError("Invalid point-scale bounds")

    resolved = 1.0 + float(strength) * (float(desired_scale_value) - 1.0)
    resolved = float(min(max_point_scale, max(min_point_scale, resolved)))

    lam, design = chebyshev_design(
        order_count,
        grid_size=grid_size,
        dtype=torch.float64,
    )
    point_scale = torch.ones_like(lam)
    mask = (lam >= float(band.low)) & (lam < float(band.high))
    if not bool(mask.any()):
        raise ValueError(f"Band {band.name!r} has no grid samples")
    point_scale[mask] = resolved

    dim = int(order_count) - 1
    identity = torch.eye(dim, dtype=torch.float64)
    gram = design.T @ design
    rhs = design.T @ (point_scale[:, None] * design)
    operator = torch.linalg.solve(
        gram + float(ridge) * identity,
        rhs + float(ridge) * identity,
    )
    return operator.to(torch.float32)


def paired_gain_statistics(
    base_losses: torch.Tensor,
    candidate_losses: torch.Tensor,
    *,
    lcb_z: float = 1.0,
) -> Dict[str, float]:
    """Paired per-example NLL gain statistics (base minus candidate)."""

    base = torch.as_tensor(base_losses, dtype=torch.float64).reshape(-1)
    candidate = torch.as_tensor(candidate_losses, dtype=torch.float64).reshape(-1)
    if base.numel() == 0 or base.numel() != candidate.numel():
        raise ValueError("Aligned non-empty per-example losses are required")
    if not torch.isfinite(base).all() or not torch.isfinite(candidate).all():
        raise ValueError("Per-example losses contain non-finite values")

    gain = base - candidate
    n = int(gain.numel())
    mean_gain = float(gain.mean().item())
    if n > 1:
        std_gain = float(gain.std(unbiased=True).item())
        se_gain = std_gain / math.sqrt(n)
    else:
        std_gain = 0.0
        se_gain = float("inf")
    lcb_gain = mean_gain - float(lcb_z) * se_gain

    return {
        "n": float(n),
        "mean_gain": mean_gain,
        "std_gain": std_gain,
        "se_gain": se_gain,
        "lcb_gain": lcb_gain,
        "positive_rate": float((gain > 0.0).double().mean().item()),
    }


def topk_softmax_weights(
    distances: torch.Tensor,
    *,
    topk: int = 3,
    temperature: float = 0.5,
    exclude_index: Optional[int] = None,
) -> torch.Tensor:
    """Turn one target's distances into sparse, normalized peer weights."""

    values = torch.as_tensor(distances, dtype=torch.float64).reshape(-1)
    if values.numel() == 0:
        raise ValueError("distances must be non-empty")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    values = values.clone()
    values[~torch.isfinite(values)] = float("inf")
    if exclude_index is not None and 0 <= int(exclude_index) < values.numel():
        values[int(exclude_index)] = float("inf")

    candidate_indices = torch.where(torch.isfinite(values))[0]
    if candidate_indices.numel() == 0:
        return torch.zeros_like(values, dtype=torch.float32)
    k = min(max(1, int(topk)), int(candidate_indices.numel()))
    selected_local = torch.topk(
        -values[candidate_indices],
        k=k,
        largest=True,
    ).indices
    selected = candidate_indices[selected_local]
    logits = -values[selected] / float(temperature)
    selected_weights = torch.softmax(logits, dim=0)
    result = torch.zeros_like(values)
    result[selected] = selected_weights
    return result.to(torch.float32)


def add_self_anchor(
    peer_weights: torch.Tensor,
    *,
    target_index: int,
    self_anchor: float = 0.2,
    eps: float = 1e-12,
) -> torch.Tensor:
    if not 0.0 <= self_anchor <= 1.0:
        raise ValueError("self_anchor must be in [0,1]")
    weights = torch.as_tensor(peer_weights, dtype=torch.float32).reshape(-1).clone()
    if not 0 <= int(target_index) < weights.numel():
        raise ValueError("target_index is out of range")
    weights[int(target_index)] = 0.0
    total = float(weights.sum().item())
    if total <= eps:
        weights.zero_()
    else:
        weights = weights / total
    weights = (1.0 - float(self_anchor)) * weights
    weights[int(target_index)] = float(self_anchor)
    return weights / weights.sum().clamp_min(eps)


def limit_l1_change(
    previous: torch.Tensor,
    proposed: torch.Tensor,
    *,
    max_l1_change: float = 0.2,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Interpolate toward proposed so each row changes by at most the limit."""

    old = torch.as_tensor(previous, dtype=torch.float32)
    new = torch.as_tensor(proposed, dtype=torch.float32)
    if old.shape != new.shape:
        raise ValueError("previous and proposed routes have different shapes")
    if max_l1_change <= 0.0:
        return old.clone()

    delta = new - old
    if delta.ndim == 1:
        norm = float(delta.abs().sum().item())
        factor = 1.0 if norm <= max_l1_change else max_l1_change / max(norm, eps)
        output = old + factor * delta
        return output / output.sum().clamp_min(eps)

    norms = delta.abs().sum(dim=1, keepdim=True)
    factors = torch.clamp(float(max_l1_change) / norms.clamp_min(eps), max=1.0)
    output = old + factors * delta
    return output / output.sum(dim=1, keepdim=True).clamp_min(eps)


def route_entropy(weights: torch.Tensor, *, eps: float = 1e-12) -> float:
    values = torch.as_tensor(weights, dtype=torch.float64).reshape(-1)
    values = values[values > 0.0]
    if values.numel() == 0:
        return 0.0
    return float((-(values * torch.log(values + eps)).sum()).item())


def effective_neighbor_count(weights: torch.Tensor, *, eps: float = 1e-12) -> float:
    values = torch.as_tensor(weights, dtype=torch.float64).reshape(-1)
    denominator = float(values.square().sum().item())
    return 0.0 if denominator <= eps else float(1.0 / denominator)
