from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch


TensorState = Dict[str, torch.Tensor]


def cpu_clone_state(state: Mapping[str, torch.Tensor]) -> TensorState:
    return {
        str(name): value.detach().cpu().clone()
        for name, value in state.items()
    }


def parse_csv_floats(raw: str) -> Tuple[float, ...]:
    values: List[float] = []
    for token in str(raw).split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    if not values:
        raise ValueError("Expected at least one float")
    return tuple(values)


def response_to_low_rank_factors(
    response: torch.Tensor,
    rank: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Approximate a bounded response C=tanh(UV) by rank-r factors."""
    matrix = torch.as_tensor(response, dtype=torch.float32)
    if matrix.ndim != 2:
        raise ValueError("response must be a matrix")
    if rank < 1 or rank > min(matrix.shape):
        raise ValueError("invalid factorization rank")

    clipped = matrix.clamp(
        min=-1.0 + float(eps),
        max=1.0 - float(eps),
    )
    latent = torch.atanh(clipped)
    left, singular, right_h = torch.linalg.svd(
        latent,
        full_matrices=False,
    )
    used = min(int(rank), int(singular.numel()))
    root = torch.sqrt(singular[:used].clamp_min(0.0))
    order_factors = left[:, :used] * root.unsqueeze(0)
    channel_factors = root.unsqueeze(1) * right_h[:used, :]

    if used < rank:
        order_factors = torch.cat(
            [
                order_factors,
                torch.zeros(
                    matrix.shape[0],
                    rank - used,
                    dtype=matrix.dtype,
                ),
            ],
            dim=1,
        )
        channel_factors = torch.cat(
            [
                channel_factors,
                torch.zeros(
                    rank - used,
                    matrix.shape[1],
                    dtype=matrix.dtype,
                ),
            ],
            dim=0,
        )
    return order_factors, channel_factors


@torch.no_grad()
def load_response_matrix(model, response: torch.Tensor) -> None:
    readout = getattr(model, "spectral_readout", None)
    if readout is None:
        raise RuntimeError("Model exposes no spectral_readout")
    target = torch.as_tensor(response, dtype=torch.float32)
    expected = (
        int(readout.order_count) - 1,
        int(readout.hidden_dim),
    )
    if tuple(target.shape) != expected:
        raise ValueError(
            f"Response shape mismatch: got={tuple(target.shape)} "
            f"expected={expected}"
        )
    order, channel = response_to_low_rank_factors(
        target,
        rank=int(readout.rank),
    )
    readout.order_factors.copy_(
        order.to(
            device=readout.order_factors.device,
            dtype=readout.order_factors.dtype,
        )
    )
    readout.channel_factors.copy_(
        channel.to(
            device=readout.channel_factors.device,
            dtype=readout.channel_factors.dtype,
        )
    )


@torch.no_grad()
def zero_response_matrix(model) -> None:
    readout = getattr(model, "spectral_readout", None)
    if readout is None:
        return
    readout.channel_factors.zero_()


@torch.no_grad()
def random_response_matrix(
    model,
    seed: int,
    std: float = 0.02,
) -> torch.Tensor:
    if std <= 0.0:
        raise ValueError("std must be positive")
    readout = getattr(model, "spectral_readout", None)
    if readout is None:
        raise RuntimeError("Model exposes no spectral_readout")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    response = torch.randn(
        int(readout.order_count) - 1,
        int(readout.hidden_dim),
        generator=generator,
        dtype=torch.float32,
    ) * float(std)
    response = response.clamp(-0.25, 0.25)
    load_response_matrix(model, response)
    return response


def standardized_distances(
    target: torch.Tensor,
    sources: Sequence[torch.Tensor],
    eps: float = 1e-8,
) -> torch.Tensor:
    if not sources:
        raise ValueError("No source descriptors")
    matrix = torch.stack(
        [torch.as_tensor(value, dtype=torch.float32) for value in sources],
        dim=0,
    )
    target = torch.as_tensor(target, dtype=torch.float32).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[1] != target.numel():
        raise ValueError("Descriptor dimensions do not match")
    mean = matrix.mean(dim=0)
    std = matrix.std(dim=0, unbiased=False).clamp_min(float(eps))
    source_z = (matrix - mean) / std
    target_z = (target - mean) / std
    return torch.linalg.vector_norm(
        source_z - target_z.unsqueeze(0),
        dim=1,
    )


def average_response(entries: Sequence[Mapping[str, object]], key: str) -> torch.Tensor:
    values = [
        torch.as_tensor(entry[key], dtype=torch.float32)
        for entry in entries
        if key in entry
    ]
    if not values:
        raise ValueError(f"No source response under key={key}")
    shape = tuple(values[0].shape)
    if any(tuple(value.shape) != shape for value in values):
        raise ValueError("Source response shapes differ")
    return torch.stack(values, dim=0).mean(dim=0)


def metric_value(result: Mapping[str, object], metric: str, split: str) -> float:
    candidates = (
        f"{metric}_{split}",
        f"{split}_{metric}",
        f"current_{split}_{metric}",
    )
    for name in candidates:
        if name in result:
            value = result[name]
            if torch.is_tensor(value):
                return float(value.detach().cpu().item())
            return float(value)
    return float("nan")


def safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def stable_entropy(probabilities: torch.Tensor, eps: float = 1e-12) -> float:
    values = torch.as_tensor(probabilities, dtype=torch.float32)
    values = values / values.sum().clamp_min(float(eps))
    return float(
        -(values * torch.log(values.clamp_min(float(eps)))).sum().item()
    )
