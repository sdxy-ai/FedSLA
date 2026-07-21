from __future__ import annotations

from typing import List, Sequence, Tuple

import torch


def pairwise_order_agreement(
    updates: Sequence[torch.Tensor],
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not updates:
        raise ValueError("updates cannot be empty")
    tensors = [
        torch.as_tensor(value).detach().cpu().float()
        for value in updates
    ]
    shape = tuple(tensors[0].shape)
    if len(shape) != 2:
        raise ValueError("Expected [order, channel] updates")
    if any(tuple(value.shape) != shape for value in tensors):
        raise ValueError("Update shapes differ across clients")

    order_count = shape[0]
    mean_cos = torch.zeros(order_count, dtype=torch.float32)
    negative_rate = torch.zeros(order_count, dtype=torch.float32)
    pair_count = torch.zeros(order_count, dtype=torch.float32)

    for order in range(order_count):
        cosines: List[float] = []
        for left in range(len(tensors)):
            a = tensors[left][order].reshape(-1)
            a_norm = float(torch.linalg.vector_norm(a).item())
            if a_norm <= eps:
                continue
            for right in range(left + 1, len(tensors)):
                b = tensors[right][order].reshape(-1)
                b_norm = float(torch.linalg.vector_norm(b).item())
                if b_norm <= eps:
                    continue
                value = float(
                    torch.dot(a, b).item()
                    / max(float(eps), a_norm * b_norm)
                )
                cosines.append(max(-1.0, min(1.0, value)))
        if cosines:
            values = torch.tensor(cosines, dtype=torch.float32)
            mean_cos[order] = values.mean()
            negative_rate[order] = (values < 0.0).float().mean()
            pair_count[order] = float(len(cosines))
    return mean_cos, negative_rate, pair_count


def map_agreement_to_share(
    ema: torch.Tensor,
    threshold: float,
    temperature: float,
    floor: float,
) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    values = torch.sigmoid(
        (ema.float() - float(threshold))
        / float(temperature)
    )
    return torch.clamp(values, min=float(floor), max=1.0)
