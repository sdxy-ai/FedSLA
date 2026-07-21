from __future__ import annotations

from typing import Sequence, Tuple
import torch


def parse_layer_indices(placement: str, num_layers: int) -> Tuple[int, ...]:
    placement = str(placement).strip().lower()
    if num_layers < 1:
        raise ValueError("num_layers must be positive")
    if placement in {"readout", "none"}:
        return ()
    if placement == "layer1":
        return (0,)
    if placement == "layer2":
        if num_layers < 2:
            raise ValueError("layer2 requires num_layers >= 2")
        return (1,)
    if placement in {"all", "all_readout", "mlp_all"}:
        return tuple(range(num_layers))
    if placement.startswith("layers:"):
        values = []
        for token in placement.split(":", 1)[1].split(","):
            token = token.strip()
            if not token:
                continue
            index = int(token) - 1
            if not 0 <= index < num_layers:
                raise ValueError(
                    f"Layer {index + 1} is outside [1,{num_layers}]"
                )
            values.append(index)
        if not values:
            raise ValueError("Custom layer placement is empty")
        return tuple(sorted(set(values)))
    raise ValueError(
        "PSA_PLACEMENT must be readout, layer1, layer2, all, "
        "all_readout, mlp_all, or layers:1,2,..."
    )


def placement_uses_readout(placement: str) -> bool:
    return str(placement).strip().lower() in {"readout", "all_readout"}


def placement_adapter_kind(placement: str, explicit_kind: str) -> str:
    if str(placement).strip().lower() == "mlp_all":
        return "mlp"
    kind = str(explicit_kind).strip().lower()
    if kind not in {"spectral", "mlp"}:
        raise ValueError("PSA_ADAPTER_KIND must be spectral or mlp")
    return kind


def normalized_order_energy(
    basis: Sequence[torch.Tensor],
    eps: float = 1e-12,
) -> torch.Tensor:
    if not basis:
        raise ValueError("basis must not be empty")
    values = torch.stack(
        [torch.linalg.vector_norm(item.detach().float()) for item in basis]
    )
    return values / values.sum().clamp_min(eps)


def total_variation_distance(
    left: torch.Tensor,
    right: torch.Tensor,
) -> float:
    left = left.detach().float().reshape(-1)
    right = right.detach().float().reshape(-1)
    if left.numel() != right.numel():
        raise ValueError("Energy vectors must have the same length")
    return float(0.5 * torch.abs(left - right).sum().item())
