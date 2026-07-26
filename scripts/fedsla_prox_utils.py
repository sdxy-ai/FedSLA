#!/usr/bin/env python3
"""Utilities for proximal-stabilized FedSLA-XN."""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple
import torch

TensorState = Mapping[str, torch.Tensor]


def clone_state(state: TensorState) -> Dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in state.items()}


def squared_state_distance(left: TensorState, right: TensorState) -> float:
    if set(left) != set(right):
        raise ValueError('state keys differ')
    return float(sum(
        torch.sum((left[key].detach().cpu().to(torch.float64)
                   - right[key].detach().cpu().to(torch.float64)) ** 2)
        for key in left
    ))


def state_l2_norm(state: TensorState) -> float:
    return float(sum(
        torch.sum(value.detach().cpu().to(torch.float64) ** 2)
        for value in state.values()
    ).sqrt())


def resolve_shared_parameters(
    model: torch.nn.Module,
    anchor_state: TensorState,
) -> Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]]:
    """Map shared_state keys to trainable named parameters robustly."""
    named = dict(model.named_parameters())
    result: Dict[str, Tuple[torch.nn.Parameter, torch.Tensor]] = {}
    for key, anchor in anchor_state.items():
        candidates = []
        if key in named:
            candidates = [key]
        else:
            cleaned = key.removeprefix('module.')
            if cleaned in named:
                candidates = [cleaned]
            else:
                candidates = [name for name in named if name.endswith(cleaned)]
        candidates = [name for name in candidates if named[name].requires_grad]
        if len(candidates) == 0:
            # shared_state may contain non-trainable buffers; ignore them.
            continue
        if len(candidates) != 1:
            raise RuntimeError(f'ambiguous shared parameter mapping for {key}: {candidates}')
        name = candidates[0]
        parameter = named[name]
        result[key] = (
            parameter,
            anchor.detach().to(device=parameter.device, dtype=parameter.dtype).clone(),
        )
    if not result:
        raise RuntimeError('no trainable shared-core parameters resolved')
    return result


def differentiable_prox_squared(
    shared: Mapping[str, Tuple[torch.nn.Parameter, torch.Tensor]],
) -> torch.Tensor:
    first = next(iter(shared.values()))[0]
    total = torch.zeros((), device=first.device, dtype=first.dtype)
    for parameter, anchor in shared.values():
        total = total + torch.sum((parameter - anchor) ** 2)
    return total


def finite_mean(values: Iterable[float]) -> float:
    resolved = [float(value) for value in values]
    return sum(resolved) / len(resolved) if resolved else 0.0
