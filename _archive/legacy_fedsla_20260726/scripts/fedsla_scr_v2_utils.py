#!/usr/bin/env python3
"""Task-aware spectral compatibility utilities for FedSLA-SCR-v2.

The v2 route multiplies two non-negative compatibilities:

    joint_ij = structure_ij * task_ij ** task_power

The task summary is a compact 2K distribution derived from the private signed
rank-1 spectral adapter. Positive and negative response energy are separated,
so the summary preserves whether a Chebyshev order is amplified or suppressed
without uploading the adapter factors themselves.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from scripts.fedsla_scr_utils import (
    TensorState,
    aggregate_states,
    clone_state,
    jensen_shannon_matrix,
    route_statistics,
    sample_prior,
)


def normalize_distribution(
    value: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return a finite non-negative L1-normalized distribution."""
    resolved = value.detach().cpu().to(torch.float64).reshape(-1)
    resolved = torch.nan_to_num(
        resolved,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).clamp_min(0.0)
    total = float(resolved.sum())
    if total <= eps:
        return torch.full_like(
            resolved,
            1.0 / float(max(1, resolved.numel())),
        )
    return resolved / resolved.sum()


def adapter_task_demand_summary(
    model: torch.nn.Module,
    *,
    effective_rank: int = 1,
    previous: Optional[torch.Tensor] = None,
    ema_decay: float = 0.8,
    eps: float = 1e-12,
) -> Dict[str, object]:
    """Extract a signed task-frequency demand summary from private adapters.

    For each shared spectral layer, let C in R^{K x d} be the signed adapter
    response. The uploadable summary is

        q = normalize([mean_c relu(C_kc), mean_c relu(-C_kc)]_k),

    yielding 2K non-negative values. Only q is returned for communication;
    adapter factors A/B and the full response matrix remain local.
    """
    if not 0.0 <= float(ema_decay) < 1.0:
        raise ValueError("ema_decay must be in [0,1)")

    positive: Optional[torch.Tensor] = None
    negative: Optional[torch.Tensor] = None
    layer_count = 0

    shared_layers = getattr(model, "shared_layers", None)
    if shared_layers is None:
        raise RuntimeError("model does not expose shared_layers")

    for layer in shared_layers:
        adapter = getattr(layer, "private_adapter", None)
        if adapter is None:
            continue
        response = adapter.response(effective_rank)
        response = response.detach().cpu().to(torch.float64)
        if response.ndim != 2:
            raise RuntimeError(
                "private adapter response must have shape [orders,channels]"
            )
        current_positive = torch.relu(response).mean(dim=1)
        current_negative = torch.relu(-response).mean(dim=1)
        if positive is None:
            positive = torch.zeros_like(current_positive)
            negative = torch.zeros_like(current_negative)
        if current_positive.shape != positive.shape:
            raise RuntimeError("adapter order counts differ across layers")
        positive += current_positive
        negative += current_negative
        layer_count += 1

    if positive is None or negative is None or layer_count == 0:
        raise RuntimeError("no private spectral adapter was found")

    positive /= float(layer_count)
    negative /= float(layer_count)
    raw = torch.cat([positive, negative], dim=0)
    raw_energy = float(raw.sum())
    informative = raw_energy > eps and bool(torch.isfinite(raw).all())
    current = normalize_distribution(raw, eps=eps)

    if previous is None or not informative:
        smoothed = current
        l1_change = 0.0 if previous is None else float(
            torch.sum(
                torch.abs(
                    current
                    - normalize_distribution(previous, eps=eps)
                )
            )
        )
    else:
        prior = normalize_distribution(previous, eps=eps)
        if prior.numel() != current.numel():
            raise RuntimeError("previous task summary has wrong length")
        smoothed = normalize_distribution(
            float(ema_decay) * prior
            + (1.0 - float(ema_decay)) * current,
            eps=eps,
        )
        l1_change = float(torch.sum(torch.abs(smoothed - prior)))

    order_count = int(positive.numel())
    positive_mass = float(smoothed[:order_count].sum())
    negative_mass = float(smoothed[order_count:].sum())
    entropy = float(
        -(
            smoothed
            * torch.log(smoothed.clamp_min(eps))
        ).sum()
        / math.log(max(2, smoothed.numel()))
    )

    order_axis = torch.arange(
        order_count,
        dtype=torch.float64,
    )
    order_energy = (
        smoothed[:order_count]
        + smoothed[order_count:]
    )
    centroid = float(
        torch.dot(order_energy, order_axis)
        / max(1.0, float(order_count - 1))
    )

    return {
        "summary": smoothed,
        "current_summary": current,
        "informative": bool(informative),
        "raw_energy": raw_energy,
        "positive_mass": positive_mass,
        "negative_mass": negative_mass,
        "entropy": entropy,
        "order_centroid": centroid,
        "l1_change": l1_change,
        "upload_floats": int(smoothed.numel()),
    }


def adaptive_task_temperature(
    task_jsd: torch.Tensor,
    *,
    scale: float = 1.0,
    minimum: float = 1e-4,
) -> Tuple[float, float]:
    """Use median off-diagonal task JSD as a self-calibrated temperature."""
    if task_jsd.ndim != 2 or task_jsd.size(0) != task_jsd.size(1):
        raise ValueError("task_jsd must be square")
    if scale <= 0.0 or minimum <= 0.0:
        raise ValueError("temperature scale/minimum must be positive")
    count = int(task_jsd.size(0))
    mask = ~torch.eye(count, dtype=torch.bool)
    values = task_jsd[mask]
    median = float(torch.median(values)) if values.numel() else 0.0
    temperature = max(float(minimum), float(scale) * median)
    return temperature, median


def _topk_route_from_compatibility(
    compatibility: torch.Tensor,
    sample_counts: Sequence[float],
    *,
    topk: int,
    mix_strength: float,
) -> Dict[str, torch.Tensor]:
    if compatibility.ndim != 2:
        raise ValueError("compatibility must have shape [clients,clients]")
    if compatibility.size(0) != compatibility.size(1):
        raise ValueError("compatibility must be square")
    if not 0.0 <= float(mix_strength) <= 1.0:
        raise ValueError("mix_strength must be in [0,1]")

    client_count = int(compatibility.size(0))
    prior = sample_prior(sample_counts)
    if prior.numel() != client_count:
        raise ValueError("sample count length differs from clients")

    resolved_topk = (
        client_count
        if int(topk) <= 0
        else min(int(topk), client_count)
    )
    route_rows: List[torch.Tensor] = []

    for target in range(client_count):
        if resolved_topk >= client_count:
            mask = torch.ones(client_count, dtype=torch.bool)
        else:
            selected = torch.topk(
                compatibility[target],
                k=resolved_topk,
            ).indices.clone()
            if target not in selected.tolist():
                selected[-1] = target
            mask = torch.zeros(client_count, dtype=torch.bool)
            mask[selected] = True

        raw = (
            prior
            * compatibility[target].to(torch.float64)
            * mask.to(torch.float64)
        )
        if float(raw.sum()) <= 1e-12:
            raw = prior.clone()
        route_rows.append(raw / raw.sum())

    route = torch.stack(route_rows, dim=0)
    mixed_route = (
        (1.0 - float(mix_strength)) * prior.unsqueeze(0)
        + float(mix_strength) * route
    )
    mixed_route = mixed_route / mixed_route.sum(
        dim=1,
        keepdim=True,
    )
    return {
        "prior": prior,
        "route": route,
        "mixed_route": mixed_route,
    }


def build_structure_task_route(
    structure_histograms: torch.Tensor,
    task_summaries: torch.Tensor,
    sample_counts: Sequence[float],
    *,
    structure_temperature: float,
    topk: int,
    mix_strength: float,
    task_power: float = 1.0,
    task_temperature_scale: float = 1.0,
    task_temperature_minimum: float = 1e-4,
    task_jsd_activation_threshold: float = 1e-6,
) -> Dict[str, object]:
    """Build multiplicatively fused structure-task collaboration routes."""
    if structure_temperature <= 0.0:
        raise ValueError("structure_temperature must be positive")
    if task_power < 0.0:
        raise ValueError("task_power must be non-negative")
    if structure_histograms.size(0) != task_summaries.size(0):
        raise ValueError("structure/task client counts differ")

    structure_jsd = jensen_shannon_matrix(structure_histograms)
    structure_compatibility = torch.exp(
        -structure_jsd / float(structure_temperature)
    )

    task_jsd = jensen_shannon_matrix(task_summaries)
    task_temperature, median_task_jsd = adaptive_task_temperature(
        task_jsd,
        scale=task_temperature_scale,
        minimum=task_temperature_minimum,
    )
    task_active = bool(
        float(task_power) > 0.0
        and median_task_jsd
        > float(task_jsd_activation_threshold)
    )
    if task_active:
        task_compatibility = torch.exp(
            -task_jsd / float(task_temperature)
        )
        fused_compatibility = (
            structure_compatibility
            * torch.pow(
                task_compatibility,
                float(task_power),
            )
        )
    else:
        task_compatibility = torch.ones_like(
            structure_compatibility
        )
        fused_compatibility = structure_compatibility.clone()

    fused = _topk_route_from_compatibility(
        fused_compatibility,
        sample_counts,
        topk=topk,
        mix_strength=mix_strength,
    )
    structure_only = _topk_route_from_compatibility(
        structure_compatibility,
        sample_counts,
        topk=topk,
        mix_strength=mix_strength,
    )

    mean_route_l1_from_structure = float(
        torch.mean(
            torch.sum(
                torch.abs(
                    fused["mixed_route"]
                    - structure_only["mixed_route"]
                ),
                dim=1,
            )
        )
    )

    return {
        "prior": fused["prior"],
        "structure_jsd": structure_jsd,
        "task_jsd": task_jsd,
        "structure_compatibility": structure_compatibility,
        "task_compatibility": task_compatibility,
        "joint_compatibility": fused_compatibility,
        "route": fused["route"],
        "mixed_route": fused["mixed_route"],
        "structure_only_route": structure_only["route"],
        "structure_only_mixed_route": structure_only[
            "mixed_route"
        ],
        "task_active": task_active,
        "task_temperature": task_temperature,
        "median_task_jsd": median_task_jsd,
        "mean_route_l1_from_structure": (
            mean_route_l1_from_structure
        ),
    }


__all__ = [
    "TensorState",
    "adapter_task_demand_summary",
    "adaptive_task_temperature",
    "aggregate_states",
    "build_structure_task_route",
    "clone_state",
    "normalize_distribution",
    "route_statistics",
]
