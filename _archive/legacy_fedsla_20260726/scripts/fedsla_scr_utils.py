#!/usr/bin/env python3
"""Structure-spectral compatibility utilities for FedSLA-SCR."""
from __future__ import annotations
import math
from typing import Dict, List, Mapping, Sequence, Tuple
import torch

TensorState = Dict[str, torch.Tensor]


def clone_state(state: Mapping[str, torch.Tensor]) -> TensorState:
    return {name: value.detach().cpu().clone() for name, value in state.items()}


def validate_states(states: Sequence[Mapping[str, torch.Tensor]]) -> Tuple[str, ...]:
    if not states:
        raise ValueError('states must not be empty')
    keys = tuple(sorted(states[0]))
    expected = set(keys)
    for index, state in enumerate(states):
        if set(state) != expected:
            raise RuntimeError(f'state {index} keys differ')
        for name in keys:
            if state[name].shape != states[0][name].shape:
                raise RuntimeError(f'shape mismatch for {name}')
    return keys


def aggregate_states(states: Sequence[Mapping[str, torch.Tensor]], weights: Sequence[float] | torch.Tensor) -> TensorState:
    keys = validate_states(states)
    weight = torch.as_tensor(weights, dtype=torch.float64).reshape(-1)
    if weight.numel() != len(states):
        raise ValueError('weights and states differ in length')
    if bool((weight < -1e-12).any()):
        raise ValueError('weights must be non-negative')
    weight = weight / weight.sum().clamp_min(1e-12)
    result: TensorState = {}
    for name in keys:
        reference = states[0][name]
        value = torch.zeros_like(reference, dtype=torch.float64, device='cpu')
        for coefficient, state in zip(weight.tolist(), states):
            value.add_(state[name].detach().cpu().to(torch.float64), alpha=float(coefficient))
        result[name] = value.to(reference.dtype)
    return result


def normalized_adjacency_operator(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    from torch_geometric.nn.conv.gcn_conv import gcn_norm
    edge_index = edge_index.detach().cpu()
    if edge_index.numel() == 0:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0,), dtype=torch.float64),
            (num_nodes, num_nodes), dtype=torch.float64,
        ).coalesce()
    normalized_edge_index, edge_weight = gcn_norm(
        edge_index=edge_index, edge_weight=None, num_nodes=num_nodes,
        improved=False, add_self_loops=False, flow='source_to_target', dtype=torch.float64,
    )
    source, target = normalized_edge_index[0], normalized_edge_index[1]
    sparse_index = torch.stack([target, source], dim=0)
    return torch.sparse_coo_tensor(
        sparse_index, edge_weight, (num_nodes, num_nodes), dtype=torch.float64,
    ).coalesce()


def estimate_chebyshev_moments(edge_index: torch.Tensor, num_nodes: int, *, degree: int, probes: int, seed: int) -> torch.Tensor:
    """Estimate trace moments of T_k(L-I)=T_k(-A_norm)."""
    if num_nodes <= 0 or degree < 2 or probes <= 0:
        raise ValueError('invalid spectral-summary arguments')
    adjacency = normalized_adjacency_operator(edge_index, num_nodes)
    generator = torch.Generator(device='cpu')
    generator.manual_seed(int(seed))
    bits = torch.randint(0, 2, (num_nodes, probes), generator=generator, dtype=torch.int64)
    z = bits.to(torch.float64).mul_(2.0).sub_(1.0)

    def multiply(value: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(value) if adjacency._nnz() == 0 else -torch.sparse.mm(adjacency, value)

    moments = []
    previous = z
    moments.append(torch.mean(torch.sum(z * previous, dim=0) / float(num_nodes)))
    current = multiply(z)
    moments.append(torch.mean(torch.sum(z * current, dim=0) / float(num_nodes)))
    for _ in range(2, degree):
        following = 2.0 * multiply(current) - previous
        moments.append(torch.mean(torch.sum(z * following, dim=0) / float(num_nodes)))
        previous, current = current, following
    result = torch.stack(moments)
    result[0] = 1.0
    return result


def moments_to_spectral_histogram(moments: torch.Tensor, *, bands: int, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
    if moments.ndim != 1 or moments.numel() < 2 or bands < 3:
        raise ValueError('invalid moment histogram arguments')
    degree = int(moments.numel())
    centers = (torch.arange(bands, dtype=torch.float64) + 0.5) / bands
    x = 2.0 * centers - 1.0
    basis = [torch.ones_like(x), x]
    for _ in range(2, degree):
        basis.append(2.0 * x * basis[-1] - basis[-2])
    basis = torch.stack(basis, dim=0)
    damping = 1.0 - torch.arange(degree, dtype=torch.float64) / float(degree)
    series = damping[0] * moments[0] * basis[0]
    series = series + 2.0 * torch.sum(damping[1:, None] * moments[1:, None] * basis[1:], dim=0)
    density = (series / (math.pi * torch.sqrt((1.0 - x*x).clamp_min(eps)))).clamp_min(0.0)
    if not torch.isfinite(density).all() or float(density.sum()) <= eps:
        density = torch.ones_like(density)
    return centers, density / density.sum()


def spectral_summary(data, *, degree: int, bands: int, probes: int, seed: int):
    moments = estimate_chebyshev_moments(data.edge_index, int(data.num_nodes), degree=degree, probes=probes, seed=seed)
    centers, histogram = moments_to_spectral_histogram(moments, bands=bands)
    entropy = float(-(histogram * torch.log(histogram.clamp_min(1e-12))).sum() / math.log(histogram.numel()))
    return {
        'moments': moments,
        'centers': centers,
        'histogram': histogram,
        'entropy': entropy,
        'centroid': float(torch.dot(histogram, centers)),
        'low_mass': float(histogram[centers <= 1.0/3.0].sum()),
        'high_mass': float(histogram[centers >= 2.0/3.0].sum()),
    }


def jensen_shannon_matrix(histograms: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if histograms.ndim != 2:
        raise ValueError('histograms must have shape [clients,bands]')
    value = histograms.to(torch.float64).clamp_min(eps)
    value = value / value.sum(dim=1, keepdim=True)
    left, right = value[:, None, :], value[None, :, :]
    middle = 0.5 * (left + right)
    result = 0.5 * torch.sum(left * (torch.log(left)-torch.log(middle)), dim=2)
    result += 0.5 * torch.sum(right * (torch.log(right)-torch.log(middle)), dim=2)
    result.fill_diagonal_(0.0)
    return result.clamp_min(0.0)


def sample_prior(sample_counts: Sequence[float]) -> torch.Tensor:
    counts = torch.as_tensor(sample_counts, dtype=torch.float64)
    if counts.ndim != 1 or counts.numel() == 0 or bool((counts < 0).any()):
        raise ValueError('invalid sample counts')
    return counts / counts.sum().clamp_min(1e-12)


def build_spectral_route(histograms: torch.Tensor, sample_counts: Sequence[float], *, temperature: float, topk: int, mix_strength: float):
    if temperature <= 0.0 or not 0.0 <= mix_strength <= 1.0:
        raise ValueError('invalid route arguments')
    n = histograms.size(0)
    prior = sample_prior(sample_counts)
    jsd = jensen_shannon_matrix(histograms)
    compatibility = torch.exp(-jsd / float(temperature))
    resolved_topk = n if topk <= 0 else min(int(topk), n)
    rows: List[torch.Tensor] = []
    for target in range(n):
        if resolved_topk >= n:
            mask = torch.ones(n, dtype=torch.bool)
        else:
            selected = torch.topk(compatibility[target], k=resolved_topk).indices
            if target not in selected.tolist():
                selected[-1] = target
            mask = torch.zeros(n, dtype=torch.bool)
            mask[selected] = True
        raw = prior * compatibility[target] * mask.to(torch.float64)
        if float(raw.sum()) <= 1e-12:
            raw = prior.clone()
        rows.append(raw / raw.sum())
    route = torch.stack(rows)
    mixed = (1.0-float(mix_strength))*prior.unsqueeze(0) + float(mix_strength)*route
    mixed = mixed / mixed.sum(dim=1, keepdim=True)
    return {'prior': prior, 'jsd': jsd, 'compatibility': compatibility, 'route': route, 'mixed_route': mixed}


def route_statistics(weights: torch.Tensor, target: int):
    row = weights[target].to(torch.float64)
    positive = row[row > 1e-12]
    entropy = float(-(positive * torch.log(positive)).sum())
    return {
        'self_weight': float(row[target]),
        'off_diagonal_mass': float(1.0-row[target]),
        'effective_neighbors': float(1.0/torch.sum(row*row).clamp_min(1e-12)),
        'normalized_entropy': entropy/math.log(row.numel()) if row.numel()>1 else 0.0,
        'positive_edge_count': float((row>1e-12).sum()),
    }
