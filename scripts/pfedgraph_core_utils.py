#!/usr/bin/env python3
"""Pure utilities for the pFedGraph-Core baseline.

No dataset labels, validation metrics, or test metrics enter these functions.
The inferred collaboration graph depends only on:
1. uploaded same-shaped shared-core tensors;
2. the common initial or incoming shared-core reference;
3. local training sample counts;
4. the graph strength alpha.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch


TensorState = Dict[str, torch.Tensor]


def clone_state(
    state: Mapping[str, torch.Tensor],
) -> TensorState:
    return {
        name: value.detach().cpu().clone()
        for name, value in state.items()
    }


def validate_state_collection(
    states: Sequence[Mapping[str, torch.Tensor]],
) -> Tuple[str, ...]:
    if not states:
        raise ValueError("state collection must not be empty")
    keys = tuple(sorted(states[0]))
    key_set = set(keys)
    for index, state in enumerate(states):
        if set(state) != key_set:
            missing = sorted(key_set - set(state))
            extra = sorted(set(state) - key_set)
            raise RuntimeError(
                f"state {index} keys differ: "
                f"missing={missing}, extra={extra}"
            )
        for name in keys:
            reference = states[0][name]
            value = state[name]
            if value.shape != reference.shape:
                raise RuntimeError(
                    f"shape mismatch for {name}: "
                    f"{tuple(value.shape)} vs "
                    f"{tuple(reference.shape)}"
                )
    return keys


def flatten_state(
    state: Mapping[str, torch.Tensor],
    *,
    keys: Sequence[str] | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    resolved = tuple(sorted(state)) if keys is None else tuple(keys)
    if not resolved:
        raise ValueError("state must contain at least one tensor")
    return torch.cat(
        [
            state[name]
            .detach()
            .cpu()
            .reshape(-1)
            .to(dtype=dtype)
            for name in resolved
        ],
        dim=0,
    )


def subtract_states(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
) -> TensorState:
    keys = validate_state_collection([left, right])
    return {
        name: (
            left[name].detach().cpu().to(torch.float64)
            - right[name].detach().cpu().to(torch.float64)
        )
        for name in keys
    }


def state_vectors(
    uploaded_states: Sequence[Mapping[str, torch.Tensor]],
    *,
    similarity_source: str,
    initial_state: Mapping[str, torch.Tensor],
    incoming_states: Sequence[Mapping[str, torch.Tensor]],
) -> torch.Tensor:
    keys = validate_state_collection(uploaded_states)
    validate_state_collection([initial_state, *uploaded_states])
    validate_state_collection(incoming_states)
    if len(incoming_states) != len(uploaded_states):
        raise ValueError(
            "incoming_states and uploaded_states must have equal length"
        )

    vectors: List[torch.Tensor] = []
    for index, upload in enumerate(uploaded_states):
        if similarity_source == "parameters":
            state = upload
        elif similarity_source == "delta_initial":
            state = subtract_states(upload, initial_state)
        elif similarity_source == "delta_incoming":
            state = subtract_states(upload, incoming_states[index])
        else:
            raise ValueError(
                "similarity_source must be one of "
                "{parameters,delta_initial,delta_incoming}"
            )
        vectors.append(flatten_state(state, keys=keys))
    return torch.stack(vectors, dim=0)


def cosine_similarity_matrix(
    vectors: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    if vectors.ndim != 2:
        raise ValueError("vectors must have shape [clients, parameters]")
    vectors = vectors.to(torch.float64)
    norms = torch.linalg.vector_norm(vectors, dim=1)
    normalized = vectors / norms.clamp_min(eps).unsqueeze(1)
    similarity = normalized @ normalized.T
    similarity = similarity.clamp(-1.0, 1.0)

    # A zero update has undefined cosine with itself. Treat self-similarity as
    # one while its similarities to other clients remain zero.
    diagonal = torch.arange(vectors.size(0))
    similarity[diagonal, diagonal] = 1.0
    return similarity


def project_probability_simplex(
    vector: torch.Tensor,
) -> torch.Tensor:
    """Euclidean projection onto {x >= 0, sum(x)=1}."""
    if vector.ndim != 1:
        raise ValueError("vector must be one-dimensional")
    if vector.numel() == 0:
        raise ValueError("vector must not be empty")

    value = vector.to(torch.float64)
    sorted_value, _ = torch.sort(value, descending=True)
    cumulative = torch.cumsum(sorted_value, dim=0) - 1.0
    indices = torch.arange(
        1,
        value.numel() + 1,
        dtype=torch.float64,
        device=value.device,
    )
    positive = sorted_value - cumulative / indices > 0.0
    if not bool(positive.any()):
        return torch.full_like(value, 1.0 / value.numel())
    rho = int(torch.nonzero(positive, as_tuple=False)[-1])
    threshold = cumulative[rho] / float(rho + 1)
    projected = torch.clamp(value - threshold, min=0.0)
    total = projected.sum()
    if not torch.isfinite(total) or float(total) <= 0.0:
        return torch.full_like(value, 1.0 / value.numel())
    return projected / total


def sample_size_prior(
    sample_counts: Sequence[float],
) -> torch.Tensor:
    counts = torch.tensor(sample_counts, dtype=torch.float64)
    if counts.ndim != 1 or counts.numel() == 0:
        raise ValueError("sample_counts must be a non-empty vector")
    if bool((counts < 0.0).any()):
        raise ValueError("sample_counts must be non-negative")
    total = counts.sum()
    if not torch.isfinite(total) or float(total) <= 0.0:
        raise ValueError("sample_counts must have a positive finite sum")
    return counts / total


def infer_collaboration_graph(
    similarity: torch.Tensor,
    sample_counts: Sequence[float],
    *,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve pFedGraph's row-wise quadratic program exactly.

    Paper objective for target i:
        min_w ||w-p||_2^2 - alpha * <w, s_i>
        s.t. w >= 0, sum(w)=1

    This is equivalent to projecting:
        p + (alpha / 2) * s_i
    onto the probability simplex.
    """
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    if similarity.ndim != 2:
        raise ValueError("similarity must be a matrix")
    if similarity.size(0) != similarity.size(1):
        raise ValueError("similarity must be square")
    prior = sample_size_prior(sample_counts)
    if similarity.size(0) != prior.numel():
        raise ValueError("similarity size and sample count differ")

    if alpha == 0.0:
        graph = prior.unsqueeze(0).repeat(prior.numel(), 1)
        return graph, prior

    rows = [
        project_probability_simplex(
            prior + 0.5 * float(alpha) * similarity[index]
        )
        for index in range(similarity.size(0))
    ]
    graph = torch.stack(rows, dim=0)
    return graph, prior


def aggregate_states(
    states: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float] | torch.Tensor,
) -> TensorState:
    keys = validate_state_collection(states)
    weight_tensor = torch.as_tensor(
        weights,
        dtype=torch.float64,
    ).reshape(-1)
    if weight_tensor.numel() != len(states):
        raise ValueError("number of weights and states differs")
    if bool((weight_tensor < -1e-12).any()):
        raise ValueError("aggregation weights must be non-negative")
    total = weight_tensor.sum()
    if not torch.isfinite(total) or float(total) <= 0.0:
        raise ValueError("aggregation weights must sum to a positive value")
    normalized = weight_tensor / total

    result: TensorState = {}
    for name in keys:
        reference = states[0][name]
        accumulator = torch.zeros_like(
            reference,
            dtype=torch.float64,
            device="cpu",
        )
        for weight, state in zip(normalized.tolist(), states):
            accumulator.add_(
                state[name].detach().cpu().to(torch.float64),
                alpha=float(weight),
            )
        result[name] = accumulator.to(dtype=reference.dtype)
    return result


def build_personalized_aggregates(
    uploaded_states: Sequence[Mapping[str, torch.Tensor]],
    graph: torch.Tensor,
    *,
    raw_sample_counts_for_alpha_zero: Sequence[float] | None = None,
    alpha: float,
) -> List[TensorState]:
    if graph.shape != (
        len(uploaded_states),
        len(uploaded_states),
    ):
        raise ValueError("graph shape does not match uploaded states")

    # Use raw counts in the alpha=0 degeneration path so arithmetic exactly
    # matches the frozen Shared-Cheb weighted_average_states implementation.
    if alpha == 0.0:
        if raw_sample_counts_for_alpha_zero is None:
            raise ValueError(
                "raw sample counts are required for alpha=0"
            )
        common = aggregate_states(
            uploaded_states,
            raw_sample_counts_for_alpha_zero,
        )
        return [
            clone_state(common)
            for _ in range(len(uploaded_states))
        ]

    return [
        aggregate_states(uploaded_states, graph[target])
        for target in range(graph.size(0))
    ]


def normalized_entropy(
    weights: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> float:
    value = weights.to(torch.float64)
    positive = value[value > 0.0]
    entropy = float(
        -(positive * torch.log(positive.clamp_min(eps))).sum()
    )
    if value.numel() <= 1:
        return 0.0
    return entropy / math.log(value.numel())


def effective_neighbor_count(
    weights: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> float:
    denominator = float(
        torch.sum(weights.to(torch.float64) ** 2)
    )
    return 1.0 / max(denominator, eps)


def graph_row_statistics(
    weights: torch.Tensor,
    similarity: torch.Tensor,
    *,
    target: int,
    previous_weights: torch.Tensor | None = None,
) -> Dict[str, float]:
    row = weights[target].to(torch.float64)
    sim = similarity[target].to(torch.float64)
    top_source = int(torch.argmax(row))
    result = {
        "self_weight": float(row[target]),
        "max_weight": float(row.max()),
        "top_source": float(top_source),
        "off_diagonal_mass": float(1.0 - row[target]),
        "normalized_entropy": normalized_entropy(row),
        "effective_neighbors": effective_neighbor_count(row),
        "weighted_similarity": float(torch.dot(row, sim)),
        "positive_edge_count": float((row > 1e-12).sum()),
    }
    result["route_l1_change"] = (
        0.0
        if previous_weights is None
        else float(
            torch.sum(
                torch.abs(
                    row - previous_weights[target].to(torch.float64)
                )
            )
        )
    )
    return result
