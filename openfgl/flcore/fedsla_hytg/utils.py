from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch


TensorState = Dict[str, torch.Tensor]


def clone_state(state: TensorState) -> TensorState:
    return {
        key: value.detach().clone()
        for key, value in state.items()
        if torch.is_tensor(value)
    }


def compatible_keys(states: Sequence[TensorState]) -> List[str]:
    if not states:
        return []

    common = set(states[0])
    for state in states[1:]:
        common &= set(state)

    output: List[str] = []
    for key in sorted(common):
        first = states[0][key]
        if not torch.is_tensor(first):
            continue
        shape = tuple(first.shape)
        if all(
            torch.is_tensor(state[key])
            and tuple(state[key].shape) == shape
            for state in states[1:]
        ):
            output.append(key)
    return output


def normalized_weights(
    sample_counts: Sequence[int],
    mode: str = "sample",
) -> List[float]:
    if not sample_counts:
        return []

    resolved = str(mode).strip().lower()
    if resolved == "uniform":
        value = 1.0 / float(len(sample_counts))
        return [value for _ in sample_counts]

    if resolved != "sample":
        raise ValueError(
            f"Unsupported aggregation mode: {mode}"
        )

    total = float(sum(int(value) for value in sample_counts))
    if total <= 0:
        raise ValueError("Sample-count sum must be positive")
    return [
        float(int(value)) / total
        for value in sample_counts
    ]


def weighted_average_states(
    states: Sequence[TensorState],
    sample_counts: Sequence[int],
    mode: str = "sample",
) -> TensorState:
    if len(states) != len(sample_counts):
        raise ValueError(
            "states and sample_counts must have equal length"
        )
    if not states:
        return {}

    keys = compatible_keys(states)
    if not keys:
        raise ValueError("No compatible state keys")

    weights = normalized_weights(sample_counts, mode)
    output: TensorState = {}

    for key in keys:
        first = states[0][key]
        if not torch.is_floating_point(first):
            output[key] = first.detach().clone()
            continue

        value = torch.zeros_like(first)
        for state, weight in zip(states, weights):
            value.add_(
                state[key].to(
                    device=value.device,
                    dtype=value.dtype,
                ),
                alpha=float(weight),
            )
        output[key] = value.detach().clone()

    return output


def flatten_state_delta(
    current: TensorState,
    reference: Optional[TensorState],
) -> torch.Tensor:
    if not reference:
        return torch.empty(0, dtype=torch.float32)

    parts: List[torch.Tensor] = []
    for key in sorted(set(current) & set(reference)):
        value = current[key]
        base = reference[key]
        if not (
            torch.is_tensor(value)
            and torch.is_tensor(base)
            and tuple(value.shape) == tuple(base.shape)
            and torch.is_floating_point(value)
        ):
            continue
        parts.append(
            (
                value.detach().float().cpu()
                - base.detach().float().cpu()
            ).reshape(-1)
        )

    if not parts:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(parts, dim=0)


def relative_update_norm(
    current: TensorState,
    reference: TensorState,
) -> float:
    delta = flatten_state_delta(current, reference)
    if delta.numel() == 0:
        return 0.0

    base_parts: List[torch.Tensor] = []
    for key in sorted(set(current) & set(reference)):
        value = current[key]
        base = reference[key]
        if not (
            torch.is_tensor(value)
            and torch.is_tensor(base)
            and tuple(value.shape) == tuple(base.shape)
            and torch.is_floating_point(value)
        ):
            continue
        base_parts.append(
            base.detach().float().cpu().reshape(-1)
        )

    if not base_parts:
        return float(torch.norm(delta, p=2).item())

    base_vector = torch.cat(base_parts, dim=0)
    return float(
        (
            torch.norm(delta, p=2)
            / (torch.norm(base_vector, p=2) + 1e-12)
        ).item()
    )


def spectral_update_signature(
    current: TensorState,
    reference: TensorState,
    layer_token: str = "conv2",
) -> torch.Tensor:
    token = str(layer_token).strip().lower()
    parts: List[torch.Tensor] = []

    for key in sorted(set(current) & set(reference)):
        lower = key.lower()
        if "theta_g" not in lower:
            continue
        if token not in {"", "all", "*"} and token not in lower:
            continue

        value = current[key].detach().float().cpu()
        base = reference[key].detach().float().cpu()
        if (
            tuple(value.shape) != tuple(base.shape)
            or value.dim() < 1
        ):
            continue

        delta = value - base
        order_delta = torch.norm(
            delta.reshape(delta.shape[0], -1),
            p=2,
            dim=1,
        )
        order_base = torch.norm(
            base.reshape(base.shape[0], -1),
            p=2,
            dim=1,
        )
        relative = order_delta / (order_base + 1e-12)
        parts.append(torch.log1p(relative))

    total = torch.tensor(
        [relative_update_norm(current, reference)],
        dtype=torch.float32,
    )

    if not parts:
        return total

    signature = torch.cat([total] + parts, dim=0).float()
    if not torch.isfinite(signature).all():
        raise RuntimeError(
            "Non-finite HyTG update signature"
        )
    return signature


def standardize_sequence(sequence: torch.Tensor) -> torch.Tensor:
    if sequence.dim() != 2:
        raise ValueError(
            "sequence must have shape [time, features]"
        )
    mean = sequence.mean(dim=0, keepdim=True)
    std = sequence.std(
        dim=0,
        unbiased=False,
        keepdim=True,
    )
    return (sequence - mean) / (std + 1e-8)


def vector_dtw_distance(
    sequence_a: torch.Tensor,
    sequence_b: torch.Tensor,
    standardize: bool = False,
) -> float:
    a = sequence_a.detach().float().cpu()
    b = sequence_b.detach().float().cpu()

    if a.dim() == 1:
        a = a.unsqueeze(1)
    if b.dim() == 1:
        b = b.unsqueeze(1)
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(
            "DTW sequences must be one- or two-dimensional"
        )
    if a.size(1) != b.size(1):
        raise ValueError(
            "DTW feature dimensions do not match"
        )

    if standardize:
        a = standardize_sequence(a)
        b = standardize_sequence(b)

    rows = int(a.size(0))
    cols = int(b.size(0))
    dp = torch.full(
        (rows + 1, cols + 1),
        float("inf"),
        dtype=torch.float64,
    )
    dp[0, 0] = 0.0

    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = torch.norm(
                a[i - 1] - b[j - 1],
                p=2,
            ).double()
            dp[i, j] = cost + torch.min(
                torch.stack(
                    [
                        dp[i - 1, j],
                        dp[i, j - 1],
                        dp[i - 1, j - 1],
                    ]
                )
            )

    return float(dp[rows, cols].item())


def pairwise_dtw(
    client_ids: Sequence[int],
    histories: Dict[int, List[torch.Tensor]],
    sequence_length: int,
    standardize: bool,
) -> np.ndarray:
    ids = [int(value) for value in client_ids]
    size = len(ids)
    distances = np.zeros((size, size), dtype=np.float64)

    for i in range(size):
        seq_i = torch.stack(
            histories[ids[i]][-sequence_length:],
            dim=0,
        )
        for j in range(i + 1, size):
            seq_j = torch.stack(
                histories[ids[j]][-sequence_length:],
                dim=0,
            )
            distance = vector_dtw_distance(
                seq_i,
                seq_j,
                standardize=standardize,
            )
            distances[i, j] = distance
            distances[j, i] = distance

    return distances


def split_cluster_min_cut(
    client_ids: Sequence[int],
    distances: np.ndarray,
    min_cluster_size: int,
) -> Optional[Tuple[List[int], List[int]]]:
    # Return a valid two-way split with an explicit size constraint.
    #
    # Stoer-Wagner often returns a singleton-vs-rest partition for complete
    # similarity graphs. The previous implementation rejected that result and
    # therefore never split the cluster. This version uses a normalized-
    # Laplacian spectral ordering and evaluates every valid cut point,
    # guaranteeing that both child clusters satisfy min_cluster_size.
    ids = [int(value) for value in client_ids]
    size = len(ids)
    minimum = int(min_cluster_size)

    if minimum < 1:
        raise ValueError(
            "min_cluster_size must be positive"
        )
    if size < 2 * minimum:
        return None
    if distances.shape != (size, size):
        raise ValueError(
            "Distance matrix shape does not match client_ids"
        )
    if not np.isfinite(distances).all():
        raise ValueError(
            "Distance matrix contains non-finite values"
        )

    symmetric = 0.5 * (
        distances.astype(np.float64)
        + distances.astype(np.float64).T
    )
    np.fill_diagonal(symmetric, 0.0)

    positive = symmetric[symmetric > 1e-12]
    if positive.size == 0:
        return None

    scale = float(np.median(positive))
    scale = max(scale, 1e-12)

    similarity = np.exp(-symmetric / scale)
    np.fill_diagonal(similarity, 0.0)
    similarity = 0.5 * (
        similarity + similarity.T
    )

    degrees = similarity.sum(axis=1)
    if np.any(degrees <= 1e-12):
        return None

    inverse_sqrt = 1.0 / np.sqrt(
        np.maximum(degrees, 1e-12)
    )
    normalized_laplacian = (
        np.eye(size, dtype=np.float64)
        - (
            inverse_sqrt[:, None]
            * similarity
            * inverse_sqrt[None, :]
        )
    )

    _, eigenvectors = np.linalg.eigh(
        normalized_laplacian
    )
    if eigenvectors.shape[1] < 2:
        return None

    fiedler = eigenvectors[:, 1]
    order = np.argsort(
        fiedler,
        kind="mergesort",
    )

    best = None
    best_key = None

    for cut_position in range(
        minimum,
        size - minimum + 1,
    ):
        left_index = order[:cut_position]
        right_index = order[cut_position:]

        cut_weight = float(
            similarity[
                np.ix_(left_index, right_index)
            ].sum()
        )
        left_volume = float(
            degrees[left_index].sum()
        )
        right_volume = float(
            degrees[right_index].sum()
        )
        if (
            left_volume <= 1e-12
            or right_volume <= 1e-12
        ):
            continue

        normalized_cut = (
            cut_weight / left_volume
            + cut_weight / right_volume
        )
        balance_penalty = abs(
            len(left_index) - len(right_index)
        ) / float(size)

        key = (
            float(normalized_cut),
            float(balance_penalty),
            int(cut_position),
        )
        if best_key is None or key < best_key:
            best_key = key
            best = (
                sorted(
                    ids[int(index)]
                    for index in left_index
                ),
                sorted(
                    ids[int(index)]
                    for index in right_index
                ),
            )

    if best is None:
        return None

    first, second = best
    if (
        len(first) < minimum
        or len(second) < minimum
    ):
        raise RuntimeError(
            "Constrained spectral split violated "
            "min_cluster_size"
        )
    if sorted(first + second) != sorted(ids):
        raise RuntimeError(
            "Constrained spectral split lost or duplicated clients"
        )

    return first, second




def update_dispersion(
    deltas: Sequence[torch.Tensor],
    sample_counts: Sequence[int],
) -> float:
    valid = [
        (delta.detach().float().cpu(), int(count))
        for delta, count in zip(deltas, sample_counts)
        if delta.numel() > 0 and int(count) > 0
    ]
    if len(valid) < 2:
        return 0.0

    dimension = valid[0][0].numel()
    valid = [
        item
        for item in valid
        if item[0].numel() == dimension
    ]
    if len(valid) < 2:
        return 0.0

    weights = normalized_weights(
        [count for _, count in valid],
        mode="sample",
    )
    mean_delta = torch.zeros_like(valid[0][0])
    individual_norms = []

    for (delta, _), weight in zip(valid, weights):
        mean_delta.add_(delta, alpha=float(weight))
        individual_norms.append(
            float(torch.norm(delta, p=2).item())
        )

    denominator = float(
        np.average(individual_norms, weights=weights)
    )
    if denominator <= 1e-12:
        return 0.0

    coherence = float(
        torch.norm(mean_delta, p=2).item()
    ) / denominator
    return float(np.clip(1.0 - coherence, 0.0, 1.0))