from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


TensorState = Dict[str, torch.Tensor]


def clone_state(
    state: TensorState,
) -> TensorState:
    return {
        key: value.detach().clone()
        for key, value in state.items()
        if torch.is_tensor(value)
    }


def flatten_state_delta(
    current: TensorState,
    reference: Optional[TensorState],
) -> torch.Tensor:
    if not reference:
        return torch.empty(
            0,
            dtype=torch.float32,
        )

    parts: List[torch.Tensor] = []

    for key in sorted(
        set(current) & set(reference)
    ):
        value = current[key]
        base = reference[key]

        if not (
            torch.is_tensor(value)
            and torch.is_tensor(base)
            and tuple(value.shape)
            == tuple(base.shape)
            and torch.is_floating_point(
                value
            )
        ):
            continue

        parts.append(
            (
                value.detach().float().cpu()
                - base.detach().float().cpu()
            ).reshape(-1)
        )

    if not parts:
        return torch.empty(
            0,
            dtype=torch.float32,
        )

    return torch.cat(
        parts,
        dim=0,
    )


def relative_update_norm(
    current: TensorState,
    reference: TensorState,
) -> float:
    delta = flatten_state_delta(
        current,
        reference,
    )
    if delta.numel() == 0:
        return 0.0

    base_parts: List[
        torch.Tensor
    ] = []

    for key in sorted(
        set(current) & set(reference)
    ):
        value = current[key]
        base = reference[key]

        if not (
            torch.is_tensor(value)
            and torch.is_tensor(base)
            and tuple(value.shape)
            == tuple(base.shape)
            and torch.is_floating_point(
                value
            )
        ):
            continue

        base_parts.append(
            base.detach()
            .float()
            .cpu()
            .reshape(-1)
        )

    if not base_parts:
        return float(
            torch.linalg.vector_norm(
                delta
            ).item()
        )

    base_vector = torch.cat(
        base_parts,
        dim=0,
    )

    return float(
        (
            torch.linalg.vector_norm(
                delta
            )
            / (
                torch.linalg.vector_norm(
                    base_vector
                )
                + 1e-12
            )
        ).item()
    )


def normalized_weights(
    sample_counts: Sequence[int],
    mode: str,
) -> List[float]:
    if not sample_counts:
        return []

    resolved = str(mode).strip().lower()

    if resolved == "uniform":
        value = (
            1.0
            / float(
                len(sample_counts)
            )
        )
        return [
            value
            for _ in sample_counts
        ]

    if resolved != "sample":
        raise ValueError(
            "Aggregation mode must be "
            "'sample' or 'uniform'"
        )

    total = float(
        sum(
            int(value)
            for value in sample_counts
        )
    )
    if total <= 0.0:
        raise ValueError(
            "Sample-count sum must be positive"
        )

    return [
        float(int(value)) / total
        for value in sample_counts
    ]


def weighted_average_states(
    states: Sequence[TensorState],
    sample_counts: Sequence[int],
    mode: str = "sample",
) -> TensorState:
    if (
        len(states)
        != len(sample_counts)
    ):
        raise ValueError(
            "states and sample_counts "
            "must have equal length"
        )
    if not states:
        return {}

    keys = set(states[0])
    for state in states[1:]:
        keys &= set(state)

    weights = normalized_weights(
        sample_counts,
        mode,
    )
    output: TensorState = {}

    for key in sorted(keys):
        first = states[0][key]

        if not all(
            torch.is_tensor(state[key])
            and tuple(state[key].shape)
            == tuple(first.shape)
            for state in states
        ):
            continue

        if not (
            torch.is_floating_point(
                first
            )
            or torch.is_complex(first)
        ):
            output[key] = (
                first.detach().clone()
            )
            continue

        value = torch.zeros_like(first)

        for state, weight in zip(
            states,
            weights,
        ):
            value.add_(
                state[key].to(
                    device=value.device,
                    dtype=value.dtype,
                ),
                alpha=float(weight),
            )

        output[key] = (
            value.detach().clone()
        )

    if not output:
        raise RuntimeError(
            "No compatible model state keys"
        )

    return output


def standardize_sequence(
    sequence: torch.Tensor,
) -> torch.Tensor:
    mean = sequence.mean(
        dim=0,
        keepdim=True,
    )
    std = sequence.std(
        dim=0,
        unbiased=False,
        keepdim=True,
    )
    return (
        sequence - mean
    ) / (
        std + 1e-8
    )


def vector_dtw_distance(
    first: torch.Tensor,
    second: torch.Tensor,
    standardize: bool,
) -> float:
    a = first.detach().float().cpu()
    b = second.detach().float().cpu()

    if a.dim() == 1:
        a = a.unsqueeze(1)
    if b.dim() == 1:
        b = b.unsqueeze(1)

    if (
        a.dim() != 2
        or b.dim() != 2
    ):
        raise ValueError(
            "DTW inputs must have shape "
            "[time, features]"
        )
    if a.size(1) != b.size(1):
        raise ValueError(
            "DTW feature dimensions differ"
        )

    if standardize:
        a = standardize_sequence(a)
        b = standardize_sequence(b)

    rows = int(a.size(0))
    columns = int(b.size(0))
    table = torch.full(
        (rows + 1, columns + 1),
        float("inf"),
        dtype=torch.float64,
    )
    table[0, 0] = 0.0

    for row in range(1, rows + 1):
        for column in range(
            1,
            columns + 1,
        ):
            cost = torch.linalg.vector_norm(
                a[row - 1]
                - b[column - 1]
            ).double()
            table[row, column] = (
                cost
                + torch.min(
                    torch.stack(
                        [
                            table[
                                row - 1,
                                column,
                            ],
                            table[
                                row,
                                column - 1,
                            ],
                            table[
                                row - 1,
                                column - 1,
                            ],
                        ]
                    )
                )
            )

    return float(
        table[rows, columns].item()
    )


def pairwise_dtw(
    client_ids: Sequence[int],
    histories: Dict[
        int,
        List[torch.Tensor],
    ],
    sequence_length: int,
    standardize: bool,
) -> np.ndarray:
    ids = [
        int(value)
        for value in client_ids
    ]
    size = len(ids)
    distances = np.zeros(
        (size, size),
        dtype=np.float64,
    )

    for first_index in range(size):
        first_sequence = torch.stack(
            histories[
                ids[first_index]
            ][-sequence_length:],
            dim=0,
        )

        for second_index in range(
            first_index + 1,
            size,
        ):
            second_sequence = torch.stack(
                histories[
                    ids[second_index]
                ][-sequence_length:],
                dim=0,
            )
            distance = (
                vector_dtw_distance(
                    first_sequence,
                    second_sequence,
                    standardize=(
                        standardize
                    ),
                )
            )
            distances[
                first_index,
                second_index,
            ] = distance
            distances[
                second_index,
                first_index,
            ] = distance

    return distances


def constrained_spectral_split(
    client_ids: Sequence[int],
    distances: np.ndarray,
    min_cluster_size: int,
) -> Optional[
    Tuple[List[int], List[int]]
]:
    ids = [
        int(value)
        for value in client_ids
    ]
    size = len(ids)
    minimum = int(
        min_cluster_size
    )

    if minimum < 1:
        raise ValueError(
            "min_cluster_size must be positive"
        )
    if size < 2 * minimum:
        return None
    if distances.shape != (
        size,
        size,
    ):
        raise ValueError(
            "Distance matrix shape mismatch"
        )
    if not np.isfinite(
        distances
    ).all():
        raise ValueError(
            "Distance matrix contains "
            "non-finite values"
        )

    symmetric = 0.5 * (
        distances.astype(np.float64)
        + distances.astype(np.float64).T
    )
    np.fill_diagonal(
        symmetric,
        0.0,
    )

    positive = symmetric[
        symmetric > 1e-12
    ]
    if positive.size == 0:
        return None

    scale = max(
        float(
            np.median(positive)
        ),
        1e-12,
    )
    similarity = np.exp(
        -symmetric / scale
    )
    np.fill_diagonal(
        similarity,
        0.0,
    )
    similarity = 0.5 * (
        similarity
        + similarity.T
    )

    degrees = similarity.sum(
        axis=1
    )
    if np.any(
        degrees <= 1e-12
    ):
        return None

    inverse_sqrt = 1.0 / np.sqrt(
        np.maximum(
            degrees,
            1e-12,
        )
    )
    normalized_laplacian = (
        np.eye(
            size,
            dtype=np.float64,
        )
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

    order = np.argsort(
        eigenvectors[:, 1],
        kind="mergesort",
    )

    best = None
    best_key = None

    for cut_position in range(
        minimum,
        size - minimum + 1,
    ):
        first_index = order[
            :cut_position
        ]
        second_index = order[
            cut_position:
        ]

        cut_weight = float(
            similarity[
                np.ix_(
                    first_index,
                    second_index,
                )
            ].sum()
        )
        first_volume = float(
            degrees[
                first_index
            ].sum()
        )
        second_volume = float(
            degrees[
                second_index
            ].sum()
        )

        if (
            first_volume <= 1e-12
            or second_volume <= 1e-12
        ):
            continue

        normalized_cut = (
            cut_weight / first_volume
            + cut_weight / second_volume
        )
        balance_penalty = abs(
            len(first_index)
            - len(second_index)
        ) / float(size)

        key = (
            normalized_cut,
            balance_penalty,
            cut_position,
        )

        if (
            best_key is None
            or key < best_key
        ):
            best_key = key
            best = (
                sorted(
                    ids[int(index)]
                    for index
                    in first_index
                ),
                sorted(
                    ids[int(index)]
                    for index
                    in second_index
                ),
            )

    return best


def update_dispersion(
    deltas: Sequence[torch.Tensor],
    sample_counts: Sequence[int],
) -> float:
    valid = [
        (
            delta.detach()
            .float()
            .cpu(),
            int(count),
        )
        for delta, count in zip(
            deltas,
            sample_counts,
        )
        if (
            delta.numel() > 0
            and int(count) > 0
        )
    ]

    if len(valid) < 2:
        return 0.0

    dimension = valid[0][0].numel()
    valid = [
        item
        for item in valid
        if item[0].numel()
        == dimension
    ]

    if len(valid) < 2:
        return 0.0

    weights = normalized_weights(
        [
            count
            for _, count in valid
        ],
        mode="sample",
    )

    mean_delta = torch.zeros_like(
        valid[0][0]
    )
    individual_norms = []

    for (
        delta,
        _,
    ), weight in zip(
        valid,
        weights,
    ):
        mean_delta.add_(
            delta,
            alpha=float(weight),
        )
        individual_norms.append(
            float(
                torch.linalg.vector_norm(
                    delta
                ).item()
            )
        )

    denominator = float(
        np.average(
            individual_norms,
            weights=weights,
        )
    )
    if denominator <= 1e-12:
        return 0.0

    coherence = float(
        torch.linalg.vector_norm(
            mean_delta
        ).item()
    ) / denominator

    return float(
        np.clip(
            1.0 - coherence,
            0.0,
            1.0,
        )
    )
