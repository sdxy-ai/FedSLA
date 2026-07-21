from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch


def parse_float_list(
    raw: str,
    *,
    include_zero: bool = False,
) -> tuple[float, ...]:
    values = []
    for token in str(raw).split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    if include_zero:
        values.append(0.0)
    if not values:
        raise ValueError("Expected at least one numeric value")
    return tuple(sorted(set(values)))


def graph_structure_statistics(
    batch: torch.Tensor,
    edge_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch.ndim != 1:
        raise ValueError("batch must be one-dimensional")
    if batch.numel() == 0:
        empty = torch.empty(
            0,
            device=batch.device,
            dtype=torch.float32,
        )
        return empty, empty

    graph_count = int(batch.max().item()) + 1
    node_count = torch.bincount(
        batch,
        minlength=graph_count,
    ).to(dtype=torch.float32)

    if edge_index.numel() == 0:
        edge_count = torch.zeros_like(node_count)
    else:
        source = edge_index[0]
        edge_graph = batch[source]
        edge_count = torch.bincount(
            edge_graph,
            minlength=graph_count,
        ).to(dtype=torch.float32)

    mean_degree = edge_count / node_count.clamp_min(1.0)
    return node_count, mean_degree


def instance_spectral_fingerprint(
    base_graph_embedding: torch.Tensor,
    higher_order_graph_embeddings: Sequence[torch.Tensor],
    *,
    graph_size: Optional[torch.Tensor] = None,
    mean_degree: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    if not higher_order_graph_embeddings:
        raise ValueError("At least one non-identity order is required")

    batch_size = int(base_graph_embedding.size(0))
    energies = torch.stack(
        [
            torch.linalg.vector_norm(value.float(), dim=1)
            for value in higher_order_graph_embeddings
        ],
        dim=1,
    )
    normalized = energies / energies.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(eps)

    order_count = int(normalized.size(1))
    entropy = -(
        normalized.clamp_min(eps)
        * normalized.clamp_min(eps).log()
    ).sum(dim=1, keepdim=True)
    if order_count > 1:
        entropy = entropy / math.log(float(order_count))

    base_norm = torch.linalg.vector_norm(
        base_graph_embedding.float(),
        dim=1,
        keepdim=True,
    )
    higher_norm = energies.sum(dim=1, keepdim=True)
    relative_high_order = torch.log1p(
        higher_norm / base_norm.clamp_min(eps)
    )

    if graph_size is None:
        graph_size_feature = torch.zeros(
            batch_size,
            1,
            device=base_graph_embedding.device,
            dtype=torch.float32,
        )
    else:
        graph_size_feature = (
            torch.log1p(graph_size.float())
            .reshape(batch_size, 1)
            / 8.0
        )

    if mean_degree is None:
        degree_feature = torch.zeros_like(graph_size_feature)
    else:
        degree_feature = (
            torch.log1p(mean_degree.float())
            .reshape(batch_size, 1)
            / 4.0
        )

    return torch.cat(
        [
            normalized,
            entropy,
            relative_high_order,
            graph_size_feature,
            degree_feature,
        ],
        dim=1,
    )


def macro_f1(
    labels: Sequence[int],
    predictions: Sequence[int],
) -> float:
    labels_tensor = torch.as_tensor(labels, dtype=torch.long)
    prediction_tensor = torch.as_tensor(
        predictions,
        dtype=torch.long,
    )
    if labels_tensor.numel() == 0:
        return 0.0

    classes = torch.unique(
        torch.cat([labels_tensor, prediction_tensor])
    )
    scores: List[float] = []
    for value in classes.tolist():
        truth = labels_tensor == int(value)
        predicted = prediction_tensor == int(value)
        tp = int((truth & predicted).sum().item())
        fp = int((~truth & predicted).sum().item())
        fn = int((truth & ~predicted).sum().item())
        denominator = 2 * tp + fp + fn
        scores.append(
            0.0 if denominator == 0 else 2.0 * tp / denominator
        )
    return float(sum(scores) / max(1, len(scores)))
