from __future__ import annotations

from typing import Dict, List, Sequence

import torch


def macro_f1(labels: torch.Tensor, predictions: torch.Tensor) -> float:
    labels = labels.detach().cpu().long().reshape(-1)
    predictions = predictions.detach().cpu().long().reshape(-1)
    if labels.numel() == 0:
        return 0.0
    classes = torch.unique(torch.cat([labels, predictions], dim=0))
    scores: List[float] = []
    for class_id in classes.tolist():
        truth = labels == int(class_id)
        guessed = predictions == int(class_id)
        tp = int(torch.logical_and(truth, guessed).sum().item())
        fp = int(
            torch.logical_and(torch.logical_not(truth), guessed)
            .sum()
            .item()
        )
        fn = int(
            torch.logical_and(truth, torch.logical_not(guessed))
            .sum()
            .item()
        )
        denominator = 2 * tp + fp + fn
        scores.append(
            0.0 if denominator <= 0 else 2.0 * tp / denominator
        )
    return float(sum(scores) / len(scores)) if scores else 0.0


def normalized_graph_order_energy(
    basis: Sequence[torch.Tensor],
    batch: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    if not basis:
        raise ValueError("basis cannot be empty")
    if batch.numel() == 0:
        return torch.empty(
            0,
            len(basis),
            dtype=torch.float32,
            device=batch.device,
        )
    graph_count = int(batch.max().item()) + 1
    rows = []
    for graph_id in range(graph_count):
        mask = batch == graph_id
        values = torch.stack(
            [
                torch.linalg.vector_norm(
                    item[mask].detach().float()
                )
                for item in basis
            ],
            dim=0,
        )
        rows.append(values / values.sum().clamp_min(float(eps)))
    return torch.stack(rows, dim=0)


def finite_vector(values: torch.Tensor) -> List[float]:
    values = values.detach().cpu().float().reshape(-1)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite diagnostic vector")
    return [float(value) for value in values.tolist()]


def infer_client_dataset(args, client_id: int) -> str:
    values = getattr(args, "dataset", [])
    if isinstance(values, str):
        datasets = [
            token.strip()
            for token in values.split(",")
            if token.strip()
        ]
    else:
        datasets = [str(value) for value in values]
    if len(datasets) == int(getattr(args, "num_clients", len(datasets))):
        return datasets[int(client_id)]
    if len(datasets) == 1:
        return datasets[0]
    return f"client_{int(client_id)}"


def flatten_vector(
    prefix: str,
    values: Sequence[float],
) -> Dict[str, float]:
    return {
        f"{prefix}_{index}": float(value)
        for index, value in enumerate(values)
    }
