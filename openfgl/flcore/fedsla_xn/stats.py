from __future__ import annotations

from statistics import NormalDist
from typing import Dict

import torch


def macro_f1_from_predictions(
    labels: torch.Tensor,
    predictions: torch.Tensor,
) -> float:
    labels = labels.detach().cpu().reshape(-1).long()
    predictions = predictions.detach().cpu().reshape(-1).long()
    if labels.numel() == 0:
        return 0.0
    classes = torch.unique(torch.cat([labels, predictions], dim=0))
    values = []
    for class_id in classes.tolist():
        truth = labels == int(class_id)
        guessed = predictions == int(class_id)
        tp = int((truth & guessed).sum().item())
        fp = int((~truth & guessed).sum().item())
        fn = int((truth & ~guessed).sum().item())
        denominator = 2 * tp + fp + fn
        values.append(0.0 if denominator == 0 else 2.0 * tp / denominator)
    return float(sum(values) / len(values)) if values else 0.0


def masked_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    mask = mask.bool()
    if int(mask.sum().item()) == 0:
        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "count": 0.0,
        }
    selected_logits = logits[mask]
    selected_labels = labels[mask]
    loss = torch.nn.functional.cross_entropy(
        selected_logits,
        selected_labels,
    )
    predictions = selected_logits.argmax(dim=-1)
    return {
        "loss": float(loss.item()),
        "accuracy": float(
            (predictions == selected_labels).float().mean().item()
        ),
        "macro_f1": macro_f1_from_predictions(
            selected_labels,
            predictions,
        ),
        "count": float(selected_labels.numel()),
    }


def familywise_alpha(delta: float, candidates: int) -> float:
    if not 0.0 < float(delta) < 1.0:
        raise ValueError("delta must be in (0,1)")
    return float(delta) / max(1, int(candidates))


def paired_bootstrap_lcb(
    differences: torch.Tensor,
    *,
    delta: float,
    candidate_count: int,
    bootstrap_samples: int,
    clip: float,
    seed: int,
) -> Dict[str, float]:
    values = torch.as_tensor(
        differences,
        dtype=torch.float64,
    ).detach().cpu().reshape(-1)
    if values.numel() == 0:
        return {
            "n": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "lcb": float("-inf"),
            "alpha": familywise_alpha(delta, candidate_count),
        }
    if float(clip) <= 0.0:
        raise ValueError("clip must be positive")
    values = torch.clamp(values, min=-float(clip), max=float(clip))
    n = int(values.numel())
    alpha = familywise_alpha(delta, candidate_count)
    mean = float(values.mean().item())
    std = float(values.std(unbiased=True).item()) if n > 1 else 0.0
    if n == 1:
        lcb = mean - 2.0 * float(clip)
    else:
        sample_count = max(200, int(bootstrap_samples))
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        indices = torch.randint(
            0,
            n,
            (sample_count, n),
            generator=generator,
        )
        means = values[indices].mean(dim=1)
        quantile = min(
            0.5,
            max(1.0 / sample_count, float(alpha)),
        )
        lcb = float(torch.quantile(means, quantile).item())
    return {
        "n": float(n),
        "mean": mean,
        "std": std,
        "lcb": float(lcb),
        "alpha": float(alpha),
    }
