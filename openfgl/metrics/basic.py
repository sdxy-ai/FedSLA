from typing import Dict, Iterable, Optional

import torch


def _to_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    return torch.tensor(x)


def _safe_float(x) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    return float(x)


def _get_pred_labels(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert logits / probabilities to predicted class labels.

    Supported:
    - multi-class logits: [N, C]
    - binary logits: [N] or [N, 1]
    """
    if logits.dim() == 1:
        return (logits > 0).long()

    if logits.dim() == 2 and logits.size(1) == 1:
        return (logits.view(-1) > 0).long()

    return torch.argmax(logits, dim=-1).long()


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Classification accuracy.
    """
    logits = _to_tensor(logits)
    labels = _to_tensor(labels).long().view(-1)
    preds = _get_pred_labels(logits).view(-1)

    if labels.numel() == 0:
        return 0.0

    return float((preds == labels).float().mean().item())


def _classification_counts(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: Optional[int] = None,
):
    preds = preds.long().view(-1)
    labels = labels.long().view(-1)

    if labels.numel() == 0:
        if num_classes is None:
            num_classes = 0
        zeros = torch.zeros(num_classes, dtype=torch.float)
        return zeros, zeros, zeros, zeros

    if num_classes is None:
        max_label = torch.max(labels).item() if labels.numel() > 0 else 0
        max_pred = torch.max(preds).item() if preds.numel() > 0 else 0
        num_classes = int(max(max_label, max_pred) + 1)

    tp = torch.zeros(num_classes, dtype=torch.float)
    fp = torch.zeros(num_classes, dtype=torch.float)
    fn = torch.zeros(num_classes, dtype=torch.float)
    support = torch.zeros(num_classes, dtype=torch.float)

    for c in range(num_classes):
        pred_c = preds == c
        label_c = labels == c

        tp[c] = torch.sum(pred_c & label_c).float()
        fp[c] = torch.sum(pred_c & (~label_c)).float()
        fn[c] = torch.sum((~pred_c) & label_c).float()
        support[c] = torch.sum(label_c).float()

    return tp, fp, fn, support


def precision_recall_f1(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average: str = "macro",
    num_classes: Optional[int] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute precision, recall and F1.

    Args:
        logits: model outputs.
        labels: ground-truth labels.
        average: "macro", "micro", "weighted", or "none".
        num_classes: optional class number.
        eps: numerical stability.

    Returns:
        dict with precision, recall, f1.
    """
    logits = _to_tensor(logits)
    labels = _to_tensor(labels).long().view(-1)
    preds = _get_pred_labels(logits).view(-1)

    tp, fp, fn, support = _classification_counts(
        preds=preds,
        labels=labels,
        num_classes=num_classes,
    )

    if tp.numel() == 0:
        if average == "none":
            return {
                "precision": [],
                "recall": [],
                "f1": [],
            }
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    precision_per_class = tp / (tp + fp + eps)
    recall_per_class = tp / (tp + fn + eps)
    f1_per_class = 2 * precision_per_class * recall_per_class / (
        precision_per_class + recall_per_class + eps
    )

    if average == "none":
        return {
            "precision": precision_per_class.tolist(),
            "recall": recall_per_class.tolist(),
            "f1": f1_per_class.tolist(),
        }

    if average == "macro":
        return {
            "precision": float(precision_per_class.mean().item()),
            "recall": float(recall_per_class.mean().item()),
            "f1": float(f1_per_class.mean().item()),
        }

    if average == "weighted":
        weight = support / (support.sum() + eps)
        return {
            "precision": float((precision_per_class * weight).sum().item()),
            "recall": float((recall_per_class * weight).sum().item()),
            "f1": float((f1_per_class * weight).sum().item()),
        }

    if average == "micro":
        tp_sum = tp.sum()
        fp_sum = fp.sum()
        fn_sum = fn.sum()

        p = tp_sum / (tp_sum + fp_sum + eps)
        r = tp_sum / (tp_sum + fn_sum + eps)
        f = 2 * p * r / (p + r + eps)

        return {
            "precision": float(p.item()),
            "recall": float(r.item()),
            "f1": float(f.item()),
        }

    raise ValueError(f"Unsupported average: {average}")


def macro_f1(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(logits, labels, average="macro")["f1"]


def micro_f1(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(logits, labels, average="micro")["f1"]


def weighted_f1(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(logits, labels, average="weighted")["f1"]


def macro_precision(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(logits, labels, average="macro")["precision"]


def macro_recall(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return precision_recall_f1(logits, labels, average="macro")["recall"]


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = _to_tensor(pred).view(-1).float()
    target = _to_tensor(target).view(-1).float()

    if target.numel() == 0:
        return 0.0

    return float(torch.mean((pred - target) ** 2).item())


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(mse(pred, target) ** 0.5)


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = _to_tensor(pred).view(-1).float()
    target = _to_tensor(target).view(-1).float()

    if target.numel() == 0:
        return 0.0

    return float(torch.mean(torch.abs(pred - target)).item())


def r2_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    pred = _to_tensor(pred).view(-1).float()
    target = _to_tensor(target).view(-1).float()

    if target.numel() == 0:
        return 0.0

    ss_res = torch.sum((target - pred) ** 2)
    ss_tot = torch.sum((target - torch.mean(target)) ** 2)

    return float((1.0 - ss_res / (ss_tot + eps)).item())


def compute_supervised_metrics(
    metrics: Iterable[str],
    logits: torch.Tensor,
    labels: torch.Tensor,
    suffix: str = "",
) -> Dict[str, float]:
    """
    Compute supervised metrics and return names compatible with OpenFGL.

    Examples:
        compute_supervised_metrics(
            metrics=["accuracy", "macro_f1"],
            logits=logits,
            labels=labels,
            suffix="test"
        )

    Returns:
        {
            "accuracy_test": 0.85,
            "macro_f1_test": 0.83
        }
    """
    output = {}

    for metric in metrics:
        metric_lower = metric.lower()

        if metric_lower in ["acc", "accuracy"]:
            value = accuracy(logits, labels)

        elif metric_lower in ["f1", "macro_f1"]:
            value = macro_f1(logits, labels)

        elif metric_lower == "micro_f1":
            value = micro_f1(logits, labels)

        elif metric_lower == "weighted_f1":
            value = weighted_f1(logits, labels)

        elif metric_lower in ["precision", "macro_precision"]:
            value = macro_precision(logits, labels)

        elif metric_lower in ["recall", "macro_recall"]:
            value = macro_recall(logits, labels)

        elif metric_lower == "mse":
            value = mse(logits, labels)

        elif metric_lower == "rmse":
            value = rmse(logits, labels)

        elif metric_lower == "mae":
            value = mae(logits, labels)

        elif metric_lower in ["r2", "r2_score"]:
            value = r2_score(logits, labels)

        else:
            raise ValueError(
                f"Unsupported metric: {metric}. "
                f"Supported metrics include accuracy, macro_f1, micro_f1, "
                f"weighted_f1, macro_precision, macro_recall, mse, rmse, mae, r2."
            )

        key = f"{metric}_{suffix}" if suffix else metric
        output[key] = value

    return output