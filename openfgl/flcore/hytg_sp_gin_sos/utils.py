from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import torch


def all_binary_masks(order_count: int) -> List[Tuple[int, ...]]:
    if order_count < 1:
        raise ValueError("order_count must be positive")
    return [
        tuple((mask_id >> index) & 1 for index in range(order_count))
        for mask_id in range(1 << order_count)
    ]


def mask_to_id(mask: Sequence[int | float | bool]) -> int:
    value = 0
    for index, item in enumerate(mask):
        bit = 1 if float(item) > 0.5 else 0
        value |= bit << index
    return int(value)


def id_to_mask(mask_id: int, order_count: int) -> Tuple[int, ...]:
    if mask_id < 0 or mask_id >= (1 << order_count):
        raise ValueError("mask_id outside valid range")
    return tuple((int(mask_id) >> index) & 1 for index in range(order_count))


def mask_bits(mask: Sequence[int | float | bool]) -> str:
    return "".join(str(1 if float(item) > 0.5 else 0) for item in mask)


def active_count(mask: Sequence[int | float | bool]) -> int:
    return int(sum(1 if float(item) > 0.5 else 0 for item in mask))


def mask_jaccard(
    left: Sequence[int | float | bool],
    right: Sequence[int | float | bool],
) -> float:
    left_set = {index for index, value in enumerate(left) if float(value) > 0.5}
    right_set = {index for index, value in enumerate(right) if float(value) > 0.5}
    union = left_set | right_set
    if not union:
        return 1.0
    return float(len(left_set & right_set) / len(union))


def normalized_entropy(values: Iterable[int]) -> float:
    values = [int(value) for value in values]
    if not values:
        return 0.0
    counts: Dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if len(counts) <= 1:
        return 0.0
    total = float(len(values))
    entropy = -sum(
        (count / total) * math.log(count / total)
        for count in counts.values()
    )
    return float(entropy / math.log(len(counts)))


def candidate_objective(
    loss: float,
    active_orders: int,
    order_count: int,
    penalty: float,
) -> float:
    if order_count < 1:
        raise ValueError("order_count must be positive")
    if penalty < 0.0:
        raise ValueError("penalty must be non-negative")
    return float(loss + penalty * active_orders / order_count)


def practical_sign(value: float, epsilon: float) -> int:
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


def finite_float(value: float, default: float = 0.0) -> float:
    value = float(value)
    return value if math.isfinite(value) else float(default)


def clone_tensor_state(module: torch.nn.Module, prefix: str) -> Dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone()
        for name, parameter in module.named_parameters()
        if name.startswith(prefix)
    }
