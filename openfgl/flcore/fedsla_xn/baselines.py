from __future__ import annotations

from typing import Dict

import torch


TensorState = Dict[str, torch.Tensor]


def state_l2_distance(
    local: TensorState,
    global_state: TensorState,
):
    loss = torch.tensor(
        0.0,
        dtype=torch.float32,
    )

    for key in local:
        diff = (
            local[key].float()
            -
            global_state[key].float()
        )
        loss += torch.sum(diff * diff)

    return loss


def fedprox_loss(
    task_loss,
    local_state,
    global_state,
    mu: float,
):

    prox = state_l2_distance(
        local_state,
        global_state,
    )

    return (
        task_loss
        +
        0.5 * mu * prox
    )


def ditto_loss(
    task_loss,
    personal_state,
    global_state,
    lam: float,
):

    reg = state_l2_distance(
        personal_state,
        global_state,
    )

    return (
        task_loss
        +
        0.5 * lam * reg
    )