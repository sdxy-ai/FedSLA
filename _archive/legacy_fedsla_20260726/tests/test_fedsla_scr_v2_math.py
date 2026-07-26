#!/usr/bin/env python3
from __future__ import annotations

import torch

from scripts.fedsla_scr_v2_utils import (
    adapter_task_demand_summary,
    build_structure_task_route,
)


class DummyAdapter:
    def __init__(self, response: torch.Tensor) -> None:
        self._response = response

    def response(self, effective_rank: int) -> torch.Tensor:
        assert effective_rank == 1
        return self._response


class DummyLayer:
    def __init__(self, response: torch.Tensor) -> None:
        self.private_adapter = DummyAdapter(response)


class DummyModel:
    def __init__(self) -> None:
        self.shared_layers = [
            DummyLayer(
                torch.tensor(
                    [
                        [2.0, -1.0],
                        [-3.0, -1.0],
                        [0.5, 0.5],
                    ]
                )
            ),
            DummyLayer(
                torch.tensor(
                    [
                        [1.0, -2.0],
                        [-1.0, -2.0],
                        [1.0, 0.0],
                    ]
                )
            ),
        ]


def main() -> None:
    summary = adapter_task_demand_summary(
        DummyModel(),
        effective_rank=1,
        previous=None,
        ema_decay=0.8,
    )
    vector = summary["summary"]
    assert vector.shape == (6,)
    assert torch.all(vector >= 0.0)
    assert torch.allclose(
        vector.sum(),
        torch.tensor(1.0, dtype=torch.float64),
    )
    assert bool(summary["informative"])
    assert int(summary["upload_floats"]) == 6
    assert float(summary["positive_mass"]) > 0.0
    assert float(summary["negative_mass"]) > 0.0

    structure = torch.tensor(
        [
            [0.7, 0.2, 0.1],
            [0.65, 0.25, 0.1],
            [0.1, 0.2, 0.7],
        ],
        dtype=torch.float64,
    )
    task = torch.tensor(
        [
            [0.45, 0.05, 0.05, 0.35, 0.05, 0.05],
            [0.05, 0.05, 0.40, 0.05, 0.05, 0.40],
            [0.40, 0.05, 0.05, 0.40, 0.05, 0.05],
        ],
        dtype=torch.float64,
    )
    counts = [10.0, 20.0, 30.0]

    structure_only = build_structure_task_route(
        structure,
        task,
        counts,
        structure_temperature=0.05,
        topk=2,
        mix_strength=0.5,
        task_power=0.0,
    )
    fused = build_structure_task_route(
        structure,
        task,
        counts,
        structure_temperature=0.05,
        topk=2,
        mix_strength=0.5,
        task_power=1.0,
    )

    assert not bool(structure_only["task_active"])
    assert bool(fused["task_active"])
    assert torch.equal(
        structure_only["mixed_route"],
        structure_only["structure_only_mixed_route"],
    )
    assert torch.allclose(
        fused["mixed_route"].sum(dim=1),
        torch.ones(3, dtype=torch.float64),
        atol=1e-12,
    )
    assert bool((fused["mixed_route"] >= 0.0).all())
    assert (
        float(fused["mean_route_l1_from_structure"])
        > 0.0
    )
    assert float(fused["median_task_jsd"]) > 0.0
    assert float(fused["task_temperature"]) > 0.0

    print("[FEDSLA-SCR-V2 MATH PASS]")


if __name__ == "__main__":
    main()
