#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pfedgraph_core_utils import (
    aggregate_states,
    cosine_similarity_matrix,
    infer_collaboration_graph,
    project_probability_simplex,
)


def main() -> None:
    projected = project_probability_simplex(
        torch.tensor([0.8, -0.2, 0.7], dtype=torch.float64)
    )
    assert bool((projected >= 0.0).all())
    assert abs(float(projected.sum()) - 1.0) < 1e-12

    vectors = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    similarity = cosine_similarity_matrix(vectors)
    assert abs(float(similarity[0, 1]) - 1.0) < 1e-12
    assert abs(float(similarity[0, 2])) < 1e-12

    counts = [1.0, 2.0, 1.0]
    graph0, prior = infer_collaboration_graph(
        similarity,
        counts,
        alpha=0.0,
    )
    expected = torch.tensor(
        [0.25, 0.5, 0.25],
        dtype=torch.float64,
    )
    assert torch.equal(prior, expected)
    assert torch.equal(
        graph0,
        expected.unsqueeze(0).repeat(3, 1),
    )

    graph1, _ = infer_collaboration_graph(
        similarity,
        counts,
        alpha=0.8,
    )
    assert torch.allclose(
        graph1.sum(dim=1),
        torch.ones(3, dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )
    assert bool((graph1 >= 0.0).all())
    assert float(graph1[0, 1]) > float(graph0[0, 1])
    assert float(graph1[0, 2]) < float(graph0[0, 2])

    states = [
        {"w": torch.tensor([1.0, 2.0])},
        {"w": torch.tensor([3.0, 4.0])},
    ]
    aggregated = aggregate_states(states, [1.0, 3.0])
    assert torch.allclose(
        aggregated["w"],
        torch.tensor([2.5, 3.5]),
    )

    print("[MATH PASS] pFedGraph-Core utilities")


if __name__ == "__main__":
    main()
