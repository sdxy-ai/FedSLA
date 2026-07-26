from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from openfgl.flcore.hytg_sp_gin_fst.fst_utils import (
    DEFAULT_BANDS,
    add_self_anchor,
    band_shaping_operator,
    effective_neighbor_count,
    limit_l1_change,
    paired_gain_statistics,
    raw_band_energy_profile,
    route_entropy,
    topk_softmax_weights,
)


def main() -> None:
    response = torch.tensor(
        [
            [0.2, -0.1, 0.3],
            [0.1, 0.2, -0.2],
            [-0.3, 0.1, 0.1],
            [0.2, 0.2, 0.2],
        ],
        dtype=torch.float32,
    )
    profile = raw_band_energy_profile(response)
    assert profile.shape == (3,)
    assert torch.isfinite(profile).all()
    torch.testing.assert_close(profile.sum(), torch.tensor(1.0), atol=1e-6, rtol=0)

    identity_operator = band_shaping_operator(
        5,
        band=DEFAULT_BANDS[0],
        desired_scale_value=1.0,
        strength=0.1,
    )
    torch.testing.assert_close(
        identity_operator,
        torch.eye(4),
        atol=5e-4,
        rtol=0,
    )

    shaped = band_shaping_operator(
        5,
        band=DEFAULT_BANDS[2],
        desired_scale_value=2.0,
        strength=0.1,
    )
    assert torch.isfinite(shaped).all()
    assert not torch.allclose(shaped, torch.eye(4), atol=1e-5, rtol=0)

    peer = topk_softmax_weights(
        torch.tensor([0.0, 0.2, 0.1, 0.8]),
        topk=2,
        temperature=0.5,
        exclude_index=0,
    )
    assert int((peer > 0).sum()) == 2
    anchored = add_self_anchor(peer, target_index=0, self_anchor=0.2)
    torch.testing.assert_close(anchored.sum(), torch.tensor(1.0), atol=1e-7, rtol=0)
    torch.testing.assert_close(anchored[0], torch.tensor(0.2), atol=1e-7, rtol=0)
    assert route_entropy(anchored) > 0.0
    assert effective_neighbor_count(anchored) > 1.0

    previous = torch.eye(4)
    proposed = torch.full((4, 4), 0.25)
    limited = limit_l1_change(previous, proposed, max_l1_change=0.2)
    changes = (limited - previous).abs().sum(dim=1)
    assert bool((changes <= 0.200001).all())

    stats = paired_gain_statistics(
        torch.tensor([1.0, 1.2, 0.8]),
        torch.tensor([0.9, 1.1, 0.75]),
        lcb_z=1.0,
    )
    assert stats["mean_gain"] > 0.0
    assert stats["positive_rate"] == 1.0
    print("ALL HYTG-SP-GIN-FST UTILITY TESTS PASSED")


if __name__ == "__main__":
    main()
