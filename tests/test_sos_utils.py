#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from openfgl.flcore.hytg_sp_gin_sos.utils import (
    active_count,
    all_binary_masks,
    candidate_objective,
    id_to_mask,
    mask_bits,
    mask_jaccard,
    mask_to_id,
    normalized_entropy,
    practical_sign,
)


def main() -> None:
    masks = all_binary_masks(4)
    assert len(masks) == 16
    assert masks[0] == (0, 0, 0, 0)
    assert masks[-1] == (1, 1, 1, 1)
    for mask_id, mask in enumerate(masks):
        assert mask_to_id(mask) == mask_id
        assert id_to_mask(mask_id, 4) == mask
    assert mask_bits((1, 0, 1, 0)) == "1010"
    assert active_count((1, 0, 1, 0)) == 2
    assert mask_jaccard((1, 0, 1, 0), (1, 1, 0, 0)) == 1 / 3
    assert normalized_entropy([1, 1, 2, 2]) == 1.0
    assert candidate_objective(0.5, 2, 4, 0.1) == 0.55
    assert practical_sign(2e-4, 1e-4) == 1
    assert practical_sign(-2e-4, 1e-4) == -1
    assert practical_sign(5e-5, 1e-4) == 0
    print("PASS: SOS utilities")


if __name__ == "__main__":
    main()
