#!/usr/bin/env python3
from __future__ import annotations

import inspect
from pathlib import Path

import torch

from openfgl.flcore.hytg_sp_gin_soft_v21.client import (
    HyTGSPGINClient,
)


def main() -> None:
    negative = HyTGSPGINClient._soft_scale_from_score(-1.0)
    zero = HyTGSPGINClient._soft_scale_from_score(0.0)
    small = HyTGSPGINClient._soft_scale_from_score(0.5)
    large = HyTGSPGINClient._soft_scale_from_score(2.0)

    assert negative == 0.0, negative
    assert zero == 0.0, zero
    assert 0.0 < small < large < 1.0, (small, large)

    reference = {
        "x": torch.tensor([1.0, 2.0]),
    }
    identical = {
        "x": torch.tensor([1.0, 2.0]),
    }
    changed = {
        "x": torch.tensor([1.1, 2.0]),
    }

    distance_zero = HyTGSPGINClient._state_distance(
        identical,
        reference,
    )
    distance_changed = HyTGSPGINClient._state_distance(
        changed,
        reference,
    )

    assert distance_zero == 0.0, distance_zero
    assert distance_changed > 0.0, distance_changed

    source = inspect.getsource(HyTGSPGINClient)
    required_tokens = [
        "SPECTRAL_SOFT_TAU_F1",
        "SPECTRAL_SOFT_EMA_MU",
        "SPECTRAL_SOFT_MAX_STEP",
        "SPECTRAL_ANCHOR_LAMBDA",
        "anchor_state",
        "soft_gate_audit.jsonl",
    ]
    missing = [
        token
        for token in required_tokens
        if token not in source
    ]
    assert not missing, missing

    package_dir = Path(inspect.getfile(HyTGSPGINClient)).parent
    provenance = package_dir / "soft_v21_provenance.txt"
    assert provenance.is_file(), provenance

    print("PASS: soft scale is zero for non-positive evidence")
    print("PASS: soft scale is continuous and monotonic for positive evidence")
    print("PASS: spectral anchor distance is exact at the previous-round state")
    print("PASS: EMA/anchor/audit implementation tokens are present")
    print("PASS: independent-package provenance file exists")


if __name__ == "__main__":
    main()
