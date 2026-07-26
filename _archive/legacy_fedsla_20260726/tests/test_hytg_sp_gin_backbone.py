#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch_geometric.data import Batch, Data

from openfgl.flcore.gcfl_plus.models import GIN as GCFLGIN
from openfgl.flcore.hytg_sp_gin.model import ProbeGIN
from openfgl.flcore.hytg_sp_gin.probe import (
    compute_spectral_energy,
    spectral_update_fingerprint,
)


def build_batch() -> Batch:
    first = Data(
        x=torch.randn(5, 3),
        edge_index=torch.tensor(
            [
                [0, 1, 1, 2, 2, 3, 3, 4],
                [1, 0, 2, 1, 3, 2, 4, 3],
            ],
            dtype=torch.long,
        ),
        y=torch.tensor([0]),
    )
    second = Data(
        x=torch.randn(4, 3),
        edge_index=torch.tensor(
            [
                [0, 1, 1, 2, 2, 3],
                [1, 0, 2, 1, 3, 2],
            ],
            dtype=torch.long,
        ),
        y=torch.tensor([1]),
    )
    return Batch.from_data_list(
        [first, second]
    )


def print_key_difference(
    reference_state,
    candidate_state,
) -> None:
    reference_keys = list(
        reference_state
    )
    candidate_keys = list(
        candidate_state
    )

    only_reference = [
        key
        for key in reference_keys
        if key not in candidate_state
    ]
    only_candidate = [
        key
        for key in candidate_keys
        if key not in reference_state
    ]

    if only_reference:
        print(
            "Only in GCFL+ GIN:",
            only_reference,
        )
    if only_candidate:
        print(
            "Only in ProbeGIN:",
            only_candidate,
        )


def main() -> int:
    torch.manual_seed(11)

    reference = GCFLGIN(
        nfeat=3,
        nhid=8,
        nclass=2,
        nlayer=2,
        dropout=0.5,
    )
    candidate = ProbeGIN(
        input_dim=3,
        hid_dim=8,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
    )

    reference_state = (
        reference.state_dict()
    )
    candidate_state = (
        candidate.state_dict()
    )

    if (
        list(reference_state)
        != list(candidate_state)
    ):
        print_key_difference(
            reference_state,
            candidate_state,
        )
        raise AssertionError(
            "state_dict keys/order differ"
        )

    for key in reference_state:
        if (
            reference_state[key].shape
            != candidate_state[key].shape
        ):
            raise AssertionError(
                f"Shape mismatch at {key}: "
                f"{reference_state[key].shape} "
                f"vs {candidate_state[key].shape}"
            )

    candidate.load_state_dict(
        reference_state,
        strict=True,
    )

    batch = build_batch()
    reference.eval()
    candidate.eval()

    with torch.no_grad():
        (
            reference_embedding,
            reference_logits,
        ) = reference(batch)
        (
            candidate_embedding,
            candidate_logits,
        ) = candidate(batch)

    torch.testing.assert_close(
        reference_embedding,
        candidate_embedding,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        reference_logits,
        candidate_logits,
        rtol=0.0,
        atol=0.0,
    )

    before = compute_spectral_energy(
        candidate,
        [batch],
        device=torch.device("cpu"),
        order_count=7,
        feature_norm="graph_fro",
    )

    with torch.no_grad():
        for parameter in (
            candidate.parameters()
        ):
            parameter.add_(
                1e-3
                * torch.randn_like(
                    parameter
                )
            )

    after = compute_spectral_energy(
        candidate,
        [batch],
        device=torch.device("cpu"),
        order_count=7,
        feature_norm="graph_fro",
    )
    fingerprint = (
        spectral_update_fingerprint(
            before,
            after,
        )
    )

    assert fingerprint.shape == (7,)
    assert torch.isfinite(
        fingerprint
    ).all()

    print(
        "PASS: ProbeGIN state_dict "
        "exactly matches GCFL+ GIN"
    )
    print(
        "PASS: ProbeGIN forward output "
        "exactly matches GCFL+ GIN"
    )
    print(
        "PASS: parameter-free K=7 probe "
        "produced a finite fingerprint"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
