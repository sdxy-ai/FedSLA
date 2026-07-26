#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from openfgl.flcore.gcfl_plus.models import CrossDomainGIN
from openfgl.flcore.hytg_sp_gin.model import ProbeGIN


def main() -> int:
    torch.manual_seed(4)

    client_model = ProbeGIN(
        input_dim=3,
        hid_dim=64,
        output_dim=2,
        num_layers=2,
        dropout=0.5,
    )
    server_model = CrossDomainGIN(
        nhid=64,
        nlayer=2,
    )

    client_shared = {
        name: parameter
        for name, parameter
        in client_model.named_parameters()
        if name.startswith("graph_convs.")
    }
    server_shared = dict(
        server_model.named_parameters()
    )
    client_private = {
        name: parameter
        for name, parameter
        in client_model.named_parameters()
        if not name.startswith("graph_convs.")
    }

    assert client_shared
    assert client_private
    assert list(client_shared) == list(server_shared)

    for name in client_shared:
        assert (
            client_shared[name].shape
            == server_shared[name].shape
        )

    shared_count = sum(
        parameter.numel()
        for parameter
        in client_shared.values()
    )
    private_count = sum(
        parameter.numel()
        for parameter
        in client_private.values()
    )
    total_count = sum(
        parameter.numel()
        for parameter
        in client_model.parameters()
    )

    assert shared_count + private_count == total_count

    print("PASS: client/server shared keys match")
    print(f"PASS: shared parameters = {shared_count}")
    print(f"PASS: private parameters = {private_count}")
    print("PASS: only graph_convs are federated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
