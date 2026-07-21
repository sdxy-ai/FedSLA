#!/usr/bin/env python3
from __future__ import annotations

import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from openfgl.flcore.hytg_sp_gin_psa.client import (
    HyTGSPGINPSAClient,
)
from openfgl.flcore.hytg_sp_gin_psa.model import (
    GraphSpectralPropagationGIN,
)


def main() -> None:
    client = inspect.getsource(
        HyTGSPGINPSAClient
    )
    model = inspect.getsource(
        GraphSpectralPropagationGIN
    )
    for token in (
        "PSA_MODE",
        "PSA_PLACEMENT",
        "psa_deployed_extra_upload_params",
        "graph_convs.",
    ):
        assert token in client
    for token in (
        "spectral_adapters",
        "layer_spectral_diagnostics",
        "shared_pre_activation",
        "spectral_recovery",
    ):
        assert token in model
    print("PASS: PSA source contract")


if __name__ == "__main__":
    main()
