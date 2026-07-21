#!/usr/bin/env python3
from __future__ import annotations

import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from openfgl.flcore.hytg_sp_gin_sos.client import HyTGSPGINSOSClient
from openfgl.flcore.hytg_sp_gin_sos.model import GraphSparseOrderSpectralGIN


def main() -> None:
    client = inspect.getsource(HyTGSPGINSOSClient)
    model = inspect.getsource(GraphSparseOrderSpectralGIN)
    for token in (
        "SOS_MODE",
        "SOS_POLICY",
        "_run_crossfit_audit",
        "_run_spectral_stage",
        "sos_deployed_extra_upload_params",
    ):
        assert token in client
    for token in (
        "spectral_order_mask",
        "set_order_mask",
        "masked_response_matrix",
        "return super().forward(data)",
    ):
        assert token in model
    print("PASS: SOS source contract")


if __name__ == "__main__":
    main()
