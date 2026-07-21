#!/usr/bin/env python3
from __future__ import annotations

import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from openfgl.flcore.hytg_sp_gin_csa.source_client import (
    HyTGSPGINCSASourceClient,
)
from openfgl.flcore.hytg_sp_gin_csa.source_server import (
    HyTGSPGINCSASourceServer,
)
from openfgl.flcore.hytg_sp_gin_csa.target_client import (
    HyTGSPGINCSATargetClient,
)
from openfgl.flcore.hytg_sp_gin_csa.target_server import (
    HyTGSPGINCSATargetServer,
)


def main() -> None:
    source_client = inspect.getsource(
        HyTGSPGINCSASourceClient
    )
    source_server = inspect.getsource(
        HyTGSPGINCSASourceServer
    )
    target_client = inspect.getsource(
        HyTGSPGINCSATargetClient
    )
    target_server = inspect.getsource(
        HyTGSPGINCSATargetServer
    )
    for token in (
        "csa_descriptor",
        "csa_trained_response",
        "_train_spectral_readout",
    ):
        assert token in source_client
    for token in (
        "coldstart_source_bundle.pt",
        "global_state",
        "trained_response",
    ):
        assert token in source_server
    for token in (
        "nearest_adapter",
        "oracle_adapter",
        "oracle_source",
        "support_graph_count",
    ):
        assert token in target_client
    for token in (
        "CSA_BUNDLE",
        "coldstart_target_audit.csv",
    ):
        assert token in target_server
    print("PASS: CSA source contract")


if __name__ == "__main__":
    main()
