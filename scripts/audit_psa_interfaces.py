#!/usr/bin/env python3
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.model import GraphSpectralReadoutGIN
from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer
from openfgl.flcore.hytg_sp_gin_psa.client import HyTGSPGINPSAClient
from openfgl.flcore.hytg_sp_gin_psa.model import GraphSpectralPropagationGIN
from openfgl.flcore.hytg_sp_gin_psa.server import HyTGSPGINPSAServer
from openfgl.utils import basic_utils


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/psa_interface_audit"),
    )
    args = parser.parse_args()

    checks = {
        "client_subclass": issubclass(
            HyTGSPGINPSAClient, HyTGSPGINClient
        ),
        "model_subclass": issubclass(
            GraphSpectralPropagationGIN,
            GraphSpectralReadoutGIN,
        ),
        "server_subclass": issubclass(
            HyTGSPGINPSAServer, HyTGSPGINServer
        ),
        "client_registered": (
            "HyTGSPGINPSAClient"
            in inspect.getsource(basic_utils.load_client)
        ),
        "server_registered": (
            "HyTGSPGINPSAServer"
            in inspect.getsource(basic_utils.load_server)
        ),
        "shared_scope_graph_convs": (
            HyTGSPGINClient.SHARED_PREFIX == "graph_convs."
        ),
        "parent_has_spectral_train": hasattr(
            HyTGSPGINClient, "_train_spectral_readout"
        ),
        "parent_has_protocol_loaders": hasattr(
            HyTGSPGINClient, "_spectral_protocol_loaders"
        ),
        "psa_has_layer_diagnostics": hasattr(
            GraphSpectralPropagationGIN,
            "layer_spectral_diagnostics",
        ),
    }
    decision = "PASS" if all(checks.values()) else "FAIL"
    payload = {
        "decision": decision,
        "checks": checks,
        "repo": str(REPO),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "psa_interface_audit.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# PSA interface audit",
        "",
        f"Decision: **{decision}**",
        "",
    ]
    lines.extend(
        f"- {'PASS' if value else 'FAIL'}: `{key}`"
        for key, value in checks.items()
    )
    (args.output_dir / "psa_interface_audit.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines))
    if decision != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
