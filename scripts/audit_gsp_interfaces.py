#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.model import GraphSpectralReadoutGIN
from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer
from openfgl.flcore.hytg_sp_gin_gsp.client import HyTGSPGINGSPClient
from openfgl.flcore.hytg_sp_gin_gsp.model import GraphSpectralReadoutGINGSP
from openfgl.flcore.hytg_sp_gin_gsp.server import HyTGSPGINGSPServer
from openfgl.utils import basic_utils


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/gsp_interface_audit"),
    )
    args = parser.parse_args()

    required_client_methods = [
        "_spectral_protocol_loaders",
        "_limited_batches",
        "_batch_to_device",
        "_train_loader",
        "_probe_loader",
    ]
    parent_client_source = inspect.getsource(HyTGSPGINClient)
    parent_server_source = inspect.getsource(HyTGSPGINServer)
    load_client_source = inspect.getsource(basic_utils.load_client)
    load_server_source = inspect.getsource(basic_utils.load_server)

    checks = {
        "gsp_client_subclasses_parent": issubclass(
            HyTGSPGINGSPClient,
            HyTGSPGINClient,
        ),
        "gsp_model_subclasses_parent": issubclass(
            GraphSpectralReadoutGINGSP,
            GraphSpectralReadoutGIN,
        ),
        "gsp_server_subclasses_parent": issubclass(
            HyTGSPGINGSPServer,
            HyTGSPGINServer,
        ),
        "parent_shared_prefix_graph_convs": (
            getattr(HyTGSPGINClient, "SHARED_PREFIX", None)
            == "graph_convs."
        ),
        "parent_spectral_prefix_readout": (
            getattr(HyTGSPGINClient, "SPECTRAL_PREFIX", None)
            == "spectral_readout."
        ),
        "parent_gate_zero_identity_token": (
            "if gate_value <= 0.0" in inspect.getsource(
                GraphSpectralReadoutGIN.forward
            )
        ),
        "parent_server_result_dir": "_result_dir" in parent_server_source,
        "client_registered": "HyTGSPGINGSPClient" in load_client_source,
        "server_registered": "HyTGSPGINGSPServer" in load_server_source,
    }
    for name in required_client_methods:
        checks[f"parent_client_method:{name}"] = hasattr(
            HyTGSPGINClient,
            name,
        )

    passed = all(bool(value) for value in checks.values())
    record = {
        "passed": passed,
        "checks": checks,
        "parent_client_file": inspect.getfile(HyTGSPGINClient),
        "parent_model_file": inspect.getfile(GraphSpectralReadoutGIN),
        "parent_server_file": inspect.getfile(HyTGSPGINServer),
        "gsp_client_file": inspect.getfile(HyTGSPGINGSPClient),
        "gsp_model_file": inspect.getfile(GraphSpectralReadoutGINGSP),
        "gsp_server_file": inspect.getfile(HyTGSPGINGSPServer),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "gsp_interface_audit.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# GSP interface audit",
        "",
        f"Overall: {'PASS' if passed else 'FAIL'}",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {'PASS' if value else 'FAIL'}: `{key}`")
    (args.output_dir / "gsp_interface_audit.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(record, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
