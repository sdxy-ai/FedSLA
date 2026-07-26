#!/usr/bin/env python3
from __future__ import annotations

import inspect

from openfgl.flcore.hytg_sp_gin_gsp.client import (
    HyTGSPGINGSPClient,
)
from openfgl.flcore.hytg_sp_gin_gsp.model import (
    GraphConditionedSpectralReadout,
)
import openfgl.flcore.hytg_sp_gin_gsp.server as server_module


def main() -> None:
    client_source = inspect.getsource(HyTGSPGINGSPClient)
    model_source = inspect.getsource(GraphConditionedSpectralReadout)
    server_source = inspect.getsource(server_module)

    required_client = [
        "GSP_MODE",
        "gsp_deployed_extra_upload_params",
        "_collect_probe_rows",
        "_collect_route_rows",
    ]
    required_server = [
        "gsp_instance_probe.csv",
        "gsp_instance_routes.csv",
    ]
    required_model = [
        "expert_order_factors",
        "expert_channel_factors",
        "routing_weights",
        "instance_spectral_fingerprint",
    ]
    assert all(token in client_source for token in required_client)
    assert all(token in server_source for token in required_server)
    assert all(token in model_source for token in required_model)
    print("PASS: GSP source contract")


if __name__ == "__main__":
    main()
