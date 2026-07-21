from __future__ import annotations

__all__ = ["HyTGSPGINUCRClient", "HyTGSPGINUCRServer"]


def __getattr__(name: str):
    if name == "HyTGSPGINUCRClient":
        from openfgl.flcore.hytg_sp_gin_ucr.client import (
            HyTGSPGINUCRClient,
        )
        return HyTGSPGINUCRClient
    if name == "HyTGSPGINUCRServer":
        from openfgl.flcore.hytg_sp_gin_ucr.server import (
            HyTGSPGINUCRServer,
        )
        return HyTGSPGINUCRServer
    raise AttributeError(name)
