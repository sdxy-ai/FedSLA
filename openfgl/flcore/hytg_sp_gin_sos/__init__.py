"""FedSLA-SOS package.

Concrete client/server classes are intentionally imported lazily by OpenFGL's
registration layer so utility-only tests do not require PyTorch Geometric.
"""

__all__ = ["HyTGSPGINSOSClient", "HyTGSPGINSOSServer"]
