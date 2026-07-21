#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from openfgl.flcore.hytg_sp_gin_csa.utils import safe_torch_load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    payload = safe_torch_load(str(args.bundle))
    required = {
        "schema_version",
        "global_state",
        "sources",
        "config",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise SystemExit(f"Missing bundle keys: {missing}")
    sources = list(payload["sources"])
    if not sources:
        raise SystemExit("Bundle has no sources")
    shapes = {
        tuple(torch.as_tensor(source["trained_response"]).shape)
        for source in sources
    }
    descriptor_dims = {
        int(torch.as_tensor(source["descriptor"]).numel())
        for source in sources
    }
    if len(shapes) != 1:
        raise SystemExit(f"Response shapes differ: {shapes}")
    if len(descriptor_dims) != 1:
        raise SystemExit(
            f"Descriptor dimensions differ: {descriptor_dims}"
        )
    print("PASS: cold-start source bundle")
    print("holdout:", payload.get("holdout", ""))
    print("seed:", payload.get("seed", ""))
    print("sources:", len(sources))
    print("response_shape:", next(iter(shapes)))
    print("descriptor_dim:", next(iter(descriptor_dims)))


if __name__ == "__main__":
    main()
