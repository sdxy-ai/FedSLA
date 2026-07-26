#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

# Make the repository root importable when this file is run as
# `python scripts/test_bscr_soft_agreement.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from openfgl.flcore.fedsla.bscr_utils import build_bscr_routing


def run_mode(responses, masks, mode):
    history = {}
    routes, lambdas, diagnostics = build_bscr_routing(
        responses,
        masks,
        list(range(responses.size(0))),
        history,
        tau=0.5,
        peer_k=-1,
        mutual_topk=True,
        lambda_max=0.5,
        lambda_floor=0.05,
        stability_threshold=0.5,
        alpha_min=0.5,
        alpha_max=0.9,
        agreement_gate=True,
        warmup_active=False,
        agreement_mode=mode,
        agreement_margin=0.0,
        agreement_temperature=0.25,
    )
    return routes, lambdas, diagnostics


def main():
    torch.manual_seed(7)
    base = torch.randn(1, 21, 4, 4)
    noise = 0.4 * torch.randn(10, 21, 4, 4)
    responses = base + noise
    responses = responses - responses.mean(dim=0, keepdim=True)

    masks = []
    for start, end in [(0, 7), (7, 14), (14, 21)]:
        mask = torch.zeros(21, dtype=torch.bool)
        mask[start:end] = True
        masks.append(mask)

    results = {}
    for mode in ["hard", "soft", "off"]:
        routes, lambdas, diagnostics = run_mode(
            responses, masks, mode
        )
        tensors = [
            routes,
            lambdas,
            diagnostics["raw_agreement"],
            diagnostics["agreement_gate"],
        ]
        if not all(torch.isfinite(t).all() for t in tensors):
            raise RuntimeError(f"Non-finite values in mode={mode}")
        if not torch.allclose(
            routes.sum(dim=2),
            torch.ones_like(routes.sum(dim=2)),
            atol=1e-5,
        ):
            raise RuntimeError(f"Invalid route rows in mode={mode}")

        results[mode] = {
            "lambda": float(lambdas.mean()),
            "gate": float(diagnostics["agreement_gate"].mean()),
            "raw": float(diagnostics["raw_agreement"].mean()),
            "peer_strength": float(
                (
                    lambdas
                    * (1.0 - diagnostics["self_retention"])
                ).mean()
            ),
        }

    print("=" * 72)
    print("BSCR Soft Agreement unit test")
    print("=" * 72)
    for mode in ["hard", "soft", "off"]:
        item = results[mode]
        print(
            f"{mode:5s} lambda={item['lambda']:.6f} "
            f"gate={item['gate']:.6f} "
            f"peer_strength={item['peer_strength']:.6f} "
            f"raw_cos={item['raw']:.6f}"
        )

    hard = results["hard"]["lambda"]
    soft = results["soft"]["lambda"]
    off = results["off"]["lambda"]
    if not hard <= soft <= off:
        raise RuntimeError(
            "Expected hard <= soft <= off, got "
            f"{hard:.6f}, {soft:.6f}, {off:.6f}"
        )
    print("[OK] hard <= soft <= off; all tensors are finite.")


if __name__ == "__main__":
    main()