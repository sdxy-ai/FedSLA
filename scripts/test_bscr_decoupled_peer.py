#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from openfgl.flcore.fedsla.bscr_utils import build_bscr_routing


def run(mode: str):
    torch.manual_seed(11)
    base = torch.randn(1, 21, 4, 4)
    responses = base + 0.35 * torch.randn(10, 21, 4, 4)
    responses = responses - responses.mean(dim=0, keepdim=True)

    masks = []
    for start, end in [(0, 7), (7, 14), (14, 21)]:
        mask = torch.zeros(21, dtype=torch.bool)
        mask[start:end] = True
        masks.append(mask)

    routes, lambdas, diagnostics = build_bscr_routing(
        responses,
        masks,
        list(range(10)),
        {},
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
        agreement_mode="hard",
        agreement_margin=0.0,
        agreement_temperature=0.25,
        strength_mode=mode,
        peer_lambda_max=0.25,
    )
    return routes, lambdas, diagnostics


def main() -> int:
    coupled = run("coupled")
    decoupled = run("decoupled_peer")

    for name, result in [
        ("coupled", coupled),
        ("decoupled", decoupled),
    ]:
        routes, lambdas, diagnostics = result
        tensors = [
            routes,
            lambdas,
            diagnostics["lambda_self"],
            diagnostics["lambda_peer"],
        ]
        if not all(torch.isfinite(x).all() for x in tensors):
            raise RuntimeError(f"Non-finite tensor in {name}")
        if not torch.allclose(
            routes.sum(dim=2),
            torch.ones_like(routes.sum(dim=2)),
            atol=1e-5,
        ):
            raise RuntimeError(f"Route normalization failed in {name}")

    c_diag = coupled[2]
    d_diag = decoupled[2]

    c_self = float(c_diag["lambda_self"].mean().item())
    d_self = float(d_diag["lambda_self"].mean().item())
    c_peer = float(c_diag["lambda_peer"].mean().item())
    d_peer = float(d_diag["lambda_peer"].mean().item())

    print("=" * 72)
    print("BSCR decoupled peer-strength unit test")
    print("=" * 72)
    print(
        f"coupled   self={c_self:.6f} "
        f"peer={c_peer:.6f} "
        f"total={float(coupled[1].mean().item()):.6f}"
    )
    print(
        f"decoupled self={d_self:.6f} "
        f"peer={d_peer:.6f} "
        f"total={float(decoupled[1].mean().item()):.6f}"
    )

    if abs(c_self - d_self) > 1e-6:
        raise RuntimeError(
            "Decoupled mode did not preserve coupled self strength"
        )
    if not d_peer > c_peer:
        raise RuntimeError(
            "Decoupled mode did not increase peer strength"
        )

    print("[OK] Self strength preserved; peer strength increased.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())