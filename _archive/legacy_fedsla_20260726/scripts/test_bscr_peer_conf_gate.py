#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from openfgl.flcore.fedsla.bscr_utils import (
    build_bscr_routing,
)


def run(threshold: float):
    torch.manual_seed(17)
    base = torch.randn(1, 21, 4, 4)
    responses = (
        base
        + 0.45 * torch.randn(10, 21, 4, 4)
    )
    responses = (
        responses
        - responses.mean(dim=0, keepdim=True)
    )

    masks = []
    for start, end in [(0, 7), (7, 14), (14, 21)]:
        mask = torch.zeros(21, dtype=torch.bool)
        mask[start:end] = True
        masks.append(mask)

    return build_bscr_routing(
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
        strength_mode="decoupled_peer",
        peer_lambda_max=0.25,
        peer_conf_threshold=threshold,
    )


def main() -> int:
    ungated = run(0.0)
    gated = run(0.4)

    for name, result in [
        ("ungated", ungated),
        ("gated", gated),
    ]:
        routes, _, diagnostics = result
        tensors = [
            routes,
            diagnostics["lambda_self"],
            diagnostics["lambda_peer"],
            diagnostics["peer_conf_gate"],
        ]
        if not all(
            torch.isfinite(tensor).all()
            for tensor in tensors
        ):
            raise RuntimeError(
                f"Non-finite tensor in {name}"
            )
        if not torch.allclose(
            routes.sum(dim=2),
            torch.ones_like(routes.sum(dim=2)),
            atol=1e-5,
        ):
            raise RuntimeError(
                f"Route normalization failed in {name}"
            )

    u_diag = ungated[2]
    g_diag = gated[2]

    u_self = float(
        u_diag["lambda_self"].mean().item()
    )
    g_self = float(
        g_diag["lambda_self"].mean().item()
    )
    u_peer = float(
        u_diag["lambda_peer"].mean().item()
    )
    g_peer = float(
        g_diag["lambda_peer"].mean().item()
    )
    active = float(
        g_diag["peer_conf_gate"].mean().item()
    )

    print("=" * 72)
    print("BSCR peer-confidence gate unit test")
    print("=" * 72)
    print(
        f"ungated self={u_self:.6f} "
        f"peer={u_peer:.6f}"
    )
    print(
        f"gated   self={g_self:.6f} "
        f"peer={g_peer:.6f} "
        f"active_fraction={active:.6f}"
    )

    if abs(u_self - g_self) > 1e-6:
        raise RuntimeError(
            "Confidence gate changed self strength"
        )
    if not g_peer <= u_peer + 1e-12:
        raise RuntimeError(
            "Confidence gate did not reduce peer strength"
        )
    if not 0.0 < active < 1.0:
        raise RuntimeError(
            "Synthetic test did not produce a partial gate"
        )

    print(
        "[OK] Self unchanged; low-confidence "
        "peer terms were removed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())