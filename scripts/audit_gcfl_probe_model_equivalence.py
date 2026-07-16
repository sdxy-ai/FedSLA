#!/usr/bin/env python3
from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch


def inventory(model):
    return {
        name: {
            "shape": list(parameter.shape),
            "numel": int(parameter.numel()),
            "requires_grad": bool(parameter.requires_grad),
        }
        for name, parameter in model.named_parameters()
    }


def main() -> None:
    import openfgl.flcore.gcfl_plus.client as gc_client
    import openfgl.flcore.hytg_sp_gin.client as hy_client

    GIN = gc_client.GIN
    ProbeGIN = hy_client.ProbeGIN
    dims = dict(nfeat=8, nhid=64, nlayer=2, nclass=2, dropout=0.5)

    torch.manual_seed(1701)
    gc_model = GIN(**dims)

    torch.manual_seed(1701)
    probe_model = ProbeGIN(
        input_dim=dims["nfeat"],
        hid_dim=dims["nhid"],
        output_dim=dims["nclass"],
        num_layers=dims["nlayer"],
        dropout=dims["dropout"],
    )

    gc_inv = inventory(gc_model)
    probe_inv = inventory(probe_model)
    gc_keys = list(gc_inv)
    probe_keys = list(probe_inv)
    same_keys = gc_keys == probe_keys
    same_inventory = gc_inv == probe_inv
    gc_shared = {
        k: v for k, v in gc_inv.items() if k.startswith("graph_convs.")
    }
    probe_shared = {
        k: v for k, v in probe_inv.items() if k.startswith("graph_convs.")
    }

    state_copy = "NOT_ATTEMPTED"
    max_diff = None
    if same_keys and same_inventory:
        probe_model.load_state_dict(gc_model.state_dict(), strict=True)
        diffs = [
            float(
                torch.max(
                    torch.abs(
                        gc_model.state_dict()[key]
                        - probe_model.state_dict()[key]
                    )
                ).item()
            )
            for key in gc_model.state_dict()
        ]
        max_diff = max(diffs, default=0.0)
        state_copy = "PASS_EXACT" if max_diff == 0.0 else "FAIL"

    report = {
        "gc_class": f"{GIN.__module__}.{GIN.__name__}",
        "probe_class": f"{ProbeGIN.__module__}.{ProbeGIN.__name__}",
        "gc_signature": str(inspect.signature(GIN)),
        "probe_signature": str(inspect.signature(ProbeGIN)),
        "gc_total_numel": sum(p.numel() for p in gc_model.parameters()),
        "probe_total_numel": sum(p.numel() for p in probe_model.parameters()),
        "gc_shared_numel": sum(
            p.numel()
            for n, p in gc_model.named_parameters()
            if n.startswith("graph_convs.")
        ),
        "probe_shared_numel": sum(
            p.numel()
            for n, p in probe_model.named_parameters()
            if n.startswith("graph_convs.")
        ),
        "same_full_parameter_keys": same_keys,
        "same_full_parameter_inventory": same_inventory,
        "same_shared_parameter_inventory": gc_shared == probe_shared,
        "state_copy_status": state_copy,
        "state_max_abs_difference": max_diff,
        "gc_inventory": gc_inv,
        "probe_inventory": probe_inv,
    }

    output_dir = Path("results/analysis_gcfl_probe_model_equivalence")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "model_equivalence.json"
    text_path = output_dir / "model_equivalence.txt"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "=" * 120,
        "GCFL GIN VS HYTG ProbeGIN MODEL EQUIVALENCE",
        "=" * 120,
        f"GC class: {report['gc_class']}",
        f"Probe class: {report['probe_class']}",
        f"GC signature: {report['gc_signature']}",
        f"Probe signature: {report['probe_signature']}",
        f"Total numel: {report['gc_total_numel']} vs {report['probe_total_numel']}",
        f"Shared numel: {report['gc_shared_numel']} vs {report['probe_shared_numel']}",
        f"Same full keys: {report['same_full_parameter_keys']}",
        f"Same full inventory: {report['same_full_parameter_inventory']}",
        f"Same shared inventory: {report['same_shared_parameter_inventory']}",
        f"State copy: {state_copy}",
        f"State max difference: {max_diff}",
        "",
        "GC parameters:",
        *[f"  {k}: {v}" for k, v in gc_inv.items()],
        "",
        "Probe parameters:",
        *[f"  {k}: {v}" for k, v in probe_inv.items()],
        "",
    ]
    text = "\n".join(lines)
    text_path.write_text(text, encoding="utf-8")
    print(text)
    print("Saved:", text_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
