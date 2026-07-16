#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="OpenFGL repository root.",
    )
    return parser.parse_args()


def ensure_repo(repo: Path) -> None:
    required = [
        repo / "openfgl" / "__init__.py",
        repo / "openfgl" / "flcore" / "gcfl_plus" / "client.py",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)


def current_openfgl_path(repo: Path) -> Path:
    sys.path.insert(0, str(repo))
    import openfgl

    return Path(openfgl.__file__).resolve()


def find_class_file(
    root: Path,
    class_name: str,
) -> list[Path]:
    matches: list[Path] = []

    for path in root.rglob("*.py"):
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue

        if any(
            isinstance(node, ast.ClassDef)
            and node.name == class_name
            for node in tree.body
        ):
            matches.append(path)

    return sorted(matches)


def module_name(repo: Path, path: Path) -> str:
    relative = path.resolve().relative_to(repo.resolve())
    return ".".join(relative.with_suffix("").parts)


def instantiate(
    cls: type,
    values: dict[str, Any],
):
    signature = inspect.signature(cls)
    kwargs = {}

    aliases = {
        "nfeat": "input_dim",
        "input_dim": "input_dim",
        "in_dim": "input_dim",
        "num_features": "input_dim",
        "nhid": "hidden_dim",
        "hid_dim": "hidden_dim",
        "hidden_dim": "hidden_dim",
        "nclass": "output_dim",
        "output_dim": "output_dim",
        "out_dim": "output_dim",
        "num_classes": "output_dim",
        "nlayer": "num_layers",
        "num_layers": "num_layers",
        "dropout": "dropout",
    }

    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        if name in aliases:
            kwargs[name] = values[aliases[name]]
        elif parameter.default is inspect.Parameter.empty:
            raise RuntimeError(
                f"Cannot instantiate {cls.__module__}.{cls.__name__}: "
                f"unsupported required argument {name!r}; "
                f"signature={signature}"
            )

    return cls(**kwargs)


def inventory(model: torch.nn.Module) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "shape": list(parameter.shape),
            "numel": int(parameter.numel()),
            "requires_grad": bool(parameter.requires_grad),
        }
        for name, parameter in model.named_parameters()
    }


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    ensure_repo(repo)

    imported_openfgl = current_openfgl_path(repo)
    expected_openfgl = (repo / "openfgl" / "__init__.py").resolve()

    print("[REPO]", repo)
    print("[IMPORTED OPENFGL]", imported_openfgl)
    print("[EXPECTED OPENFGL]", expected_openfgl)

    if imported_openfgl != expected_openfgl:
        raise RuntimeError(
            "Python is importing a different OpenFGL checkout. "
            "Activate the correct environment and run from the repository root."
        )

    flcore = repo / "openfgl" / "flcore"
    probe_files = find_class_file(flcore, "ProbeGIN")

    print("[ProbeGIN candidates]")
    for path in probe_files:
        print(" ", path)

    if not probe_files:
        hytg_paths = sorted(
            path
            for path in flcore.rglob("*")
            if "hytg" in path.name.lower()
        )
        print("[HyTG-like paths]")
        for path in hytg_paths:
            print(" ", path)

        expected_dir = flcore / "hytg_sp_gin"
        print("[Expected package exists]", expected_dir.exists())
        print(
            "[Expected __init__.py exists]",
            (expected_dir / "__init__.py").is_file(),
        )
        print(
            "[Expected client.py exists]",
            (expected_dir / "client.py").is_file(),
        )
        print(
            "[Expected model.py exists]",
            (expected_dir / "model.py").is_file(),
        )
        raise RuntimeError(
            "No ProbeGIN class was found under openfgl/flcore. "
            "The alpha0/HyTG package is missing or the active branch is incomplete."
        )

    if len(probe_files) > 1:
        preferred = [
            path
            for path in probe_files
            if "hytg_sp_gin" in str(path)
        ]
        if len(preferred) == 1:
            probe_path = preferred[0]
        else:
            raise RuntimeError(
                "Multiple ProbeGIN definitions found. "
                f"Candidates: {probe_files}"
            )
    else:
        probe_path = probe_files[0]

    gc_module = importlib.import_module(
        "openfgl.flcore.gcfl_plus.client"
    )
    probe_module_name = module_name(repo, probe_path)
    probe_module = importlib.import_module(probe_module_name)

    GIN = getattr(gc_module, "GIN")
    ProbeGIN = getattr(probe_module, "ProbeGIN")

    values = {
        "input_dim": 8,
        "hidden_dim": 64,
        "output_dim": 2,
        "num_layers": 2,
        "dropout": 0.5,
    }

    torch.manual_seed(1701)
    gc_model = instantiate(GIN, values)

    torch.manual_seed(1701)
    probe_model = instantiate(ProbeGIN, values)

    gc_inventory = inventory(gc_model)
    probe_inventory = inventory(probe_model)

    gc_shared = {
        name: item
        for name, item in gc_inventory.items()
        if name.startswith("graph_convs.")
    }
    probe_shared = {
        name: item
        for name, item in probe_inventory.items()
        if name.startswith("graph_convs.")
    }

    same_keys = list(gc_inventory) == list(probe_inventory)
    same_inventory = gc_inventory == probe_inventory
    same_shared = gc_shared == probe_shared

    state_copy_status = "NOT_ATTEMPTED"
    state_max_abs_difference = None

    if same_keys and same_inventory:
        probe_model.load_state_dict(
            gc_model.state_dict(),
            strict=True,
        )
        differences = [
            float(
                torch.max(
                    torch.abs(
                        gc_model.state_dict()[name]
                        - probe_model.state_dict()[name]
                    )
                ).item()
            )
            for name in gc_model.state_dict()
        ]
        state_max_abs_difference = max(differences, default=0.0)
        state_copy_status = (
            "PASS_EXACT"
            if state_max_abs_difference == 0.0
            else "FAIL"
        )

    result = {
        "repo": str(repo),
        "imported_openfgl": str(imported_openfgl),
        "probe_file": str(probe_path),
        "probe_module": probe_module_name,
        "gc_class": f"{GIN.__module__}.{GIN.__name__}",
        "probe_class": f"{ProbeGIN.__module__}.{ProbeGIN.__name__}",
        "gc_signature": str(inspect.signature(GIN)),
        "probe_signature": str(inspect.signature(ProbeGIN)),
        "gc_total_numel": int(
            sum(parameter.numel() for parameter in gc_model.parameters())
        ),
        "probe_total_numel": int(
            sum(parameter.numel() for parameter in probe_model.parameters())
        ),
        "same_full_parameter_keys": same_keys,
        "same_full_parameter_inventory": same_inventory,
        "same_shared_parameter_inventory": same_shared,
        "state_copy_status": state_copy_status,
        "state_max_abs_difference": state_max_abs_difference,
        "gc_inventory": gc_inventory,
        "probe_inventory": probe_inventory,
    }

    output_dir = (
        repo
        / "results"
        / "analysis_gcfl_probe_model_equivalence_v2"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "model_equivalence.json"
    text_path = output_dir / "model_equivalence.txt"

    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "=" * 120,
        "GCFL GIN VS DYNAMICALLY LOCATED ProbeGIN",
        "=" * 120,
        f"Probe file: {probe_path}",
        f"Probe module: {probe_module_name}",
        f"GC class: {result['gc_class']}",
        f"Probe class: {result['probe_class']}",
        f"GC signature: {result['gc_signature']}",
        f"Probe signature: {result['probe_signature']}",
        f"Total numel: {result['gc_total_numel']} vs "
        f"{result['probe_total_numel']}",
        f"Same full keys: {same_keys}",
        f"Same full inventory: {same_inventory}",
        f"Same shared inventory: {same_shared}",
        f"State copy: {state_copy_status}",
        f"State max abs difference: {state_max_abs_difference}",
        "",
    ]

    text = "\n".join(lines)
    text_path.write_text(text, encoding="utf-8")
    print(text)
    print("Saved:", text_path)
    print("Saved:", json_path)

    if not same_shared:
        raise SystemExit(2)


if __name__ == "__main__":
    main()