#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path


path = Path(
    "openfgl/flcore/fedsla_xn/data.py"
)

if not path.is_file():
    raise RuntimeError(
        "Run from the OpenFGL repository root"
    )

text = path.read_text(encoding="utf-8")

old = '''    if normalized in {
        "Cora",
        "CiteSeer",
        "PubMed",
    }:
        dataset = Planetoid(
            root=dataset_root,
            name=normalized,
            transform=transform,
        )
        data = dataset[0]
'''

new = '''    if normalized in {
        "Cora",
        "CiteSeer",
        "PubMed",
    }:
        cache_path = (
            Path(dataset_root)
            / "linqs_data.pt"
        )
        if not cache_path.is_file():
            raise RuntimeError(
                "Missing offline LINQS cache: "
                f"{cache_path}. Run "
                "python scripts/"
                "prepare_fedsla_xn_linqs.py "
                "--download"
            )
        try:
            payload = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            payload = torch.load(
                cache_path,
                map_location="cpu",
            )
        data = payload["data"]
        data = transform(data)
'''

if old not in text:
    if "linqs_data.pt" in text:
        print(
            "[SKIP] LINQS cache loader "
            "already installed"
        )
        raise SystemExit(0)

    raise RuntimeError(
        "Planetoid loader block not found. "
        "Inspect data.py before modifying it."
    )

backup = path.with_suffix(
    ".py.before_linqs_v8"
)

if not backup.exists():
    shutil.copy2(path, backup)

path.write_text(
    text.replace(old, new, 1),
    encoding="utf-8",
)

print(f"[BACKUP] {backup}")
print(f"[UPDATED] {path}")
