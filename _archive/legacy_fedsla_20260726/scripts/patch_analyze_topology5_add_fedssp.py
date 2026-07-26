#!/usr/bin/env python3
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "scripts/analyze_topology5_bsr_v1.py"


def main() -> None:
    if not TARGET.is_file():
        raise FileNotFoundError(TARGET)

    source = TARGET.read_text(
        encoding="utf-8"
    )
    original = source

    if '"fedssp": "T7 FedSSP",' in source:
        print("[KEEP] FedSSP analyzer label already installed")
        return

    marker = '''    "bsr_full": "T6 FedSLA-BSR full",
'''
    replacement = '''    "bsr_full": "T6 FedSLA-BSR full",
    "fedssp": "T7 FedSSP",
'''

    if marker not in source:
        raise RuntimeError(
            "Could not find LABELS bsr_full marker in "
            "scripts/analyze_topology5_bsr_v1.py"
        )

    source = source.replace(
        marker,
        replacement,
        1,
    )
    ast.parse(source)

    backup = TARGET.with_name(
        TARGET.name + ".before_fedssp_label"
    )
    if not backup.exists():
        backup.write_text(
            original,
            encoding="utf-8",
        )
        print("[BACKUP]", backup.relative_to(ROOT))

    TARGET.write_text(
        source,
        encoding="utf-8",
    )
    print("[PASS] added FedSSP analyzer label")


if __name__ == "__main__":
    main()