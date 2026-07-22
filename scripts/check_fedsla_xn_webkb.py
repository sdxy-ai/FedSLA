#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path("data/fedsla_xn")
failed = False

for name in ("Texas", "Cornell", "Wisconsin"):
    raw = ROOT / name / name.lower() / "raw"
    print(f"\n[{name}] {raw}")
    for filename in (
        "out1_node_feature_label.txt",
        "out1_graph_edges.txt",
    ):
        path = raw / filename
        size = (
            path.stat().st_size
            if path.is_file()
            else -1
        )
        status = (
            "OK"
            if size > 0
            else "MISSING/EMPTY"
        )
        print(
            f"  {status:13s} "
            f"{size:10d}  {filename}"
        )
        failed = failed or size <= 0

if failed:
    print(
        "\nAt least one required file is "
        "missing or empty.",
        file=sys.stderr,
    )
    raise SystemExit(1)

print("\nPASS: manual WebKB raw files")
