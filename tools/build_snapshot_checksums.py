#!/usr/bin/env python3
"""Build SHA256SUMS from the present-file rows of a repository audit inventory."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    audit = (root / args.audit).resolve()
    output = (root / args.output).resolve()
    paths: set[str] = set()
    with audit.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("kind") == "file" and row.get("status") == "present":
                paths.add(row["path"])

    missing = [item for item in sorted(paths) if not (root / item).is_file()]
    if missing:
        raise FileNotFoundError("inventory files disappeared:\n" + "\n".join(missing))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for item in sorted(paths):
            handle.write(f"{sha256(root / item)}  {item}\n")
    print(f"[SHA256SUMS] {output}; files={len(paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
