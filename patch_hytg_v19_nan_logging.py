#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path


def patch_client(source: str) -> str:
    replacements = {
        "self._hytg_utility_global_score = math.nan":
            "self._hytg_utility_global_score = 0.0",
        "self._hytg_utility_cluster_score = math.nan":
            "self._hytg_utility_cluster_score = 0.0",
        "self._hytg_utility_selected_score = math.nan":
            "self._hytg_utility_selected_score = 0.0",
    }

    for old, new in replacements.items():
        source = source.replace(old, new)

    # The current v1.9 file contains both initialization and reset blocks.
    if "math.nan" in source:
        # Do not fail on unrelated math.nan usage unless it belongs to
        # utility score initialization.
        suspicious = [
            line
            for line in source.splitlines()
            if "math.nan" in line
            and "_hytg_utility_" in line
        ]
        if suspicious:
            raise RuntimeError(
                "Unpatched utility NaN assignments remain:\n"
                + "\n".join(suspicious)
            )

    ast.parse(source)
    return source


def patch_server(source: str) -> str:
    source = source.replace(
        'math.nan,\n                )',
        '0.0,\n                )',
    )
    source = source.replace(
        "allow_nan=True,",
        "allow_nan=False,",
    )

    ast.parse(source)
    return source


def backup_once(path: Path) -> None:
    backup = path.with_name(
        path.name + ".before_hytg_v19_nan_fix"
    )
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"[BACKUP] {backup}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replace ineligible HyTG utility NaN placeholders "
            "with zero and enforce strict JSON output."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    client = (
        repo
        / "openfgl/flcore/fedsla_hytg/client.py"
    )
    server = (
        repo
        / "openfgl/flcore/fedsla_hytg/server.py"
    )

    for path in [client, server]:
        if not path.is_file():
            raise SystemExit(f"Missing file: {path}")

    original_client = client.read_text(encoding="utf-8")
    original_server = server.read_text(encoding="utf-8")

    patched_client = patch_client(original_client)
    patched_server = patch_server(original_server)

    backup_once(client)
    backup_once(server)

    if patched_client != original_client:
        client.write_text(
            patched_client,
            encoding="utf-8",
        )
        print(f"[PATCHED] {client}")
    else:
        print(f"[UNCHANGED] {client}")

    if patched_server != original_server:
        server.write_text(
            patched_server,
            encoding="utf-8",
        )
        print(f"[PATCHED] {server}")
    else:
        print(f"[UNCHANGED] {server}")

    compile(
        client.read_text(encoding="utf-8"),
        str(client),
        "exec",
    )
    compile(
        server.read_text(encoding="utf-8"),
        str(server),
        "exec",
    )

    print(
        "[OK] HyTG v1.9 utility NaN placeholders removed; "
        "JSON logging is now strict."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())