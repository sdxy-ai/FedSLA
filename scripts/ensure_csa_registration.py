#!/usr/bin/env python3
from __future__ import annotations

import ast
import py_compile
import shutil
from datetime import datetime
from pathlib import Path


ENTRIES = [
    (
        "load_client",
        "HyTGSPGINCSASourceClient",
        '''    if args.fl_algorithm == "hytg_sp_gin_csa_source":
        from openfgl.flcore.hytg_sp_gin_csa.source_client import (
            HyTGSPGINCSASourceClient,
        )
        return HyTGSPGINCSASourceClient(
            args, client_id, data, data_dir, message_pool, device,
        )

''',
    ),
    (
        "load_server",
        "HyTGSPGINCSASourceServer",
        '''    if args.fl_algorithm == "hytg_sp_gin_csa_source":
        from openfgl.flcore.hytg_sp_gin_csa.source_server import (
            HyTGSPGINCSASourceServer,
        )
        return HyTGSPGINCSASourceServer(
            args, global_data, data_dir, message_pool, device,
        )

''',
    ),
    (
        "load_client",
        "HyTGSPGINCSATargetClient",
        '''    if args.fl_algorithm == "hytg_sp_gin_csa_target":
        from openfgl.flcore.hytg_sp_gin_csa.target_client import (
            HyTGSPGINCSATargetClient,
        )
        return HyTGSPGINCSATargetClient(
            args, client_id, data, data_dir, message_pool, device,
        )

''',
    ),
    (
        "load_server",
        "HyTGSPGINCSATargetServer",
        '''    if args.fl_algorithm == "hytg_sp_gin_csa_target":
        from openfgl.flcore.hytg_sp_gin_csa.target_server import (
            HyTGSPGINCSATargetServer,
        )
        return HyTGSPGINCSATargetServer(
            args, global_data, data_dir, message_pool, device,
        )

''',
    ),
]


def find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one top-level {name}, found {len(matches)}"
        )
    return matches[0]


def insertion_line(node: ast.FunctionDef) -> int:
    if (
        node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ):
        return int(node.body[0].end_lineno)
    return int(node.lineno)


def main() -> None:
    path = Path("openfgl/utils/basic_utils.py")
    source = path.read_text(encoding="utf-8")
    missing = [
        entry for entry in ENTRIES
        if entry[1] not in source
    ]
    if not missing:
        print("[SKIP] CSA registration already exists")
        return

    backup_dir = Path("results/code_backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / (
        "basic_utils.py.before_csa_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    shutil.copy2(path, backup)
    print("[BACKUP]", backup)

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    insertions = []
    for function_name, _, block in missing:
        insertions.append(
            (
                insertion_line(
                    find_function(tree, function_name)
                ),
                block,
            )
        )
    for index, block in sorted(insertions, reverse=True):
        lines.insert(index, block)

    patched = "".join(lines)
    ast.parse(patched)
    path.write_text(patched, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    print("[PATCHED] CSA source/target registration")


if __name__ == "__main__":
    main()
