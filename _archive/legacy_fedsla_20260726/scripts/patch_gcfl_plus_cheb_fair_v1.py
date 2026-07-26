#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
from pathlib import Path


CLIENT_DISPATCH = '''    if args.fl_algorithm == "gcfl_plus_cheb":
        from openfgl.flcore.gcfl_plus_cheb.client import (
            GCFLPlusChebClient,
        )
        return GCFLPlusChebClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )
'''

SERVER_DISPATCH = '''    if args.fl_algorithm == "gcfl_plus_cheb":
        from openfgl.flcore.gcfl_plus_cheb.server import (
            GCFLPlusChebServer,
        )
        return GCFLPlusChebServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )
'''


def find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise RuntimeError(f"Function {name!r} not found")


def insert_after_docstring(
    source: str,
    function_name: str,
    insertion: str,
) -> str:
    tree = ast.parse(source)
    function = find_function(tree, function_name)
    line_no = function.body[0].lineno

    if (
        isinstance(function.body[0], ast.Expr)
        and isinstance(function.body[0].value, ast.Constant)
        and isinstance(function.body[0].value.value, str)
    ):
        line_no = function.body[0].end_lineno + 1

    lines = source.splitlines(keepends=True)
    lines.insert(line_no - 1, insertion)
    return "".join(lines)


def patch_basic_utils(source: str) -> str:
    if '"gcfl_plus_cheb"' not in source:
        source = insert_after_docstring(
            source,
            "load_client",
            CLIENT_DISPATCH,
        )
        source = insert_after_docstring(
            source,
            "load_server",
            SERVER_DISPATCH,
        )

    rendered = ast.unparse(ast.parse(source))
    for token in [
        "GCFLPlusChebClient",
        "GCFLPlusChebServer",
        "gcfl_plus_cheb",
    ]:
        if token not in rendered:
            raise RuntimeError(f"basic_utils patch missing {token}")

    return source


def backup_once(path: Path) -> None:
    backup = path.with_name(
        path.name + ".before_gcfl_plus_cheb_fair_v1"
    )
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"[BACKUP] {backup}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    repo = args.repo.resolve()

    new_files = [
        repo / "openfgl/flcore/gcfl_plus_cheb/__init__.py",
        repo / "openfgl/flcore/gcfl_plus_cheb/client.py",
        repo / "openfgl/flcore/gcfl_plus_cheb/server.py",
    ]
    model = repo / "openfgl/model/fedsla_cheb.py"
    fedsla_client = repo / "openfgl/flcore/fedsla/client.py"
    basic_utils = repo / "openfgl/utils/basic_utils.py"

    for path in new_files + [model, fedsla_client, basic_utils]:
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    if "def global_state_dict(" not in model.read_text(encoding="utf-8"):
        raise RuntimeError("fedsla_cheb.py lacks global_state_dict()")
    if "class FedSLAClient" not in fedsla_client.read_text(encoding="utf-8"):
        raise RuntimeError("FedSLAClient not found")

    original = basic_utils.read_text(encoding="utf-8")
    patched = patch_basic_utils(original)
    ast.parse(patched)

    backup_once(basic_utils)
    basic_utils.write_text(patched, encoding="utf-8")

    for path in new_files + [basic_utils]:
        py_compile.compile(str(path), doraise=True)
        print(f"[COMPILE PASS] {path}")

    print("[OK] Registered --algorithm gcfl_plus_cheb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
