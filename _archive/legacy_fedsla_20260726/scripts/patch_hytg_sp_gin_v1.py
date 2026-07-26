#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
from pathlib import Path


CLIENT_DISPATCH = '''    if args.fl_algorithm == "hytg_sp_gin":
        from openfgl.flcore.hytg_sp_gin.client import (
            HyTGSPGINClient,
        )
        return HyTGSPGINClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )
'''

SERVER_DISPATCH = '''    if args.fl_algorithm == "hytg_sp_gin":
        from openfgl.flcore.hytg_sp_gin.server import (
            HyTGSPGINServer,
        )
        return HyTGSPGINServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )
'''

PARSER_OPTIONS = '''    # HyTG-SP-GIN: parameter-free spectral probe
    parser.add_argument(
        "--sp_k",
        type=int,
        default=7,
    )
    parser.add_argument(
        "--sp_eps",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--sp_feature_norm",
        type=str,
        default="graph_fro",
        choices=[
            "none",
            "row_l2",
            "graph_fro",
        ],
    )
    parser.add_argument(
        "--sp_signature_mode",
        type=str,
        default="log_delta",
        choices=[
            "log_delta",
            "delta",
            "after",
        ],
    )
    parser.add_argument(
        "--sp_max_batches",
        type=int,
        default=0,
    )

'''

ARGS_MAPPING = '''    # HyTG-SP-GIN
    args.sp_k = cli.sp_k
    args.sp_eps = cli.sp_eps
    args.sp_feature_norm = (
        cli.sp_feature_norm
    )
    args.sp_signature_mode = (
        cli.sp_signature_mode
    )
    args.sp_max_batches = (
        cli.sp_max_batches
    )

'''

FIELDS = '''        "sp_k": args.sp_k,
        "sp_eps": args.sp_eps,
        "sp_feature_norm": args.sp_feature_norm,
        "sp_signature_mode": (
            args.sp_signature_mode
        ),
        "sp_max_batches": args.sp_max_batches,
'''


def find_function(
    tree: ast.Module,
    name: str,
) -> ast.FunctionDef:
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == name
        ):
            return node
    raise RuntimeError(
        f"Function {name!r} not found"
    )


def insert_after_docstring(
    source: str,
    function_name: str,
    insertion: str,
) -> str:
    tree = ast.parse(source)
    function = find_function(
        tree,
        function_name,
    )
    line_number = (
        function.body[0].lineno
    )

    if (
        isinstance(
            function.body[0],
            ast.Expr,
        )
        and isinstance(
            function.body[0].value,
            ast.Constant,
        )
        and isinstance(
            function.body[0].value.value,
            str,
        )
    ):
        line_number = (
            function.body[0].end_lineno
            + 1
        )

    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        line_number - 1,
        insertion,
    )
    return "".join(lines)


def assigned_args_attribute(
    node: ast.Assign,
    attribute: str,
) -> bool:
    return any(
        isinstance(target, ast.Attribute)
        and isinstance(
            target.value,
            ast.Name,
        )
        and target.value.id == "args"
        and target.attr == attribute
        for target in node.targets
    )


def patch_basic_utils(
    source: str,
) -> str:
    if '"hytg_sp_gin"' not in source:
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

    ast.parse(source)
    return source


def patch_run_exp(
    source: str,
) -> str:
    if "--sp_k" not in source:
        tree = ast.parse(source)
        parse_args = find_function(
            tree,
            "parse_args",
        )
        returns = [
            node
            for node
            in ast.walk(parse_args)
            if isinstance(
                node,
                ast.Return,
            )
        ]
        if len(returns) != 1:
            raise RuntimeError(
                "Expected one parse_args return"
            )

        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            returns[0].lineno - 1,
            PARSER_OPTIONS,
        )
        source = "".join(lines)

    if "args.sp_k =" not in source:
        tree = ast.parse(source)
        main = find_function(
            tree,
            "main",
        )

        anchors = [
            node
            for node in ast.walk(main)
            if (
                isinstance(node, ast.Assign)
                and assigned_args_attribute(
                    node,
                    "hytg_common_init",
                )
            )
        ]

        if not anchors:
            anchors = [
                node
                for node in ast.walk(main)
                if (
                    isinstance(
                        node,
                        ast.Assign,
                    )
                    and assigned_args_attribute(
                        node,
                        "cache_graph_batches",
                    )
                )
            ]

        if len(anchors) != 1:
            raise RuntimeError(
                "Could not locate run_exp "
                "argument-mapping anchor"
            )

        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            anchors[0].end_lineno,
            ARGS_MAPPING,
        )
        source = "".join(lines)

    if '"sp_k":' not in source:
        tree = ast.parse(source)
        main = find_function(
            tree,
            "main",
        )
        dictionaries = [
            node.value
            for node in ast.walk(main)
            if (
                isinstance(node, ast.Assign)
                and isinstance(
                    node.value,
                    ast.Dict,
                )
                and any(
                    isinstance(
                        target,
                        ast.Name,
                    )
                    and target.id == "fields"
                    for target in node.targets
                )
            )
        ]

        if len(dictionaries) != 1:
            raise RuntimeError(
                "Expected one fields dictionary"
            )

        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            dictionaries[0].end_lineno
            - 1,
            FIELDS,
        )
        source = "".join(lines)

    ast.parse(source)
    return source


def backup_once(
    path: Path,
) -> None:
    backup = path.with_name(
        path.name
        + ".before_hytg_sp_gin_v1"
    )
    if not backup.exists():
        shutil.copy2(
            path,
            backup,
        )
        print(f"[BACKUP] {backup}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    required = [
        repo
        / "openfgl/flcore/hytg_sp_gin/__init__.py",
        repo
        / "openfgl/flcore/hytg_sp_gin/model.py",
        repo
        / "openfgl/flcore/hytg_sp_gin/probe.py",
        repo
        / "openfgl/flcore/hytg_sp_gin/utils.py",
        repo
        / "openfgl/flcore/hytg_sp_gin/client.py",
        repo
        / "openfgl/flcore/hytg_sp_gin/server.py",
    ]
    for path in required:
        if not path.is_file():
            raise SystemExit(
                f"Missing package file: {path}"
            )

    basic_utils = (
        repo
        / "openfgl/utils/basic_utils.py"
    )
    run_exp = repo / "run_exp.py"

    for path in [
        basic_utils,
        run_exp,
    ]:
        if not path.is_file():
            raise SystemExit(
                f"Missing file: {path}"
            )

    patched_basic = patch_basic_utils(
        basic_utils.read_text(
            encoding="utf-8",
        )
    )
    patched_run = patch_run_exp(
        run_exp.read_text(
            encoding="utf-8",
        )
    )

    backup_once(basic_utils)
    backup_once(run_exp)

    basic_utils.write_text(
        patched_basic,
        encoding="utf-8",
    )
    run_exp.write_text(
        patched_run,
        encoding="utf-8",
    )

    for path in required + [
        basic_utils,
        run_exp,
    ]:
        py_compile.compile(
            str(path),
            doraise=True,
        )
        print(
            f"[COMPILE PASS] {path}"
        )

    print(
        "[OK] Registered "
        "--algorithm hytg_sp_gin"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
