#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
from pathlib import Path
from typing import Optional


CLIENT_DISPATCH = '''    if args.fl_algorithm == "fedsla_hytg":
        from openfgl.flcore.fedsla_hytg.client import (
            FedSLAHyTGClient,
        )
        return FedSLAHyTGClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )
'''

SERVER_DISPATCH = '''    if args.fl_algorithm == "fedsla_hytg":
        from openfgl.flcore.fedsla_hytg.server import (
            FedSLAHyTGServer,
        )
        return FedSLAHyTGServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )
'''

PARSER_OPTIONS = '''    # FedSLA-HyTG v1
    parser.add_argument(
        "--hytg_mode",
        type=str,
        default="cluster_adapter",
        choices=[
            "cluster_only",
            "cluster_adapter",
        ],
    )
    parser.add_argument(
        "--hytg_seq_length",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--hytg_split_start",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--hytg_split_dispersion",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--hytg_min_cluster_size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--hytg_max_clusters",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--hytg_standardize",
        type=int,
        default=0,
        choices=[0, 1],
    )
    parser.add_argument(
        "--hytg_signature_layer",
        type=str,
        default="conv2",
    )
    parser.add_argument(
        "--hytg_common_init",
        type=int,
        default=1,
        choices=[0, 1],
    )

'''

ARGS_MAPPING = '''    # FedSLA-HyTG v1
    args.hytg_mode = cli.hytg_mode
    args.hytg_seq_length = cli.hytg_seq_length
    args.hytg_split_start = cli.hytg_split_start
    args.hytg_split_dispersion = (
        cli.hytg_split_dispersion
    )
    args.hytg_min_cluster_size = (
        cli.hytg_min_cluster_size
    )
    args.hytg_max_clusters = cli.hytg_max_clusters
    args.hytg_standardize = bool(
        cli.hytg_standardize
    )
    args.hytg_signature_layer = (
        cli.hytg_signature_layer
    )
    args.hytg_common_init = bool(
        cli.hytg_common_init
    )

'''

FIELDS = '''        "hytg_mode": args.hytg_mode,
        "hytg_seq_length": args.hytg_seq_length,
        "hytg_split_start": args.hytg_split_start,
        "hytg_split_dispersion": (
            args.hytg_split_dispersion
        ),
        "hytg_min_cluster_size": (
            args.hytg_min_cluster_size
        ),
        "hytg_max_clusters": args.hytg_max_clusters,
        "hytg_standardize": args.hytg_standardize,
        "hytg_signature_layer": (
            args.hytg_signature_layer
        ),
        "hytg_common_init": args.hytg_common_init,
'''


def compile_file(path: Path) -> None:
    py_compile.compile(
        str(path),
        doraise=True,
    )


def backup_once(path: Path) -> Path:
    backup = path.with_name(
        path.name + ".before_hytg_v1"
    )
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"[BACKUP] {backup}")
    return backup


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
    line_no = function.body[0].lineno
    if (
        isinstance(function.body[0], ast.Expr)
        and isinstance(
            function.body[0].value,
            ast.Constant,
        )
        and isinstance(
            function.body[0].value.value,
            str,
        )
    ):
        line_no = function.body[0].end_lineno + 1

    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        line_no - 1,
        insertion,
    )
    return "".join(lines)


def patch_basic_utils(source: str) -> str:
    if '"fedsla_hytg"' not in source:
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

    tree = ast.parse(source)
    rendered = ast.unparse(tree)
    required = [
        "FedSLAHyTGClient",
        "FedSLAHyTGServer",
        "fedsla_hytg",
    ]
    for token in required:
        if token not in rendered:
            raise RuntimeError(
                f"basic_utils validation missing {token}"
            )
    return source


def patch_run_exp(source: str) -> str:
    tree = ast.parse(source)

    if "--hytg_mode" not in source:
        parse_args = find_function(
            tree,
            "parse_args",
        )
        returns = [
            node
            for node in ast.walk(parse_args)
            if isinstance(node, ast.Return)
        ]
        if len(returns) != 1:
            raise RuntimeError(
                "Expected exactly one return in parse_args()"
            )
        insertion_line = returns[0].lineno
        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            insertion_line - 1,
            PARSER_OPTIONS,
        )
        source = "".join(lines)

    if "args.hytg_mode =" not in source:
        tree = ast.parse(source)
        main = find_function(tree, "main")
        anchors = []
        for node in ast.walk(main):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(
                        target.value,
                        ast.Name,
                    )
                    and target.value.id == "args"
                    and target.attr
                    == "adapter_gate_metric"
                ):
                    anchors.append(node)
        if len(anchors) != 1:
            raise RuntimeError(
                "Expected args.adapter_gate_metric "
                f"assignment once, found {len(anchors)}"
            )
        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            anchors[0].end_lineno,
            ARGS_MAPPING,
        )
        source = "".join(lines)

    if '"hytg_mode": args.hytg_mode' not in source:
        tree = ast.parse(source)
        main = find_function(tree, "main")
        fields_assignments = []
        for node in ast.walk(main):
            if not isinstance(node, ast.Assign):
                continue
            if any(
                isinstance(target, ast.Name)
                and target.id == "fields"
                for target in node.targets
            ) and isinstance(node.value, ast.Dict):
                fields_assignments.append(node)
        if len(fields_assignments) != 1:
            raise RuntimeError(
                "Expected one fields dictionary, found "
                f"{len(fields_assignments)}"
            )

        dictionary = fields_assignments[0].value
        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            dictionary.end_lineno - 1,
            FIELDS,
        )
        source = "".join(lines)

    tree = ast.parse(source)
    rendered = ast.unparse(tree)
    required = [
        "--hytg_mode",
        "args.hytg_mode = cli.hytg_mode",
        "'hytg_mode': args.hytg_mode",
        "hytg_split_dispersion",
        "hytg_signature_layer",
    ]
    for token in required:
        if token not in rendered:
            raise RuntimeError(
                f"run_exp validation missing {token}"
            )
    return source


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    required_new = [
        repo
        / "openfgl/flcore/fedsla_hytg/client.py",
        repo
        / "openfgl/flcore/fedsla_hytg/server.py",
        repo
        / "openfgl/flcore/fedsla_hytg/utils.py",
    ]
    for path in required_new:
        if not path.is_file():
            raise SystemExit(
                f"Missing extracted HyTG file: {path}"
            )

    basic_utils = (
        repo / "openfgl/utils/basic_utils.py"
    )
    run_exp = repo / "run_exp.py"
    model = (
        repo / "openfgl/model/fedsla_cheb.py"
    )
    fedsla_client = (
        repo / "openfgl/flcore/fedsla/client.py"
    )

    for path in [
        basic_utils,
        run_exp,
        model,
        fedsla_client,
    ]:
        if not path.is_file():
            raise SystemExit(
                f"Missing required repository file: {path}"
            )

    model_source = model.read_text(
        encoding="utf-8",
    )
    client_source = fedsla_client.read_text(
        encoding="utf-8",
    )
    if "def global_state_dict(" not in model_source:
        raise RuntimeError(
            "fedsla_cheb.py lacks global_state_dict()"
        )
    if "class FedSLAClient" not in client_source:
        raise RuntimeError(
            "FedSLAClient was not found"
        )

    original_basic = basic_utils.read_text(
        encoding="utf-8",
    )
    original_run = run_exp.read_text(
        encoding="utf-8",
    )

    patched_basic = patch_basic_utils(
        original_basic
    )
    patched_run = patch_run_exp(
        original_run
    )
    ast.parse(patched_basic)
    ast.parse(patched_run)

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

    for path in required_new + [
        basic_utils,
        run_exp,
    ]:
        compile_file(path)
        print(f"[COMPILE PASS] {path}")

    print(
        "[OK] FedSLA-HyTG v1 registered as "
        "--algorithm fedsla_hytg"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())