#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import py_compile
import subprocess
import sys
from pathlib import Path


PARSER_BLOCK = '    # HyTG-SP-GIN: parameter-free spectral probe\n    parser.add_argument(\n        "--sp_k",\n        type=int,\n        default=7,\n    )\n    parser.add_argument(\n        "--sp_eps",\n        type=float,\n        default=1e-8,\n    )\n    parser.add_argument(\n        "--sp_feature_norm",\n        type=str,\n        default="graph_fro",\n        choices=[\n            "none",\n            "row_l2",\n            "graph_fro",\n        ],\n    )\n    parser.add_argument(\n        "--sp_signature_mode",\n        type=str,\n        default="log_delta",\n        choices=[\n            "log_delta",\n            "delta",\n            "after",\n        ],\n    )\n    parser.add_argument(\n        "--sp_max_batches",\n        type=int,\n        default=0,\n    )\n    parser.add_argument(\n        "--hytg_split_gain_min",\n        type=float,\n        default=0.10,\n    )\n\n'
MAPPING_BLOCK = '    # HyTG-SP-GIN\n    args.sp_k = cli.sp_k\n    args.sp_eps = cli.sp_eps\n    args.sp_feature_norm = cli.sp_feature_norm\n    args.sp_signature_mode = cli.sp_signature_mode\n    args.sp_max_batches = cli.sp_max_batches\n    args.hytg_split_gain_min = cli.hytg_split_gain_min\n\n'
FIELDS_BLOCK = '        "sp_k": args.sp_k,\n        "sp_eps": args.sp_eps,\n        "sp_feature_norm": args.sp_feature_norm,\n        "sp_signature_mode": args.sp_signature_mode,\n        "sp_max_batches": args.sp_max_batches,\n        "hytg_split_gain_min": args.hytg_split_gain_min,\n'


def backup_once(path: Path) -> None:
    backup = path.with_name(
        path.name + ".before_hytg_sp_gin_cli_local"
    )

    if backup.exists():
        print(f"[BACKUP EXISTS] {backup}")
        return

    backup.write_bytes(path.read_bytes())
    print(f"[BACKUP] {backup}")


def find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node

    raise RuntimeError(f"Function {name!r} not found")


def insert_before_line(
    source: str,
    line_number: int,
    block: str,
) -> str:
    lines = source.splitlines(keepends=True)
    lines.insert(line_number - 1, block)
    return "".join(lines)


def insert_after_line(
    source: str,
    line_number: int,
    block: str,
) -> str:
    lines = source.splitlines(keepends=True)
    lines.insert(line_number, block)
    return "".join(lines)


def patch_parser(source: str) -> str:
    if "--sp_k" in source:
        print("[SKIP] CLI parser arguments already exist")
        return source

    tree = ast.parse(source)
    parse_args = find_function(tree, "parse_args")

    returns = [
        node
        for node in ast.walk(parse_args)
        if isinstance(node, ast.Return)
    ]

    if len(returns) != 1:
        raise RuntimeError(
            "Expected exactly one return in parse_args()"
        )

    source = insert_before_line(
        source,
        returns[0].lineno,
        PARSER_BLOCK,
    )

    print("[PATCHED] Added HyTG-SP-GIN CLI parser arguments")
    return source


def assignment_attribute(node: ast.Assign):
    if len(node.targets) != 1:
        return None

    target = node.targets[0]

    if not (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "args"
    ):
        return None

    return target.attr


def patch_mapping(source: str) -> str:
    if "args.sp_k = cli.sp_k" in source:
        print("[SKIP] Runtime argument mapping already exists")
        return source

    tree = ast.parse(source)
    main = find_function(tree, "main")

    hytg_assignments = []

    for node in ast.walk(main):
        if not isinstance(node, ast.Assign):
            continue

        attribute = assignment_attribute(node)

        if attribute is not None and attribute.startswith("hytg_"):
            hytg_assignments.append(node)

    if not hytg_assignments:
        raise RuntimeError(
            "Could not find existing hytg_* mappings in main()"
        )

    anchor = max(
        hytg_assignments,
        key=lambda node: int(node.end_lineno or node.lineno),
    )

    source = insert_after_line(
        source,
        int(anchor.end_lineno or anchor.lineno),
        MAPPING_BLOCK,
    )

    print("[PATCHED] Added cli -> config.args mappings")
    return source


def patch_fields(source: str) -> str:
    if '"sp_k": args.sp_k' in source:
        print("[SKIP] Experiment fields already contain SP settings")
        return source

    tree = ast.parse(source)
    main = find_function(tree, "main")
    fields_dict = None

    for node in ast.walk(main):
        if not isinstance(node, ast.Assign):
            continue

        if not isinstance(node.value, ast.Dict):
            continue

        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "fields":
                fields_dict = node.value
                break

        if fields_dict is not None:
            break

    if fields_dict is None:
        print(
            "[WARN] fields dictionary not found; "
            "runtime arguments are still patched"
        )
        return source

    source = insert_before_line(
        source,
        int(fields_dict.end_lineno or fields_dict.lineno),
        FIELDS_BLOCK,
    )

    print("[PATCHED] Added SP settings to experiment fields")
    return source


def verify_help(repo: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "run_exp.py",
            "--help",
        ],
        cwd=repo,
        text=True,
        capture_output=True,
    )

    output = completed.stdout + "\n" + completed.stderr

    required = [
        "--sp_k",
        "--sp_eps",
        "--sp_feature_norm",
        "--sp_signature_mode",
        "--sp_max_batches",
        "--hytg_split_gain_min",
    ]

    missing = [
        option
        for option in required
        if option not in output
    ]

    if missing:
        print(output)
        raise RuntimeError(
            f"run_exp.py --help is missing: {missing}"
        )

    print(
        "[HELP PASS] All HyTG-SP-GIN CLI options are registered"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Patch run_exp.py in-place for HyTG-SP-GIN "
            "inside a local WSL OpenFGL repository."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--skip-help-check",
        action="store_true",
    )
    args = parser.parse_args()

    repo = args.repo.expanduser().resolve()
    run_exp = repo / "run_exp.py"

    if not run_exp.is_file():
        print(
            f"[FATAL] Missing run_exp.py: {run_exp}",
            file=sys.stderr,
        )
        return 2

    print(f"[REPO] {repo}")
    backup_once(run_exp)

    source = run_exp.read_text(encoding="utf-8")

    source = patch_parser(source)
    ast.parse(source)

    source = patch_mapping(source)
    ast.parse(source)

    source = patch_fields(source)
    ast.parse(source)

    run_exp.write_text(
        source,
        encoding="utf-8",
    )

    py_compile.compile(
        str(run_exp),
        doraise=True,
    )
    print(f"[COMPILE PASS] {run_exp}")

    if not args.skip_help_check:
        verify_help(repo)

    print(
        "[OK] HyTG-SP-GIN CLI patch applied locally."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())