#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
import subprocess
import tempfile
from pathlib import Path


PARSER_BLOCK = '''    # FedSLA-HyTG validation-utility routing
    parser.add_argument(
        "--hytg_utility_enabled",
        type=int,
        default=1,
        choices=[0, 1],
    )
    parser.add_argument(
        "--hytg_utility_metric",
        type=str,
        default="macro_f1",
        choices=[
            "accuracy",
            "macro_f1",
        ],
    )
    parser.add_argument(
        "--hytg_utility_candidates",
        type=str,
        default="0,0.25,0.5,0.75,1",
    )
    parser.add_argument(
        "--hytg_utility_margin",
        type=float,
        default=0.0,
    )

'''

MAPPING_BLOCK = '''    # FedSLA-HyTG validation-utility routing
    args.hytg_utility_enabled = bool(
        cli.hytg_utility_enabled
    )
    args.hytg_utility_metric = (
        cli.hytg_utility_metric
    )
    args.hytg_utility_candidates = (
        cli.hytg_utility_candidates
    )
    args.hytg_utility_margin = (
        cli.hytg_utility_margin
    )

'''

FIELDS_BLOCK = '''        "hytg_utility_enabled": (
            args.hytg_utility_enabled
        ),
        "hytg_utility_metric": (
            args.hytg_utility_metric
        ),
        "hytg_utility_candidates": (
            args.hytg_utility_candidates
        ),
        "hytg_utility_margin": (
            args.hytg_utility_margin
        ),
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


def assigned_self_attr(
    node: ast.Assign,
    object_name: str,
    attr_name: str,
) -> bool:
    return any(
        isinstance(target, ast.Attribute)
        and isinstance(
            target.value,
            ast.Name,
        )
        and target.value.id == object_name
        and target.attr == attr_name
        for target in node.targets
    )


def patch_run_exp(
    source: str,
) -> str:
    if "--hytg_utility_enabled" not in source:
        tree = ast.parse(source)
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
                "Expected one return in parse_args"
            )

        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            returns[0].lineno - 1,
            PARSER_BLOCK,
        )
        source = "".join(lines)

    if "args.hytg_utility_enabled =" not in source:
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
                and assigned_self_attr(
                    node,
                    "args",
                    "hytg_common_init",
                )
            )
        ]
        if len(anchors) != 1:
            raise RuntimeError(
                "Expected one args.hytg_common_init "
                f"assignment, found {len(anchors)}"
            )

        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            anchors[0].end_lineno,
            MAPPING_BLOCK,
        )
        source = "".join(lines)

    if (
        '"hytg_utility_enabled":'
        not in source
    ):
        tree = ast.parse(source)
        main = find_function(
            tree,
            "main",
        )
        assignments = [
            node
            for node in ast.walk(main)
            if (
                isinstance(node, ast.Assign)
                and isinstance(
                    node.value,
                    ast.Dict,
                )
                and any(
                    isinstance(target, ast.Name)
                    and target.id == "fields"
                    for target in node.targets
                )
            )
        ]
        if len(assignments) != 1:
            raise RuntimeError(
                "Expected one fields dictionary, "
                f"found {len(assignments)}"
            )

        dictionary = assignments[0].value
        lines = source.splitlines(
            keepends=True,
        )
        lines.insert(
            dictionary.end_lineno - 1,
            FIELDS_BLOCK,
        )
        source = "".join(lines)

    ast.parse(source)

    required = [
        "--hytg_utility_enabled",
        "args.hytg_utility_enabled",
        '"hytg_utility_enabled"',
        "hytg_utility_candidates",
        "hytg_utility_margin",
    ]
    for token in required:
        if token not in source:
            raise RuntimeError(
                f"run_exp patch missing {token}"
            )

    return source


def patch_runner(
    source: str,
) -> str:
    if (
        'HYTG_MAX_CLUSTERS="${HYTG_MAX_CLUSTERS:-5}"'
        in source
    ):
        source = source.replace(
            'HYTG_MAX_CLUSTERS="${HYTG_MAX_CLUSTERS:-5}"',
            'HYTG_MAX_CLUSTERS="${HYTG_MAX_CLUSTERS:-2}"',
            1,
        )

    if "HYTG_UTILITY_ENABLED=" not in source:
        anchor = (
            'HYTG_SIGNATURE_LAYER='
            '"${HYTG_SIGNATURE_LAYER:-conv2}"\n'
        )
        if anchor not in source:
            raise RuntimeError(
                "Runner HYTG_SIGNATURE_LAYER anchor "
                "was not found"
            )

        source = source.replace(
            anchor,
            anchor
            + '\n'
            + 'HYTG_UTILITY_ENABLED='
            + '"${HYTG_UTILITY_ENABLED:-1}"\n'
            + 'HYTG_UTILITY_METRIC='
            + '"${HYTG_UTILITY_METRIC:-macro_f1}"\n'
            + 'HYTG_UTILITY_CANDIDATES='
            + '"${HYTG_UTILITY_CANDIDATES:-0,0.25,0.5,0.75,1}"\n'
            + 'HYTG_UTILITY_MARGIN='
            + '"${HYTG_UTILITY_MARGIN:-0.0}"\n',
            1,
        )

    if "--hytg_utility_enabled" not in source:
        anchor = (
            '    --hytg_common_init 1 \\\n'
        )
        if anchor not in source:
            raise RuntimeError(
                "Runner --hytg_common_init anchor "
                "was not found"
            )

        insertion = (
            '    --hytg_utility_enabled '
            '"${HYTG_UTILITY_ENABLED}" \\\n'
            '    --hytg_utility_metric '
            '"${HYTG_UTILITY_METRIC}" \\\n'
            '    --hytg_utility_candidates '
            '"${HYTG_UTILITY_CANDIDATES}" \\\n'
            '    --hytg_utility_margin '
            '"${HYTG_UTILITY_MARGIN}" \\\n'
        )
        source = source.replace(
            anchor,
            anchor + insertion,
            1,
        )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".sh",
        delete=False,
    ) as handle:
        handle.write(source)
        temporary = Path(handle.name)

    try:
        result = subprocess.run(
            [
                "bash",
                "-n",
                str(temporary),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Patched runner failed bash -n:\n"
                + result.stderr
            )
    finally:
        temporary.unlink(
            missing_ok=True
        )

    return source


def backup_once(
    path: Path,
) -> None:
    backup = path.with_name(
        path.name
        + ".before_hytg_utility_v19"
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

    run_exp = repo / "run_exp.py"
    runner = (
        repo
        / "scripts/run_fedsla_hytg_v1.sh"
    )

    for path in [run_exp, runner]:
        if not path.is_file():
            raise SystemExit(
                f"Missing file: {path}"
            )

    original_run_exp = run_exp.read_text(
        encoding="utf-8",
    )
    original_runner = runner.read_text(
        encoding="utf-8",
    )

    patched_run_exp = patch_run_exp(
        original_run_exp
    )
    patched_runner = patch_runner(
        original_runner
    )

    backup_once(run_exp)
    backup_once(runner)

    if patched_run_exp != original_run_exp:
        run_exp.write_text(
            patched_run_exp,
            encoding="utf-8",
        )
        print(f"[PATCHED] {run_exp}")
    else:
        print(f"[UNCHANGED] {run_exp}")

    if patched_runner != original_runner:
        runner.write_text(
            patched_runner,
            encoding="utf-8",
        )
        print(f"[PATCHED] {runner}")
    else:
        print(f"[UNCHANGED] {runner}")

    compile(
        run_exp.read_text(
            encoding="utf-8",
        ),
        str(run_exp),
        "exec",
    )

    print(
        "[OK] HyTG utility CLI and runner "
        "options installed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
