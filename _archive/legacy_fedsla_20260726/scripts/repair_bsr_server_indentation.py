#!/usr/bin/env python3
"""
Repair the BSR-v1 server method indentation.

The failed patch inserted:
    def execute(...)
    def _is_bsr_classifier_key(...)
    def _execute_bsr(...)

at module scope instead of inside FedSLAServer.

This script:
1. Validates the current file is parseable.
2. Finds the top-level BSR block beginning at "def execute(self):".
3. Finds the existing class method "    def _execute_single(self):".
4. Indents the whole inserted block by four spaces.
5. Validates that all BSR methods are now methods of FedSLAServer.
6. Writes only after all checks pass.
"""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "openfgl/flcore/fedsla/server.py"
BACKUP = SERVER.with_name(
    SERVER.name + ".before_bsr_indent_repair"
)


def parse_source(source: str, stage: str) -> ast.AST:
    try:
        return ast.parse(
            source,
            filename=str(SERVER),
        )
    except SyntaxError as error:
        raise RuntimeError(
            f"{stage} source invalid at "
            f"line {error.lineno}: {error.msg}"
        ) from error


def get_class_method_names(
    tree: ast.AST,
    class_name: str,
) -> set[str]:
    for node in tree.body:
        if (
            isinstance(node, ast.ClassDef)
            and node.name == class_name
        ):
            return {
                item.name
                for item in node.body
                if isinstance(
                    item,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                    ),
                )
            }

    raise RuntimeError(
        f"Class {class_name!r} not found"
    )


def main() -> None:
    if not SERVER.is_file():
        raise FileNotFoundError(SERVER)

    source = SERVER.read_text(
        encoding="utf-8",
    )
    tree = parse_source(
        source,
        "Original",
    )

    current_methods = get_class_method_names(
        tree,
        "FedSLAServer",
    )

    required = {
        "execute",
        "_execute_single",
        "_execute_bsr",
        "_is_bsr_classifier_key",
    }

    if required.issubset(current_methods):
        print(
            "[PASS] BSR methods are already "
            "inside FedSLAServer"
        )
        return

    lines = source.splitlines(
        keepends=True,
    )

    start_matches = [
        index
        for index, line in enumerate(lines)
        if line.startswith(
            "def execute(self):"
        )
    ]
    end_matches = [
        index
        for index, line in enumerate(lines)
        if line.startswith(
            "    def _execute_single(self):"
        )
    ]

    if len(start_matches) != 1:
        raise RuntimeError(
            "Expected exactly one module-level "
            f"'def execute(self):'; found "
            f"{len(start_matches)}"
        )

    if len(end_matches) != 1:
        raise RuntimeError(
            "Expected exactly one class-level "
            f"'def _execute_single(self):'; found "
            f"{len(end_matches)}"
        )

    start = start_matches[0]
    end = end_matches[0]

    if end <= start:
        raise RuntimeError(
            "_execute_single appears before "
            "the misplaced BSR block"
        )

    repaired_lines = (
        lines[:start]
        + [
            (
                "    " + line
                if line.strip()
                else line
            )
            for line in lines[start:end]
        ]
        + lines[end:]
    )
    repaired_source = "".join(
        repaired_lines
    )

    repaired_tree = parse_source(
        repaired_source,
        "Repaired",
    )
    repaired_methods = get_class_method_names(
        repaired_tree,
        "FedSLAServer",
    )

    missing = required - repaired_methods

    if missing:
        raise RuntimeError(
            "Repair validation failed; "
            f"missing class methods: "
            f"{sorted(missing)}"
        )

    top_level_functions = {
        node.name
        for node in repaired_tree.body
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        )
    }

    misplaced = {
        "execute",
        "_execute_bsr",
        "_is_bsr_classifier_key",
    } & top_level_functions

    if misplaced:
        raise RuntimeError(
            "Repair validation failed; "
            f"still top-level: "
            f"{sorted(misplaced)}"
        )

    if not BACKUP.exists():
        BACKUP.write_text(
            source,
            encoding="utf-8",
        )
        print(
            f"[BACKUP] "
            f"{BACKUP.relative_to(ROOT)}"
        )

    SERVER.write_text(
        repaired_source,
        encoding="utf-8",
    )

    print(
        "[PASS] indented misplaced BSR "
        "methods into FedSLAServer"
    )
    print(
        "[PASS] class methods: "
        + ", ".join(
            sorted(required)
        )
    )


if __name__ == "__main__":
    main()