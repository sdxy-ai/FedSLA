#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import py_compile
from pathlib import Path


INSTALLER_REL = Path(
    "scripts/install_fedsla_v21_soft.py"
)
CLIENT_REL = Path(
    "openfgl/flcore/"
    "hytg_sp_gin_soft_v21/client.py"
)


OLD_INSTALLER_BLOCK = '''    parse_gamma = find_method(
        source,
        "HyTGSPGINClient",
        "_parse_gamma_factors",
    )
    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        parse_gamma.lineno - 1,
        HELPER_METHODS.rstrip()
        + "\\n\\n",
    )
'''

NEW_INSTALLER_BLOCK = '''    parse_gamma = find_method(
        source,
        "HyTGSPGINClient",
        "_parse_gamma_factors",
    )
    lines = source.splitlines(
        keepends=True,
    )
    insertion_line = min(
        [
            decorator.lineno
            for decorator
            in parse_gamma.decorator_list
        ]
        + [
            parse_gamma.lineno,
        ]
    )
    lines.insert(
        insertion_line - 1,
        HELPER_METHODS.rstrip()
        + "\\n\\n",
    )
'''


def patch_installer(path: Path) -> None:
    text = path.read_text(
        encoding="utf-8"
    )

    if NEW_INSTALLER_BLOCK in text:
        print(
            "[INSTALLER ALREADY FIXED]",
            path,
        )
        return

    count = text.count(
        OLD_INSTALLER_BLOCK
    )

    if count != 1:
        raise RuntimeError(
            "Could not locate exactly one old "
            "installer insertion block; "
            f"found {count}"
        )

    path.write_text(
        text.replace(
            OLD_INSTALLER_BLOCK,
            NEW_INSTALLER_BLOCK,
            1,
        ),
        encoding="utf-8",
    )
    print(
        "[PATCHED INSTALLER]",
        path,
    )


def method_decorators(
    source: str,
) -> dict[str, list[str]]:
    tree = ast.parse(source)
    client_class = next(
        (
            node
            for node in tree.body
            if (
                isinstance(
                    node,
                    ast.ClassDef,
                )
                and node.name
                == "HyTGSPGINClient"
            )
        ),
        None,
    )

    if client_class is None:
        raise RuntimeError(
            "Missing HyTGSPGINClient"
        )

    result = {}

    for node in client_class.body:
        if isinstance(
            node,
            ast.FunctionDef,
        ):
            result[node.name] = [
                ast.unparse(item)
                for item
                in node.decorator_list
            ]

    return result


def patch_installed_client(
    path: Path,
) -> None:
    text = path.read_text(
        encoding="utf-8"
    )

    bad_soft = '''    @staticmethod

    @staticmethod
    def _soft_scale_from_score(
'''

    good_soft = '''    @staticmethod
    def _soft_scale_from_score(
'''

    missing_parse = '''    def _parse_gamma_factors(
'''

    good_parse = '''    @staticmethod
    def _parse_gamma_factors(
'''

    if bad_soft in text:
        text = text.replace(
            bad_soft,
            good_soft,
            1,
        )
        print(
            "[REMOVED DUPLICATE DECORATOR]",
            path,
        )

    if good_parse not in text:
        count = text.count(
            missing_parse
        )
        if count != 1:
            raise RuntimeError(
                "Expected exactly one undecorated "
                "_parse_gamma_factors, "
                f"found {count}"
            )

        text = text.replace(
            missing_parse,
            good_parse,
            1,
        )
        print(
            "[RESTORED PARSE DECORATOR]",
            path,
        )

    ast.parse(text)
    path.write_text(
        text,
        encoding="utf-8",
    )

    decorators = method_decorators(
        text
    )

    for method_name in (
        "_soft_scale_from_score",
        "_state_distance",
        "_parse_gamma_factors",
    ):
        actual = decorators.get(
            method_name
        )
        if actual != [
            "staticmethod"
        ]:
            raise RuntimeError(
                f"{method_name}: decorators "
                f"must be ['staticmethod'], "
                f"got {actual}"
            )

    print(
        "[CLIENT AST VALIDATED]",
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    installer = (
        repo / INSTALLER_REL
    )
    client = (
        repo / CLIENT_REL
    )

    for file_path in (
        installer,
        client,
    ):
        if not file_path.is_file():
            raise FileNotFoundError(
                file_path
            )

    patch_installer(
        installer
    )
    patch_installed_client(
        client
    )

    for file_path in (
        installer,
        client,
    ):
        py_compile.compile(
            str(file_path),
            doraise=True,
        )
        print(
            "[COMPILE PASS]",
            file_path,
        )

    print(
        "[OK] Installer and installed "
        "v2.1 client repaired."
    )


if __name__ == "__main__":
    main()