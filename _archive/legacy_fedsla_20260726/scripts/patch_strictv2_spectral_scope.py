#!/usr/bin/env python3
"""
Install a backward-compatible SUPA blend-scope option on commit af70cc2.

Modified:
    openfgl/flcore/fedsla/server.py
    run_exp.py

Never modified:
    openfgl/flcore/fedsla/client.py

New option:
    --supa_blend_scope all
        Original strict-v2 behavior.

    --supa_blend_scope spectral
        Personalize only conv2.Theta_g. Other shared tensors, including
        conv2.bias, fc.weight, and fc.bias, remain at the ordinary
        sample-weighted global average.

The script validates both original and patched source with ast.parse()
before writing anything.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "openfgl/flcore/fedsla/server.py"
RUN_EXP = ROOT / "run_exp.py"
CLIENT = ROOT / "openfgl/flcore/fedsla/client.py"

BACKUP_SUFFIX = ".strictv2_before_spectral_scope"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_or_raise(
    source: str,
    path: Path,
    stage: str,
) -> ast.AST:
    try:
        return ast.parse(
            source,
            filename=str(path),
        )
    except SyntaxError as error:
        raise RuntimeError(
            f"{stage} source is not valid Python: "
            f"{path}:{error.lineno}:{error.offset}: "
            f"{error.msg}"
        ) from error


def backup_once(path: Path) -> None:
    backup = path.with_name(
        path.name + BACKUP_SUFFIX
    )

    if backup.exists():
        print(
            f"[KEEP BACKUP] "
            f"{backup.relative_to(ROOT)}"
        )
        return

    backup.write_bytes(path.read_bytes())
    print(
        f"[BACKUP] {backup.relative_to(ROOT)}"
    )


def line_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def paren_delta(line: str) -> int:
    """
    Sufficient for the simple argparse/assignment blocks patched here.
    Strings in the target blocks do not contain unmatched parentheses.
    """
    return line.count("(") - line.count(")")


def find_line(
    lines: List[str],
    needle: str,
    start: int = 0,
) -> int:
    matches = [
        index
        for index in range(start, len(lines))
        if needle in lines[index]
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one line containing "
            f"{needle!r}, found {len(matches)}"
        )

    return matches[0]


def find_block_end_by_parens(
    lines: List[str],
    start: int,
) -> int:
    balance = 0
    saw_parenthesis = False

    for index in range(start, len(lines)):
        delta = paren_delta(lines[index])

        if "(" in lines[index] or ")" in lines[index]:
            saw_parenthesis = True

        balance += delta

        if saw_parenthesis and balance == 0:
            return index

    raise RuntimeError(
        f"Unclosed parenthesized block from line "
        f"{start + 1}"
    )


def insert_after_assignment(
    lines: List[str],
    needle: str,
    new_lines: List[str],
) -> List[str]:
    start = find_line(lines, needle)
    end = find_block_end_by_parens(
        lines,
        start,
    )

    return (
        lines[: end + 1]
        + new_lines
        + lines[end + 1 :]
    )


def insert_before_unique_line(
    lines: List[str],
    stripped_prefix: str,
    new_lines: List[str],
) -> List[str]:
    matches = [
        index
        for index, line in enumerate(lines)
        if line.strip().startswith(
            stripped_prefix
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one line starting with "
            f"{stripped_prefix!r}, found "
            f"{len(matches)}"
        )

    index = matches[0]

    return (
        lines[:index]
        + new_lines
        + lines[index:]
    )


def replace_class_method(
    lines: List[str],
    method_name: str,
    next_method_name: str,
    replacement: List[str],
) -> List[str]:
    start_matches = [
        index
        for index, line in enumerate(lines)
        if line.startswith(
            f"    def {method_name}("
        )
    ]
    end_matches = [
        index
        for index, line in enumerate(lines)
        if line.startswith(
            f"    def {next_method_name}("
        )
    ]

    if len(start_matches) != 1:
        raise RuntimeError(
            f"Expected one method {method_name}, "
            f"found {len(start_matches)}"
        )

    if len(end_matches) != 1:
        raise RuntimeError(
            f"Expected one method {next_method_name}, "
            f"found {len(end_matches)}"
        )

    start = start_matches[0]
    end = end_matches[0]

    if end <= start:
        raise RuntimeError(
            f"{next_method_name} does not follow "
            f"{method_name}"
        )

    return (
        lines[:start]
        + replacement
        + lines[end:]
    )


def insert_argparse_block_after_option(
    lines: List[str],
    option_name: str,
    new_block: List[str],
) -> List[str]:
    option_line = find_line(
        lines,
        f'"{option_name}"',
    )

    start = option_line

    while start >= 0:
        if lines[start].strip().startswith(
            "parser.add_argument("
        ):
            break
        start -= 1

    if start < 0:
        raise RuntimeError(
            f"Could not find parser.add_argument "
            f"for {option_name}"
        )

    end = find_block_end_by_parens(
        lines,
        start,
    )

    return (
        lines[: end + 1]
        + new_block
        + lines[end + 1 :]
    )


def insert_after_fields_entry(
    lines: List[str],
    key: str,
    new_line: str,
) -> List[str]:
    fields_start = find_line(
        lines,
        "fields = {",
    )
    key_line = find_line(
        lines,
        f'"{key}"',
        start=fields_start,
    )

    end = key_line
    balance = paren_delta(lines[key_line])

    while balance > 0:
        end += 1

        if end >= len(lines):
            raise RuntimeError(
                f"Unclosed fields entry for {key}"
            )

        balance += paren_delta(lines[end])

    while (
        end + 1 < len(lines)
        and not lines[end].rstrip().endswith(",")
    ):
        end += 1

    return (
        lines[: end + 1]
        + [new_line]
        + lines[end + 1 :]
    )


def patch_server(source: str) -> str:
    lines = source.splitlines(
        keepends=True,
    )

    if any(
        "self.supa_blend_scope"
        in line
        for line in lines
    ):
        print(
            "[INFO] server.py already contains "
            "supa_blend_scope"
        )
        return source

    lines = insert_after_assignment(
        lines,
        "self.supa_conf_threshold =",
        [
            "\n",
            "        self.supa_blend_scope = str(\n",
            "            getattr(\n",
            "                args,\n",
            '                "supa_blend_scope",\n',
            '                "all",\n',
            "            )\n",
            "        ).strip().lower()\n",
        ],
    )

    lines = insert_before_unique_line(
        lines,
        "if self.supa_beta < 0.0",
        [
            "        if self.supa_blend_scope not in [\n",
            '            "all",\n',
            '            "spectral",\n',
            "        ]:\n",
            "            raise ValueError(\n",
            '                "supa_blend_scope must be "\n',
            '                "one of [\'all\', \'spectral\'], "\n',
            '                f"got {self.supa_blend_scope}"\n',
            "            )\n",
            "\n",
        ],
    )

    replacement = [
        "    def _should_personalize_key(\n",
        "        self,\n",
        "        key: str,\n",
        "    ) -> bool:\n",
        '        """Return whether a shared tensor uses SUPA mixing."""\n',
        '        if self.supa_blend_scope == "all":\n',
        "            return True\n",
        "\n",
        '        return key == "conv2.Theta_g"\n',
        "\n",
        "    def _blend_states(\n",
        "        self,\n",
        "        avg_state: Dict[str, torch.Tensor],\n",
        "        sim_state: Dict[str, torch.Tensor],\n",
        "        beta: float,\n",
        "    ) -> Dict[str, torch.Tensor]:\n",
        "        out = {}\n",
        "\n",
        "        for key, avg_value in avg_state.items():\n",
        "            can_blend = (\n",
        "                self._should_personalize_key(key)\n",
        "                and key in sim_state\n",
        "                and torch.is_tensor(avg_value)\n",
        "                and torch.is_tensor(sim_state[key])\n",
        "                and torch.is_floating_point(avg_value)\n",
        "            )\n",
        "\n",
        "            if can_blend:\n",
        "                sim_value = sim_state[key].to(\n",
        "                    device=avg_value.device,\n",
        "                    dtype=avg_value.dtype,\n",
        "                )\n",
        "                out[key] = (\n",
        "                    (1.0 - beta) * avg_value\n",
        "                    + beta * sim_value\n",
        "                ).detach().clone()\n",
        "            else:\n",
        "                out[key] = (\n",
        "                    avg_value.detach().clone()\n",
        "                )\n",
        "\n",
        "        return out\n",
        "\n",
    ]

    lines = replace_class_method(
        lines,
        "_blend_states",
        "_clone_state",
        replacement,
    )

    return "".join(lines)


def patch_run_exp(source: str) -> str:
    lines = source.splitlines(
        keepends=True,
    )

    if any(
        '"--supa_blend_scope"'
        in line
        for line in lines
    ):
        print(
            "[INFO] run_exp.py already contains "
            "--supa_blend_scope"
        )
        return source

    lines = insert_argparse_block_after_option(
        lines,
        "--supa_conf_threshold",
        [
            "    parser.add_argument(\n",
            '        "--supa_blend_scope",\n',
            "        type=str,\n",
            '        default="all",\n',
            "        choices=[\n",
            '            "all",\n',
            '            "spectral",\n',
            "        ],\n",
            "        help=(\n",
            '            "all preserves strict-v2; "\n',
            '            "spectral personalizes only "\n',
            '            "conv2.Theta_g."\n',
            "        ),\n",
            "    )\n",
        ],
    )

    lines = insert_after_assignment(
        lines,
        "args.supa_conf_threshold =",
        [
            "    args.supa_blend_scope = (\n",
            "        cli.supa_blend_scope\n",
            "    )\n",
        ],
    )

    lines = insert_after_fields_entry(
        lines,
        "supa_conf_threshold",
        (
            '        "supa_blend_scope": '
            "args.supa_blend_scope,\n"
        ),
    )

    return "".join(lines)


def validate_semantics(
    server_tree: ast.AST,
    run_exp_tree: ast.AST,
) -> None:
    server_functions = {
        node.name
        for node in ast.walk(server_tree)
        if isinstance(
            node,
            ast.FunctionDef,
        )
    }

    for name in (
        "_should_personalize_key",
        "_blend_states",
        "execute",
    ):
        if name not in server_functions:
            raise RuntimeError(
                f"Patched server is missing {name}"
            )

    run_source = ast.unparse(
        run_exp_tree
    )

    for token in (
        "supa_blend_scope",
        "cli.supa_blend_scope",
        "args.supa_blend_scope",
    ):
        if token not in run_source:
            raise RuntimeError(
                f"Patched run_exp is missing "
                f"{token}"
            )


def main() -> None:
    for path in (
        SERVER,
        RUN_EXP,
        CLIENT,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    client_hash_before = sha256(CLIENT)

    server_source = SERVER.read_text(
        encoding="utf-8",
    )
    run_exp_source = RUN_EXP.read_text(
        encoding="utf-8",
    )

    # Refuse to patch a damaged working tree.
    parse_or_raise(
        server_source,
        SERVER,
        "Original",
    )
    parse_or_raise(
        run_exp_source,
        RUN_EXP,
        "Original",
    )

    patched_server = patch_server(
        server_source
    )
    patched_run_exp = patch_run_exp(
        run_exp_source
    )

    server_tree = parse_or_raise(
        patched_server,
        SERVER,
        "Patched",
    )
    run_exp_tree = parse_or_raise(
        patched_run_exp,
        RUN_EXP,
        "Patched",
    )

    validate_semantics(
        server_tree,
        run_exp_tree,
    )

    # Only now create backups and write.
    backup_once(SERVER)
    backup_once(RUN_EXP)

    SERVER.write_text(
        patched_server,
        encoding="utf-8",
    )
    RUN_EXP.write_text(
        patched_run_exp,
        encoding="utf-8",
    )

    client_hash_after = sha256(CLIENT)

    if (
        client_hash_after
        != client_hash_before
    ):
        raise RuntimeError(
            "client.py changed unexpectedly"
        )

    print(
        "[PASS] spectral blend scope installed"
    )
    print(
        "[PASS] client.py unchanged"
    )
    print(
        f"[PASS] client SHA256: "
        f"{client_hash_after}"
    )
    print(
        "[PASS] default scope=all"
    )
    print(
        "[PASS] new scope=spectral"
    )


if __name__ == "__main__":
    main()