#!/usr/bin/env python3
from __future__ import annotations

import ast
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parent.parent
RUN_EXP = ROOT / "run_exp.py"
BACKUP = RUN_EXP.with_name(
    RUN_EXP.name + ".before_bsr_propagation_repair"
)


MAPPING_BLOCK = '''
    args.supa_route_mode = cli.supa_route_mode
    args.supa_anchor_mode = cli.supa_anchor_mode
    args.bsr_grid_size = cli.bsr_grid_size
    args.bsr_band_edges = cli.bsr_band_edges
    args.bsr_similarity = cli.bsr_similarity
    args.bsr_direction_weight = (
        cli.bsr_direction_weight
    )
    args.bsr_energy_tau = cli.bsr_energy_tau
    args.bsr_recon_ridge = cli.bsr_recon_ridge
    args.bsr_band_gate = bool(
        cli.bsr_band_gate
    )
    args.bsr_classifier_route = (
        cli.bsr_classifier_route
    )
'''


FIELDS_BLOCK = '''
        "supa_route_mode": args.supa_route_mode,
        "supa_anchor_mode": args.supa_anchor_mode,
        "bsr_grid_size": args.bsr_grid_size,
        "bsr_band_edges": args.bsr_band_edges,
        "bsr_similarity": args.bsr_similarity,
        "bsr_direction_weight": (
            args.bsr_direction_weight
        ),
        "bsr_energy_tau": args.bsr_energy_tau,
        "bsr_recon_ridge": args.bsr_recon_ridge,
        "bsr_band_gate": args.bsr_band_gate,
        "bsr_classifier_route": (
            args.bsr_classifier_route
        ),
'''


def parse_source(source: str, stage: str) -> ast.AST:
    try:
        return ast.parse(
            source,
            filename=str(RUN_EXP),
        )
    except SyntaxError as error:
        raise RuntimeError(
            f"{stage} run_exp.py invalid at "
            f"line {error.lineno}: {error.msg}"
        ) from error


def paren_delta(line: str) -> int:
    return line.count("(") - line.count(")")


def block_end(
    lines: List[str],
    start: int,
) -> int:
    balance = 0
    saw_parenthesis = False

    for index in range(start, len(lines)):
        line = lines[index]

        if "(" in line or ")" in line:
            saw_parenthesis = True

        balance += paren_delta(line)

        if saw_parenthesis and balance == 0:
            return index

    raise RuntimeError(
        f"Unclosed statement from line {start + 1}"
    )


def insert_mapping(source: str) -> str:
    if (
        "args.supa_route_mode = "
        "cli.supa_route_mode"
    ) in source:
        print("[KEEP] BSR args mapping already exists")
        return source

    lines = source.splitlines(keepends=True)

    matches = [
        index
        for index, line in enumerate(lines)
        if "args.supa_blend_scope =" in line
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Expected one args.supa_blend_scope "
            f"assignment; found {len(matches)}"
        )

    start = matches[0]
    end = block_end(lines, start)

    return "".join(
        lines[: end + 1]
        + MAPPING_BLOCK.splitlines(
            keepends=True
        )
        + lines[end + 1 :]
    )


def insert_fields(source: str) -> str:
    if (
        '"supa_route_mode": '
        "args.supa_route_mode"
    ) in source:
        print("[KEEP] BSR print fields already exist")
        return source

    lines = source.splitlines(keepends=True)

    fields_starts = [
        index
        for index, line in enumerate(lines)
        if line.strip() == "fields = {"
    ]

    if len(fields_starts) != 1:
        raise RuntimeError(
            "Expected one experiment fields "
            f"dictionary; found {len(fields_starts)}"
        )

    fields_start = fields_starts[0]

    matches = [
        index
        for index in range(
            fields_start,
            len(lines),
        )
        if '"supa_blend_scope"' in lines[index]
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Expected one supa_blend_scope field "
            f"after fields dict; found {len(matches)}"
        )

    start = matches[0]
    end = start
    balance = paren_delta(lines[start])

    while balance > 0:
        end += 1
        balance += paren_delta(lines[end])

    return "".join(
        lines[: end + 1]
        + FIELDS_BLOCK.splitlines(
            keepends=True
        )
        + lines[end + 1 :]
    )


def validate(tree: ast.AST) -> None:
    source = ast.unparse(tree)

    required = [
        "args.supa_route_mode = cli.supa_route_mode",
        "args.supa_anchor_mode = cli.supa_anchor_mode",
        "args.bsr_grid_size = cli.bsr_grid_size",
        "args.bsr_similarity = cli.bsr_similarity",
        "args.bsr_classifier_route = cli.bsr_classifier_route",
    ]

    missing = [
        item
        for item in required
        if item not in source
    ]

    if missing:
        raise RuntimeError(
            "Propagation validation failed; "
            f"missing: {missing}"
        )

    for option in (
        "--supa_route_mode",
        "--supa_anchor_mode",
        "--bsr_grid_size",
        "--bsr_similarity",
        "--bsr_classifier_route",
    ):
        if option not in source:
            raise RuntimeError(
                f"Parser option missing: {option}"
            )


def main() -> None:
    if not RUN_EXP.is_file():
        raise FileNotFoundError(RUN_EXP)

    source = RUN_EXP.read_text(
        encoding="utf-8"
    )
    parse_source(source, "Original")

    repaired = insert_mapping(source)
    repaired = insert_fields(repaired)

    tree = parse_source(repaired, "Repaired")
    validate(tree)

    if repaired == source:
        print(
            "[PASS] run_exp.py already has complete "
            "BSR propagation"
        )
        return

    if not BACKUP.exists():
        BACKUP.write_text(
            source,
            encoding="utf-8",
        )
        print(
            f"[BACKUP] {BACKUP.relative_to(ROOT)}"
        )

    RUN_EXP.write_text(
        repaired,
        encoding="utf-8",
    )

    print(
        "[PASS] added BSR CLI-to-config propagation"
    )
    print(
        "[PASS] added BSR experiment print fields"
    )


if __name__ == "__main__":
    main()