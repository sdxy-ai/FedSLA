#!/usr/bin/env python3
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ANALYZER = ROOT / "scripts/analyze_bpn_bsr_v1.py"
BACKUP = ANALYZER.with_name(
    ANALYZER.name + ".before_diag_prefix_repair"
)


OLD = '''    return find_col(
        df,
        (
            name,
            f"supa_{name}",
        ),
    )
'''

NEW = '''    return find_col(
        df,
        (
            name,
            f"supa_{name}",
            f"current_{name}",
            f"current_supa_{name}",
        ),
    )
'''


def main() -> None:
    if not ANALYZER.is_file():
        raise FileNotFoundError(ANALYZER)

    source = ANALYZER.read_text(
        encoding="utf-8"
    )
    ast.parse(source)

    if NEW in source:
        print(
            "[PASS] analyzer prefix repair "
            "already installed"
        )
        return

    if OLD not in source:
        raise RuntimeError(
            "Could not find diagnostic_col block"
        )

    repaired = source.replace(
        OLD,
        NEW,
        1,
    )
    ast.parse(repaired)

    if not BACKUP.exists():
        BACKUP.write_text(
            source,
            encoding="utf-8",
        )

    ANALYZER.write_text(
        repaired,
        encoding="utf-8",
    )

    print(
        "[PASS] analyzer now recognizes "
        "current_supa_bsr_* columns"
    )


if __name__ == "__main__":
    main()