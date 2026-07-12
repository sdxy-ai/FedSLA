#!/usr/bin/env python3
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts/run_bpn_bsr_v1.sh"
ANALYZER = ROOT / "scripts/analyze_bpn_bsr_v1.py"


def patch_runner(source: str) -> str:
    if "bsr_hybrid_prev)" not in source:
        marker = '''        bsr_gate_sent)
'''
        block = '''        bsr_hybrid_prev)
            ANCHOR_MODE="prev_avg"
            SIMILARITY="hybrid"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="mean"
            ;;
        bsr_hybrid_nogate_full)
            ANCHOR_MODE="sent"
            SIMILARITY="hybrid"
            BAND_GATE="0"
            CLASSIFIER_ROUTE="energy_weighted"
            ;;
'''
        if marker not in source:
            raise RuntimeError(
                "Could not find the bsr_gate_sent case in "
                "scripts/run_bpn_bsr_v1.sh"
            )
        source = source.replace(
            marker,
            block + marker,
            1,
        )

    if "bsr_hybrid_nogate_full)" not in source:
        raise RuntimeError(
            "Runner patch validation failed: "
            "bsr_hybrid_nogate_full missing"
        )

    return source


def patch_analyzer(source: str) -> str:
    old_active = '''        (
            "supa_active",
            "active",
        ),
'''
    new_active = '''        (
            "supa_active",
            "active",
            "current_supa_active",
            "current_active",
        ),
'''
    if "current_supa_active" not in source:
        if old_active not in source:
            raise RuntimeError(
                "Could not find active-column lookup "
                "in analyze_bpn_bsr_v1.py"
            )
        source = source.replace(
            old_active,
            new_active,
            1,
        )

    if '"bsr_hybrid_prev"' not in source:
        marker = '''    "bsr_gate_sent",
'''
        addition = '''    "bsr_hybrid_prev",
    "bsr_hybrid_nogate_full",
'''
        if marker not in source:
            raise RuntimeError(
                "Could not find CONFIGS marker "
                "in analyze_bpn_bsr_v1.py"
            )
        source = source.replace(
            marker,
            addition + marker,
            1,
        )

    if '"bsr_hybrid_prev":' not in source:
        marker = '''    "bsr_gate_sent": (
'''
        addition = '''    "bsr_hybrid_prev": (
        "B4a BSR-Hybrid + prev_avg"
    ),
    "bsr_hybrid_nogate_full": (
        "B4b BSR-Hybrid + classifier co-route"
    ),
'''
        if marker not in source:
            raise RuntimeError(
                "Could not find LABELS marker "
                "in analyze_bpn_bsr_v1.py"
            )
        source = source.replace(
            marker,
            addition + marker,
            1,
        )

    ast.parse(source)
    return source


def write_if_changed(
    path: Path,
    new_source: str,
    backup_suffix: str,
) -> None:
    old_source = path.read_text(
        encoding="utf-8"
    )

    if new_source == old_source:
        print(f"[KEEP] {path.relative_to(ROOT)}")
        return

    backup = path.with_name(
        path.name + backup_suffix
    )
    if not backup.exists():
        backup.write_text(
            old_source,
            encoding="utf-8",
        )
        print(
            f"[BACKUP] {backup.relative_to(ROOT)}"
        )

    path.write_text(
        new_source,
        encoding="utf-8",
    )
    print(f"[PASS] patched {path.relative_to(ROOT)}")


def main() -> None:
    for path in (RUNNER, ANALYZER):
        if not path.is_file():
            raise FileNotFoundError(path)

    runner_source = RUNNER.read_text(
        encoding="utf-8"
    )
    analyzer_source = ANALYZER.read_text(
        encoding="utf-8"
    )

    patched_runner = patch_runner(
        runner_source
    )
    patched_analyzer = patch_analyzer(
        analyzer_source
    )

    write_if_changed(
        RUNNER,
        patched_runner,
        ".before_stage2_fix",
    )
    write_if_changed(
        ANALYZER,
        patched_analyzer,
        ".before_stage2_fix",
    )

    final_runner = RUNNER.read_text(
        encoding="utf-8"
    )
    for token in (
        "bsr_hybrid_prev)",
        "bsr_hybrid_nogate_full)",
    ):
        if token not in final_runner:
            raise RuntimeError(
                f"Missing runner token: {token}"
            )

    final_analyzer = ANALYZER.read_text(
        encoding="utf-8"
    )
    ast.parse(final_analyzer)

    for token in (
        '"bsr_hybrid_prev"',
        '"bsr_hybrid_nogate_full"',
        '"current_supa_active"',
    ):
        if token not in final_analyzer:
            raise RuntimeError(
                f"Missing analyzer token: {token}"
            )

    print("[PASS] stage-2 configuration fix complete")


if __name__ == "__main__":
    main()