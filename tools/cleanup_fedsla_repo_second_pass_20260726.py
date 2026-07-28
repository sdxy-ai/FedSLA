#!/usr/bin/env python3
"""Second-pass, archive-only cleanup for the frozen FedSLA-XN repository.

The first cleanup pass followed explicit name tokens and intentionally left
unclassified files for review. This pass handles the remaining root logs,
development scripts, and non-final logs. It never permanently deletes files
and never scans data/, openfgl/, or results/.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


KEEP_ROOT_FILES = {
    ".gitignore",
    ".readthedocs.yaml",
    "LICENSE",
    "README.md",
    "FEDSLA_PROX_README.md",
    "MANIFEST.json",
    "SHA256SUMS",
    "cleanup_keep_inventory.txt",
    "cleanup_plan.csv",
    "cleanup_second_pass_plan.csv",
    "pyproject.toml",
    "run_exp.py",
    "run_fedsla.py",
    "run_local_single_dataset.py",
}

# Frozen method, optional method-selection audit, and formal baseline runners.
KEEP_SCRIPTS = {
    "scripts/run_fedsla_xn.py",
    "scripts/fedsla_prox_utils.py",
    "scripts/run_fedsla_prox.py",
    "scripts/run_fedsla_prox_one.sh",
    "scripts/run_fedsla_prox_final200.sh",
    "scripts/analyze_fedsla_prox_final.py",
    "scripts/analyze_fedsla_prox_mechanism.py",
    "scripts/run_fedsla_prox_fast_screen.sh",
    "scripts/analyze_fedsla_prox_fast_screen.py",
    "scripts/check_fedsla_prox_smoke.py",
    "scripts/run_fedprox_core.py",
    "scripts/run_fedprox_core_one.sh",
    "scripts/run_fedprox_core_matrix.sh",
    "scripts/analyze_fedprox_core.py",
    "scripts/check_fedprox_mu0_parity.py",
    "scripts/run_ditto_core.py",
    "scripts/run_ditto_core_one.sh",
    "scripts/run_ditto_core_matrix.sh",
    "scripts/analyze_ditto_core.py",
}

# The required method log plus identifiable final baseline logs.
KEEP_LOG_PATHS = {
    "logs/fedsla_prox_final200_v1.log",
    "logs/core_baselines_final200_select_v1.log",
    "logs/xn_rank24_final200.log",
}
KEEP_LOG_PREFIXES = {
    "logs/fedsla_xn_overnight_final200_",
}


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def keep_log(path: str) -> bool:
    return path in KEEP_LOG_PATHS or any(
        path.startswith(prefix) for prefix in KEEP_LOG_PREFIXES
    )


def inventory(root: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []

    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        rel = relative(path, root)
        if rel in KEEP_ROOT_FILES:
            rows.append(("KEEP", rel, "repository/final metadata whitelist"))
        else:
            rows.append(("ARCHIVE", rel, "root-level experiment artifact"))

    scripts = root / "scripts"
    if scripts.is_dir():
        for path in sorted(scripts.rglob("*")):
            if not path.is_file():
                continue
            rel = relative(path, root)
            if rel in KEEP_SCRIPTS:
                rows.append(("KEEP", rel, "final or formal-baseline script"))
            else:
                rows.append(("ARCHIVE", rel, "non-final development script"))

    logs = root / "logs"
    if logs.is_dir():
        for path in sorted(logs.rglob("*")):
            if not path.is_file():
                continue
            rel = relative(path, root)
            if keep_log(rel):
                rows.append(("KEEP", rel, "final method/baseline log"))
            else:
                rows.append(("ARCHIVE", rel, "non-final experiment log"))

    for cache in (root / "__pycache__", scripts / "__pycache__"):
        if cache.is_dir():
            rows.append(("ARCHIVE", relative(cache, root), "cache directory"))

    seen: set[str] = set()
    deduplicated: list[tuple[str, str, str]] = []
    for row in rows:
        if row[1] not in seen:
            seen.add(row[1])
            deduplicated.append(row)
    return deduplicated


def validate_destination(root: Path, archive: Path) -> None:
    if root == archive or root in archive.parents:
        return
    raise SystemExit(f"[ERROR] Archive must be inside repository: {archive}")


def write_plan(
    root: Path,
    rows: list[tuple[str, str, str]],
) -> Path:
    plan = root / "cleanup_second_pass_plan.csv"
    with plan.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["action", "path", "reason"])
        writer.writerows(rows)
    return plan


def archive_rows(
    root: Path,
    archive: Path,
    rows: list[tuple[str, str, str]],
) -> int:
    validate_destination(root, archive)
    candidates = [row for row in rows if row[0] == "ARCHIVE"]

    # Refuse the entire operation before moving anything if a collision exists.
    collisions = [
        rel
        for _, rel, _ in candidates
        if (root / rel).exists() and (archive / rel).exists()
    ]
    if collisions:
        preview = "\n".join(collisions[:20])
        raise SystemExit(f"[ERROR] Archive target collision(s):\n{preview}")

    archive.mkdir(parents=True, exist_ok=True)
    moved = 0

    # Move cache directories first; their child files are not separate rows.
    candidates.sort(
        key=lambda row: (
            0 if (root / row[1]).is_dir() else 1,
            row[1].count("/"),
            row[1],
        )
    )
    covered: list[Path] = []
    for _, rel, reason in candidates:
        source = root / rel
        if not source.exists():
            continue
        if any(parent in source.parents for parent in covered):
            continue
        destination = archive / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        if destination.is_dir():
            covered.append(source)
        moved += 1
        print(f"[MOVED] {rel}  # {reason}")
    return moved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--mode",
        choices=("plan", "archive"),
        default="plan",
    )
    parser.add_argument(
        "--archive-root",
        default="_archive/legacy_fedsla_20260726/second_pass",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    required = root / "scripts" / "run_fedsla_xn.py"
    if not required.is_file():
        raise SystemExit(f"[ERROR] Frozen runner is missing: {required}")

    rows = inventory(root)
    plan = write_plan(root, rows)
    keep_count = sum(row[0] == "KEEP" for row in rows)
    archive_count = sum(row[0] == "ARCHIVE" for row in rows)
    print(f"[PLAN] {plan}")
    print(f"[COUNTS] keep={keep_count} archive={archive_count}")

    if args.mode == "archive":
        archive = (root / args.archive_root).resolve()
        moved = archive_rows(root, archive, rows)
        print(f"[DONE] moved={moved} archive={archive}")
        print("No permanent deletion was performed.")


if __name__ == "__main__":
    main()
