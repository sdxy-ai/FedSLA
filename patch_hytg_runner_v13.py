#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def find_case_block(
    text: str,
    case_name: str,
) -> tuple[int, int, str]:
    pattern = re.compile(
        rf"(?ms)^[ \t]*{re.escape(case_name)}\)"
        rf".*?^[ \t]*;;[ \t]*$"
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {case_name}) block, "
            f"found {len(matches)}"
        )
    match = matches[0]
    return match.start(), match.end(), match.group(0)


def patch_cluster_block(block: str) -> str:
    rank0 = re.compile(
        r"(?m)^([ \t]*)--rank[ \t]+0([ \t]*)$"
    )
    rank1 = re.compile(
        r"(?m)^[ \t]*--rank[ \t]+1[ \t]*$"
    )

    count0 = len(rank0.findall(block))
    if count0 == 1:
        block = rank0.sub(
            r"\1--rank 1\2",
            block,
            count=1,
        )
    elif count0 > 1:
        raise RuntimeError(
            "Multiple --rank 0 entries found inside "
            "hytg_cluster block"
        )
    elif not rank1.search(block):
        raise RuntimeError(
            "No --rank 0 or --rank 1 found inside "
            "hytg_cluster block"
        )

    required = {
        "adapter_alpha": "0",
        "adapter_epochs": "0",
        "safe_adapter": "0",
    }
    for name, expected in required.items():
        pattern = re.compile(
            rf"(?m)^[ \t]*--{name}[ \t]+"
            rf"{re.escape(expected)}(?:\.0)?[ \t]*$"
        )
        if not pattern.search(block):
            raise RuntimeError(
                f"hytg_cluster block must contain "
                f"--{name} {expected}"
            )

    return block


def patch_gcfl_block(block: str) -> str:
    additions = []
    checks = {
        "adapter_epochs": "0",
        "adapter_alpha": "0",
        "rank": "1",
        "safe_adapter": "0",
    }
    for name, value in checks.items():
        pattern = re.compile(
            rf"(?m)^[ \t]*--{name}[ \t]+"
            rf"{re.escape(value)}(?:\.0)?[ \t]*$"
        )
        if not pattern.search(block):
            additions.append(
                f"        --{name} {value}\n"
            )

    if additions:
        closing = re.search(
            r"(?m)^([ \t]*)\)[ \t]*$",
            block,
        )
        if closing is None:
            raise RuntimeError(
                "Could not locate method_args closing "
                "parenthesis in gcfl_plus block"
            )
        block = (
            block[:closing.start()]
            + "".join(additions)
            + block[closing.start():]
        )

    return block


def add_rank_guard(text: str) -> str:
    if "ADAPTER_RANK must be >= 1" in text:
        return text

    split_check = re.compile(
        r'(?ms)^if \[\[ ! -f "\$\{SPLIT_FILE\}" \]\]; then'
        r'.*?^fi[ \t]*\n'
    )
    matches = list(split_check.finditer(text))
    if len(matches) != 1:
        raise RuntimeError(
            "Could not uniquely locate SPLIT_FILE "
            "preflight block"
        )

    guard = r'''
if [[ "${ADAPTER_RANK}" -lt 1 ]]; then
  echo "[FATAL] ADAPTER_RANK must be >= 1; use adapter_alpha=0 for no-adapter ablations." >&2
  exit 1
fi
'''
    match = matches[0]
    return (
        text[:match.end()]
        + guard
        + text[match.end():]
    )


def validate_shell(text: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".sh",
        delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)

    try:
        result = subprocess.run(
            ["bash", "-n", str(temporary)],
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
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Robustly fix HyTG cluster-only rank=0 "
            "without depending on exact block formatting."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()

    runner = (
        args.repo.resolve()
        / "scripts/run_fedsla_hytg_v1.sh"
    )
    if not runner.is_file():
        raise SystemExit(
            f"Missing runner: {runner}"
        )

    original = runner.read_text(
        encoding="utf-8"
    )
    patched = original

    start, end, block = find_case_block(
        patched,
        "hytg_cluster",
    )
    new_block = patch_cluster_block(block)
    patched = (
        patched[:start]
        + new_block
        + patched[end:]
    )

    start, end, block = find_case_block(
        patched,
        "gcfl_plus",
    )
    new_block = patch_gcfl_block(block)
    patched = (
        patched[:start]
        + new_block
        + patched[end:]
    )

    patched = add_rank_guard(patched)

    if re.search(
        r"(?m)^[ \t]*--rank[ \t]+0[ \t]*$",
        patched,
    ):
        raise RuntimeError(
            "A standalone --rank 0 remains after patch"
        )

    validate_shell(patched)

    backup = runner.with_name(
        runner.name + ".before_v13_rank_fix"
    )
    if not backup.exists():
        shutil.copy2(runner, backup)
        print(f"[BACKUP] {backup}")

    if patched != original:
        runner.write_text(
            patched,
            encoding="utf-8",
        )
        print(f"[PATCHED] {runner}")
    else:
        print(
            "[UNCHANGED] Runner was already fixed."
        )

    print(
        "[OK] HyTG runner v1.3 robust "
        "rank/fairness fix applied."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())