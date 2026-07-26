#!/usr/bin/env python3
"""Safely change only the frozen runner's CLI default adapter rank 4 -> 1."""

from pathlib import Path


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count == 0 and new in text:
        print(f"[SKIP] already patched: {path}")
        return
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match in {path}, found {count}"
        )
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[PATCHED] {path}")


root = Path(__file__).resolve().parents[1]

replace_once(
    root / "scripts" / "run_fedsla_xn.py",
    'parser.add_argument("--adapter-rank", type=int, default=4)',
    'parser.add_argument("--adapter-rank", type=int, default=1)',
)

replace_once(
    root / "scripts" / "run_fedsla_xn_one.sh",
    '--adapter-rank "${ADAPTER_RANK:-4}"',
    '--adapter-rank "${ADAPTER_RANK:-1}"',
)
