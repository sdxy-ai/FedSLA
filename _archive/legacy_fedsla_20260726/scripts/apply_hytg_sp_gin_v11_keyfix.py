#!/usr/bin/env python3
from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path


def backup_once(
    path: Path,
) -> None:
    backup = path.with_name(
        path.name
        + ".before_hytg_sp_gin_v11_keyfix"
    )
    if not backup.exists():
        shutil.copy2(
            path,
            backup,
        )
        print(f"[BACKUP] {backup}")


def add_repo_path(
    path: Path,
) -> None:
    text = path.read_text(
        encoding="utf-8",
    )

    marker_text = (
        "REPO_ROOT = "
        "Path(__file__).resolve().parents[1]"
    )
    if marker_text in text:
        print(
            f"[PATH ALREADY FIXED] {path}"
        )
        return

    block = (
        "from pathlib import Path\n"
        "import sys\n\n"
        "REPO_ROOT = "
        "Path(__file__).resolve().parents[1]\n"
        "if str(REPO_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(REPO_ROOT))\n\n"
    )
    marker = (
        "from __future__ import annotations\n\n"
    )

    if marker in text:
        text = text.replace(
            marker,
            marker + block,
            1,
        )
    else:
        text = block + text

    path.write_text(
        text,
        encoding="utf-8",
    )
    print(f"[PATH FIXED] {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    source_root = (
        Path(__file__).resolve().parents[1]
    )

    source_model = (
        source_root
        / "openfgl/flcore/hytg_sp_gin/model.py"
    )
    target_model = (
        repo
        / "openfgl/flcore/hytg_sp_gin/model.py"
    )

    if not source_model.is_file():
        raise SystemExit(
            f"Missing source model: {source_model}"
        )
    if not target_model.is_file():
        raise SystemExit(
            f"Missing target model: {target_model}"
        )

    backup_once(target_model)
    shutil.copy2(
        source_model,
        target_model,
    )
    print(
        f"[REPLACED] {target_model}"
    )

    for relative in [
        "tests/test_hytg_sp_gin_utils.py",
        "tests/test_hytg_sp_gin_backbone.py",
    ]:
        test_path = repo / relative
        if not test_path.is_file():
            raise SystemExit(
                f"Missing test: {test_path}"
            )
        backup_once(test_path)
        add_repo_path(test_path)

    source_test = (
        source_root
        / "tests/test_hytg_sp_gin_backbone.py"
    )
    target_test = (
        repo
        / "tests/test_hytg_sp_gin_backbone.py"
    )
    shutil.copy2(
        source_test,
        target_test,
    )
    print(
        f"[REPLACED] {target_test}"
    )

    for path in [
        target_model,
        repo
        / "tests/test_hytg_sp_gin_utils.py",
        target_test,
    ]:
        py_compile.compile(
            str(path),
            doraise=True,
        )
        print(
            f"[COMPILE PASS] {path}"
        )

    print(
        "[OK] HyTG-SP-GIN v1.1 "
        "key/path fix installed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
