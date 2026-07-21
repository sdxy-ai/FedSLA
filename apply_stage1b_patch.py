#!/usr/bin/env python3
from __future__ import annotations

import py_compile
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def main() -> None:
    repo = Path.cwd()
    source_root = Path(__file__).resolve().parent
    target_client = repo / "openfgl/flcore/hytg_sp_gin_fst/client.py"
    if not target_client.exists():
        raise SystemExit("Run from OpenFGL root after installing hytg_sp_gin_fst")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = repo / "results/code_backups" / f"fst_stage1b_{stamp}"
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target_client, backup / "client.py")

    shutil.copy2(
        source_root / "openfgl/flcore/hytg_sp_gin_fst/client.py",
        target_client,
    )
    py_compile.compile(str(target_client), doraise=True)

    for name in ("analyze_fst_stage1b.py", "run_fst_stage1b_probe_30r.sh"):
        source = source_root / "scripts" / name
        target = repo / "scripts" / name
        shutil.copy2(source, target)
        target.chmod(target.stat().st_mode | 0o111)
        if target.suffix == ".py":
            py_compile.compile(str(target), doraise=True)
        else:
            subprocess.run(["bash", "-n", str(target)], check=True)

    print(f"[BACKUP] {backup}")
    print("[DONE] Stage-1B uncensored strong-probe patch installed")


if __name__ == "__main__":
    main()
