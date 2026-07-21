#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil


PATH = Path("openfgl/utils/basic_utils.py")

CLIENT_MARKER = 'args.fl_algorithm == "hytg_sp_gin_sra"'
SERVER_MARKER = 'HyTGSPGINSRAServer'

CLIENT_BLOCK = """
    if args.fl_algorithm == "hytg_sp_gin_sra":
        from openfgl.flcore.hytg_sp_gin_sra.client import (
            HyTGSPGINSRAClient,
        )
        return HyTGSPGINSRAClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

"""

SERVER_BLOCK = """
    if args.fl_algorithm == "hytg_sp_gin_sra":
        from openfgl.flcore.hytg_sp_gin_sra.server import (
            HyTGSPGINSRAServer,
        )
        return HyTGSPGINSRAServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )

"""


def main() -> None:
    if not PATH.exists():
        raise FileNotFoundError(PATH)

    text = PATH.read_text(encoding="utf-8")
    changed = False

    if CLIENT_MARKER not in text:
        server_pos = text.find("def load_server(")
        if server_pos < 0:
            raise RuntimeError("Cannot find load_server()")

        client_anchor = (
            '    if args.fl_algorithm == "hytg_sp_gin":'
        )
        client_pos = text.find(client_anchor, 0, server_pos)
        if client_pos < 0:
            raise RuntimeError(
                "Cannot find client hytg_sp_gin anchor"
            )
        text = (
            text[:client_pos]
            + CLIENT_BLOCK
            + text[client_pos:]
        )
        changed = True

    if SERVER_MARKER not in text:
        server_pos = text.find("def load_server(")
        if server_pos < 0:
            raise RuntimeError("Cannot find load_server()")

        server_anchor = (
            '    if args.fl_algorithm == "hytg_sp_gin":'
        )
        anchor_pos = text.find(server_anchor, server_pos)
        if anchor_pos < 0:
            raise RuntimeError(
                "Cannot find server hytg_sp_gin anchor"
            )
        text = (
            text[:anchor_pos]
            + SERVER_BLOCK
            + text[anchor_pos:]
        )
        changed = True

    if not changed:
        print("[SKIP] SRA registration already exists")
        return

    backup_dir = Path("results/code_backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = (
        backup_dir
        / f"basic_utils.py.before_sra_{stamp}"
    )
    shutil.copy2(PATH, backup)
    PATH.write_text(text, encoding="utf-8")

    print("[BACKUP]", backup)
    print("[PATCHED]", PATH)


if __name__ == "__main__":
    main()
