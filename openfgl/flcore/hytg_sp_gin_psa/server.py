from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List, Mapping

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer


class HyTGSPGINPSAServer(HyTGSPGINServer):
    """Parent aggregation plus simulator-only PSA diagnostics."""

    @staticmethod
    def _append_csv(
        path: Path,
        rows: Iterable[Mapping[str, object]],
    ) -> None:
        rows = [dict(row) for row in rows]
        if not rows:
            return
        fieldnames = sorted(
            {
                key
                for row in rows
                for key in row
            }
        )
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        exists = (
            path.is_file()
            and path.stat().st_size > 0
        )
        if exists:
            with path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as handle:
                existing = next(csv.reader(handle))
            if existing != fieldnames:
                raise RuntimeError(
                    f"PSA diagnostic schema changed: {path}"
                )
        with path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
            )
            if not exists:
                writer.writeheader()
            writer.writerows(rows)

    def _collect_psa_rows(self) -> None:
        rows: List[Mapping[str, object]] = []
        sampled = [
            int(value)
            for value in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]
        for client_id in sampled:
            message = self.message_pool.get(
                f"client_{client_id}",
                {},
            )
            rows.extend(
                message.get(
                    "psa_diagnostic_rows",
                    [],
                )
            )
        self._append_csv(
            self._result_dir
            / "psa_layer_diagnostics.csv",
            rows,
        )

    def execute(self) -> None:
        super().execute()
        self._collect_psa_rows()


__all__ = ["HyTGSPGINPSAServer"]
