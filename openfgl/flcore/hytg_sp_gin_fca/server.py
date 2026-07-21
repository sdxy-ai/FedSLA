from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List, Mapping

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer


class HyTGSPGINFCAServer(HyTGSPGINServer):
    """Parent server plus simulator-only FCA CSV logging."""

    @staticmethod
    def _append_csv(
        path: Path,
        rows: Iterable[Mapping[str, object]],
    ) -> None:
        values = [dict(row) for row in rows]
        if not values:
            return
        fieldnames = sorted(
            {key for row in values for key in row}
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.is_file() and path.stat().st_size > 0
        if exists:
            with path.open(
                "r", newline="", encoding="utf-8",
            ) as handle:
                existing = next(csv.reader(handle))
            if existing != fieldnames:
                raise RuntimeError(
                    f"FCA CSV schema changed for {path}"
                )
        with path.open(
            "a", newline="", encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames,
            )
            if not exists:
                writer.writeheader()
            writer.writerows(values)

    def _collect_rows(self):
        profiles: List[Mapping[str, object]] = []
        utilities: List[Mapping[str, object]] = []
        updates: List[Mapping[str, object]] = []
        for client_id in self.message_pool.get(
            "sampled_clients", [],
        ):
            message = self.message_pool.get(
                f"client_{int(client_id)}", {},
            )
            profiles.extend(message.get("fca_profile_rows", []))
            utilities.extend(message.get("fca_utility_rows", []))
            updates.extend(message.get("fca_update_rows", []))
        return profiles, utilities, updates

    def execute(self) -> None:
        profiles, utilities, updates = self._collect_rows()
        super().execute()
        self._append_csv(
            self._result_dir / "fca_data_profiles.csv",
            profiles,
        )
        self._append_csv(
            self._result_dir / "fca_order_utility.csv",
            utilities,
        )
        self._append_csv(
            self._result_dir / "fca_order_updates.csv",
            updates,
        )


__all__ = ["HyTGSPGINFCAServer"]
