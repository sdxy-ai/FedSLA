from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List, Mapping

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer


class HyTGSPGINSOSServer(HyTGSPGINServer):
    """Parent aggregation plus simulator-only SOS diagnostic logging."""

    @staticmethod
    def _append_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
        values = [dict(row) for row in rows]
        if not values:
            return
        fieldnames = sorted({key for row in values for key in row})
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.is_file() and path.stat().st_size > 0
        if exists:
            with path.open("r", newline="", encoding="utf-8") as handle:
                existing = next(csv.reader(handle))
            if existing != fieldnames:
                raise RuntimeError(f"SOS CSV schema changed for {path}")
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerows(values)

    def _collect_rows(self):
        candidates: List[Mapping[str, object]] = []
        crossfit: List[Mapping[str, object]] = []
        selections: List[Mapping[str, object]] = []
        for client_id in self.message_pool.get("sampled_clients", []):
            message = self.message_pool.get(f"client_{int(client_id)}", {})
            candidates.extend(message.get("sos_candidate_rows", []))
            crossfit.extend(message.get("sos_crossfit_rows", []))
            selections.extend(message.get("sos_selection_rows", []))
        return candidates, crossfit, selections

    def execute(self) -> None:
        candidates, crossfit, selections = self._collect_rows()
        super().execute()
        self._append_csv(
            self._result_dir / "sos_mask_candidates.csv", candidates
        )
        self._append_csv(
            self._result_dir / "sos_mask_crossfit.csv", crossfit
        )
        self._append_csv(
            self._result_dir / "sos_mask_selection.csv", selections
        )


__all__ = ["HyTGSPGINSOSServer"]
