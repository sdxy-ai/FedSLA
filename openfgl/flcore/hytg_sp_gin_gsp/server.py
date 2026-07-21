from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer


class HyTGSPGINGSPServer(HyTGSPGINServer):
    """Parent aggregation plus simulator-side GSP diagnostics.

    The shared model, clustering, and communication protocol are inherited
    unchanged from ``HyTGSPGINServer``.
    """

    @staticmethod
    def _flatten_row(
        row: Mapping[str, object],
    ) -> Dict[str, object]:
        output: Dict[str, object] = {}
        for key, value in row.items():
            if key == "fingerprint" and isinstance(value, list):
                for index, item in enumerate(value):
                    output[f"fp_{index}"] = item
            elif key == "routing_weights" and isinstance(value, list):
                for index, item in enumerate(value):
                    output[f"route_{index}"] = item
            else:
                output[key] = value
        return output

    @staticmethod
    def _append_csv(
        path: Path,
        rows: Iterable[Mapping[str, object]],
    ) -> None:
        flattened = [
            HyTGSPGINGSPServer._flatten_row(row)
            for row in rows
        ]
        if not flattened:
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = sorted(
            {
                key
                for row in flattened
                for key in row
            }
        )
        exists = path.is_file() and path.stat().st_size > 0

        if exists:
            with path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as handle:
                reader = csv.reader(handle)
                existing_header = next(reader)
            if existing_header != fieldnames:
                raise RuntimeError(
                    f"CSV schema changed for {path}: "
                    f"existing={existing_header}, new={fieldnames}"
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
            writer.writerows(flattened)

    def _collect_gsp_diagnostics(self) -> None:
        sampled = [
            int(value)
            for value in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]
        probe_rows: List[Mapping[str, object]] = []
        route_rows: List[Mapping[str, object]] = []
        summaries: List[Mapping[str, object]] = []

        for client_id in sampled:
            message = self.message_pool.get(
                f"client_{client_id}",
                {},
            )
            probe_rows.extend(message.get("gsp_probe_rows", []))
            route_rows.extend(message.get("gsp_route_rows", []))
            summary = message.get("gsp_summary", {})
            if isinstance(summary, dict) and summary:
                summaries.append(summary)

        self._append_csv(
            self._result_dir / "gsp_instance_probe.csv",
            probe_rows,
        )
        self._append_csv(
            self._result_dir / "gsp_instance_routes.csv",
            route_rows,
        )

        if summaries:
            path = self._result_dir / "gsp_round_summary.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "server_round": int(self.round),
                            "clients": summaries,
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )

    def execute(self) -> None:
        super().execute()
        self._collect_gsp_diagnostics()


__all__ = ["HyTGSPGINGSPServer"]
