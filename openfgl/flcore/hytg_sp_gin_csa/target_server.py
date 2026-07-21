from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, Mapping

import torch

from openfgl.flcore.hytg_sp_gin.server import (
    HyTGSPGINServer,
)
from openfgl.flcore.hytg_sp_gin_csa.utils import (
    cpu_clone_state,
    safe_torch_load,
)


class HyTGSPGINCSATargetServer(HyTGSPGINServer):
    """Fixed source-backbone server for one-round unseen target audits."""

    def __init__(
        self,
        args,
        global_data,
        data_dir,
        message_pool,
        device,
    ) -> None:
        super().__init__(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )
        bundle_path = str(
            os.environ.get("CSA_BUNDLE", "")
        ).strip()
        if not bundle_path:
            raise ValueError("CSA_BUNDLE is required")
        self.csa_bundle_path = Path(bundle_path)
        if not self.csa_bundle_path.is_file():
            raise FileNotFoundError(
                f"Missing source bundle: {self.csa_bundle_path}"
            )
        self.csa_bundle = safe_torch_load(
            str(self.csa_bundle_path)
        )
        state = self.csa_bundle.get(
            "global_state",
            {},
        )
        if not state:
            raise RuntimeError(
                "Source bundle has no global_state"
            )
        expected = set(self.global_state)
        received = set(state)
        if expected != received:
            raise RuntimeError(
                "Source bundle shared-state keys differ: "
                f"missing={sorted(expected-received)} "
                f"unexpected={sorted(received-expected)}"
            )
        self.global_state = {
            name: value.to(
                device=self.device,
                dtype=self.global_state[name].dtype,
            ).detach().clone()
            for name, value in state.items()
        }

    def send_message(self) -> None:
        sampled = [
            int(value)
            for value in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]
        if sampled != [0]:
            raise RuntimeError(
                "Cold-start target audit requires one client"
            )
        state = cpu_clone_state(self.global_state)
        self.message_pool["server"] = {
            "round": int(
                self.message_pool.get("round", 0)
            ),
            "global_state": state,
            "global_state_by_client": {0: state},
            "csa_source_bundle": self.csa_bundle,
            "csa_bundle_path": str(
                self.csa_bundle_path
            ),
            "num_download_params": int(
                sum(value.numel() for value in state.values())
            ),
            "hytg_summary": {},
            "supa_summary": {},
        }

    @staticmethod
    def _append_row(
        path: Path,
        row: Mapping[str, object],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        resolved = dict(row)
        fieldnames = sorted(resolved)
        exists = path.is_file() and path.stat().st_size > 0
        if exists:
            with path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as handle:
                existing = next(csv.reader(handle))
            if existing != fieldnames:
                raise RuntimeError(
                    "Cold-start audit CSV schema changed"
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
            writer.writerow(resolved)

    def execute(self) -> None:
        message = self.message_pool.get(
            "client_0",
            {},
        )
        row = message.get("csa_target_row")
        if not isinstance(row, dict):
            raise RuntimeError(
                "Target client did not provide audit row"
            )
        row = dict(row)
        row["bundle_path"] = str(
            self.csa_bundle_path
        )
        row["source_bundle_holdout"] = str(
            self.csa_bundle.get("holdout", "")
        )
        row["source_bundle_seed"] = int(
            self.csa_bundle.get("seed", 0)
        )
        row["source_bundle_round"] = int(
            self.csa_bundle.get("round", 0)
        )
        self._append_row(
            self._result_dir
            / "coldstart_target_audit.csv",
            row,
        )
        final_response = message.get(
            "csa_final_response"
        )
        if final_response is not None:
            torch.save(
                torch.as_tensor(
                    final_response,
                    dtype=torch.float32,
                ).detach().cpu(),
                self._result_dir
                / "coldstart_target_response.pt",
            )


__all__ = ["HyTGSPGINCSATargetServer"]
