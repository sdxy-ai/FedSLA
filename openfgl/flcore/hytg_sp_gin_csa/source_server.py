from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List

import torch

from openfgl.flcore.hytg_sp_gin.server import (
    HyTGSPGINServer,
)
from openfgl.flcore.hytg_sp_gin_csa.utils import (
    cpu_clone_state,
)


class HyTGSPGINCSASourceServer(HyTGSPGINServer):
    """FedSLA server that exports the unseen-client source bundle."""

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
        self.csa_export_every = int(
            os.environ.get("CSA_EXPORT_EVERY", "0")
        )
        self.csa_bundle_name = str(
            os.environ.get(
                "CSA_BUNDLE_NAME",
                "coldstart_source_bundle.pt",
            )
        ).strip()
        self.csa_holdout = str(
            os.environ.get("CSA_HOLDOUT", "")
        ).strip()

    def _should_export(self) -> bool:
        round_id = int(self.message_pool.get("round", 0))
        final_round = int(self.args.num_rounds) - 1
        if round_id == final_round:
            return True
        return bool(
            self.csa_export_every > 0
            and (round_id + 1) % self.csa_export_every == 0
        )

    def _collect_sources(self) -> List[Dict[str, object]]:
        sources: List[Dict[str, object]] = []
        for client_id in range(self.num_clients):
            message = self.message_pool.get(
                f"client_{client_id}",
                {},
            )
            if "csa_descriptor" not in message:
                continue
            sources.append(
                {
                    "client_id": int(client_id),
                    "dataset": str(
                        message.get(
                            "csa_dataset",
                            client_id,
                        )
                    ),
                    "descriptor": torch.as_tensor(
                        message["csa_descriptor"],
                        dtype=torch.float32,
                    ).detach().cpu().clone(),
                    "descriptor_energy": torch.as_tensor(
                        message.get(
                            "csa_descriptor_energy",
                            [],
                        ),
                        dtype=torch.float32,
                    ).detach().cpu().clone(),
                    "descriptor_graph_count": int(
                        message.get(
                            "csa_descriptor_graph_count",
                            0,
                        )
                    ),
                    "mean_nodes": float(
                        message.get(
                            "csa_descriptor_mean_nodes",
                            0.0,
                        )
                    ),
                    "mean_edges": float(
                        message.get(
                            "csa_descriptor_mean_edges",
                            0.0,
                        )
                    ),
                    "mean_degree": float(
                        message.get(
                            "csa_descriptor_mean_degree",
                            0.0,
                        )
                    ),
                    "degree_cv": float(
                        message.get(
                            "csa_descriptor_degree_cv",
                            0.0,
                        )
                    ),
                    "mean_density": float(
                        message.get(
                            "csa_descriptor_mean_density",
                            0.0,
                        )
                    ),
                    "entropy": float(
                        message.get(
                            "csa_descriptor_entropy",
                            0.0,
                        )
                    ),
                    "trained_response": torch.as_tensor(
                        message["csa_trained_response"],
                        dtype=torch.float32,
                    ).detach().cpu().clone(),
                    "deployed_response": torch.as_tensor(
                        message["csa_deployed_response"],
                        dtype=torch.float32,
                    ).detach().cpu().clone(),
                    "selected_gamma": float(
                        message.get(
                            "spectral_selected_gamma",
                            0.0,
                        )
                    ),
                    "spectral_accepted": int(
                        message.get(
                            "spectral_accepted",
                            0,
                        )
                    ),
                    "spectral_val_macro_f1_gain": float(
                        message.get(
                            "spectral_val_macro_f1_gain",
                            0.0,
                        )
                    ),
                }
            )
        if len(sources) != self.num_clients:
            raise RuntimeError(
                "Cold-start bundle did not receive all source clients: "
                f"received={len(sources)} expected={self.num_clients}"
            )
        return sources

    def _write_bundle(self) -> None:
        sources = self._collect_sources()
        self._result_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        bundle_path = self._result_dir / self.csa_bundle_name
        payload = {
            "schema_version": 1,
            "holdout": self.csa_holdout,
            "seed": int(getattr(self.args, "seed", 0)),
            "round": int(self.message_pool.get("round", 0)),
            "source_datasets": [
                str(entry["dataset"])
                for entry in sources
            ],
            "global_state": cpu_clone_state(
                self.global_state
            ),
            "sources": sources,
            "config": {
                "hid_dim": int(self.args.hid_dim),
                "num_layers": int(self.args.num_layers),
                "spectral_readout_k": int(
                    os.environ.get(
                        "SPECTRAL_READOUT_K",
                        "5",
                    )
                ),
                "spectral_readout_rank": int(
                    os.environ.get(
                        "SPECTRAL_READOUT_RANK",
                        "2",
                    )
                ),
                "descriptor_k": int(
                    os.environ.get(
                        "CSA_DESCRIPTOR_K",
                        "7",
                    )
                ),
            },
        }
        torch.save(payload, bundle_path)

        csv_path = (
            self._result_dir
            / "coldstart_source_profiles.csv"
        )
        energy_width = max(
            int(entry["descriptor_energy"].numel())
            for entry in sources
        )
        rows = []
        for entry in sources:
            row = {
                "holdout": self.csa_holdout,
                "seed": int(getattr(self.args, "seed", 0)),
                "round": int(
                    self.message_pool.get("round", 0)
                ),
                "client_id": int(entry["client_id"]),
                "dataset": str(entry["dataset"]),
                "descriptor_graph_count": int(
                    entry["descriptor_graph_count"]
                ),
                "mean_nodes": float(entry["mean_nodes"]),
                "mean_edges": float(entry["mean_edges"]),
                "mean_degree": float(entry["mean_degree"]),
                "degree_cv": float(entry["degree_cv"]),
                "mean_density": float(entry["mean_density"]),
                "entropy": float(entry["entropy"]),
                "selected_gamma": float(
                    entry["selected_gamma"]
                ),
                "spectral_accepted": int(
                    entry["spectral_accepted"]
                ),
                "spectral_val_macro_f1_gain": float(
                    entry["spectral_val_macro_f1_gain"]
                ),
                "trained_response_norm": float(
                    torch.linalg.vector_norm(
                        entry["trained_response"]
                    ).item()
                ),
                "deployed_response_norm": float(
                    torch.linalg.vector_norm(
                        entry["deployed_response"]
                    ).item()
                ),
            }
            energy = entry["descriptor_energy"].tolist()
            for index in range(energy_width):
                row[f"energy_{index}"] = (
                    float(energy[index])
                    if index < len(energy)
                    else 0.0
                )
            rows.append(row)

        fieldnames = sorted(
            {key for row in rows for key in row}
        )
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"[CSA BUNDLE] {bundle_path}")
        print(f"[CSA PROFILES] {csv_path}")

    def execute(self) -> None:
        super().execute()
        if self._should_export():
            self._write_bundle()


__all__ = ["HyTGSPGINCSASourceServer"]
