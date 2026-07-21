from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin_csa.descriptor import (
    DatasetSpectralDescriptor,
    compute_dataset_descriptor,
)


class HyTGSPGINCSASourceClient(HyTGSPGINClient):
    """Parent FedSLA client plus cold-start source artifact export."""

    def __init__(
        self,
        args,
        client_id,
        data,
        data_dir,
        message_pool,
        device,
    ) -> None:
        super().__init__(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )
        self.csa_descriptor_k = int(
            os.environ.get("CSA_DESCRIPTOR_K", "7")
        )
        self.csa_descriptor_max_graphs = int(
            os.environ.get("CSA_DESCRIPTOR_MAX_GRAPHS", "0")
        )
        self.csa_response_key = str(
            os.environ.get(
                "CSA_SOURCE_RESPONSE_KEY",
                "trained_response",
            )
        ).strip()
        self._csa_descriptor: Optional[
            DatasetSpectralDescriptor
        ] = None
        self._csa_trained_response: Optional[
            torch.Tensor
        ] = None

    def _train_spectral_readout(
        self,
        train_loader,
        gamma_cap: float,
    ) -> Tuple[float, int]:
        output = super()._train_spectral_readout(
            train_loader,
            gamma_cap,
        )
        if self.spectral_enabled:
            self._csa_trained_response = (
                self.task.model
                .spectral_response_matrix()
                .detach()
                .cpu()
                .clone()
            )
        return output

    def _dataset_name(self) -> str:
        datasets = getattr(self.args, "dataset", [])
        if isinstance(datasets, (list, tuple)):
            if 0 <= int(self.client_id) < len(datasets):
                return str(datasets[int(self.client_id)])
        return str(datasets)

    def execute(self) -> None:
        super().execute()
        if self._csa_descriptor is None:
            self._csa_descriptor = compute_dataset_descriptor(
                self._train_loader(),
                order_count=self.csa_descriptor_k,
                max_graphs=self.csa_descriptor_max_graphs,
                eps=self.sp_eps,
            )

    def send_message(self) -> None:
        super().send_message()
        if self._csa_descriptor is None:
            raise RuntimeError(
                "Cold-start source descriptor is unavailable"
            )
        message = self.message_pool[
            f"client_{self.client_id}"
        ]
        if self.spectral_enabled:
            deployed = (
                self.task.model
                .spectral_response_matrix()
                .detach()
                .cpu()
                .clone()
            )
        else:
            deployed = torch.zeros(
                max(1, self.readout_order - 1),
                int(self.args.hid_dim),
                dtype=torch.float32,
            )
        trained = (
            self._csa_trained_response
            if self._csa_trained_response is not None
            else deployed
        )
        message.update(
            {
                "csa_dataset": self._dataset_name(),
                "csa_descriptor": (
                    self._csa_descriptor.vector
                    .detach().cpu().clone()
                ),
                "csa_descriptor_energy": (
                    self._csa_descriptor.normalized_energy
                    .detach().cpu().clone()
                ),
                "csa_descriptor_graph_count": int(
                    self._csa_descriptor.graph_count
                ),
                "csa_descriptor_mean_nodes": float(
                    self._csa_descriptor.mean_nodes
                ),
                "csa_descriptor_mean_edges": float(
                    self._csa_descriptor.mean_edges
                ),
                "csa_descriptor_mean_degree": float(
                    self._csa_descriptor.mean_degree
                ),
                "csa_descriptor_degree_cv": float(
                    self._csa_descriptor.degree_cv
                ),
                "csa_descriptor_mean_density": float(
                    self._csa_descriptor.mean_density
                ),
                "csa_descriptor_entropy": float(
                    self._csa_descriptor.entropy
                ),
                "csa_trained_response": (
                    trained.detach().cpu().clone()
                ),
                "csa_deployed_response": (
                    deployed.detach().cpu().clone()
                ),
                "csa_source_response_key": (
                    self.csa_response_key
                ),
            }
        )


__all__ = ["HyTGSPGINCSASourceClient"]
