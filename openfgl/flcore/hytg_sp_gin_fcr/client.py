from __future__ import annotations

import os

import torch

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.utils import clone_state
from openfgl.flcore.hytg_sp_gin_fca.utils import infer_client_dataset
from openfgl.flcore.hytg_sp_gin_fcr.model import (
    GraphConsensusResidualGIN,
    upgrade_model_to_fcr,
)


class HyTGSPGINFCRClient(HyTGSPGINClient):
    """Frequency-wise consensus and client-private residual client."""

    SHARED_PREFIX = (
        "graph_convs.",
        "spectral_consensus",
    )
    SPECTRAL_PREFIX = (
        "spectral_readout.",
        "spectral_consensus",
    )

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
        self.fcr_mode = os.environ.get(
            "FCR_MODE", "on"
        ).strip().lower()
        self.fcr_private_scale = float(
            os.environ.get("FCR_PRIVATE_SCALE", "1.0")
        )
        if self.fcr_mode not in {"off", "on"}:
            raise ValueError("FCR_MODE must be off or on")
        if self.fcr_private_scale < 0.0:
            raise ValueError(
                "FCR_PRIVATE_SCALE must be non-negative"
            )
        self.fcr_dataset = infer_client_dataset(args, client_id)
        self._fcr_consensus_update = torch.zeros(
            max(1, self.readout_order - 1),
            int(self.args.hid_dim),
            dtype=torch.float32,
        )

        if self.fcr_mode == "on":
            if not self.spectral_enabled:
                raise RuntimeError(
                    "FCR_MODE=on requires SPECTRAL_GAMMA_MAX > 0"
                )
            upgraded = upgrade_model_to_fcr(
                self.task.model,
                private_scale=self.fcr_private_scale,
            )
            self.task.load_custom_model(upgraded)
            spectral_parameters = [
                parameter
                for name, parameter
                in upgraded.named_parameters()
                if name.startswith(self.SPECTRAL_PREFIX)
            ]
            if not spectral_parameters:
                raise RuntimeError(
                    "FCR exposes no spectral trainable parameters"
                )
            self._spectral_optimizer = torch.optim.Adam(
                spectral_parameters,
                lr=self.spectral_lr,
                weight_decay=self.spectral_weight_decay,
            )
            self.shared_parameter_names = tuple(
                name
                for name, _ in upgraded.named_parameters()
                if name.startswith(self.SHARED_PREFIX)
            )
            self.private_parameter_names = tuple(
                name
                for name, _ in upgraded.named_parameters()
                if name not in self.shared_parameter_names
            )
            self._received_shared_state = self._shared_state()
            self._trained_shared_state = clone_state(
                self._received_shared_state
            )

    def execute(self) -> None:
        if self.fcr_mode == "off":
            return super().execute()
        super().execute()
        model = self.task.model
        if not isinstance(model, GraphConsensusResidualGIN):
            raise RuntimeError("FCR client has wrong model type")

        current = model.spectral_consensus.detach().clone()
        received = self._received_shared_state[
            "spectral_consensus"
        ].to(
            device=current.device,
            dtype=current.dtype,
        )
        self._fcr_consensus_update = (
            current - received
        ).detach().cpu()
        self._trained_shared_state[
            "spectral_consensus"
        ] = current.detach().clone()

    def send_message(self) -> None:
        super().send_message()
        if self.fcr_mode == "off":
            return
        message = self.message_pool[
            f"client_{self.client_id}"
        ]
        message.update(
            {
                "fcr_mode": self.fcr_mode,
                "fcr_dataset": self.fcr_dataset,
                "fcr_private_scale": float(
                    self.fcr_private_scale
                ),
                "fcr_consensus_update": (
                    self._fcr_consensus_update
                    .detach()
                    .cpu()
                    .clone()
                ),
                "fcr_consensus_update_norm": float(
                    torch.linalg.vector_norm(
                        self._fcr_consensus_update.float()
                    ).item()
                ),
                "shared_scope": (
                    "graph_convs_plus_frequency_consensus"
                ),
                "personalization_scope": (
                    "client_private_lowrank_frequency_residual"
                ),
                "fcr_private_extra_upload_params": 0,
            }
        )


__all__ = ["HyTGSPGINFCRClient"]
