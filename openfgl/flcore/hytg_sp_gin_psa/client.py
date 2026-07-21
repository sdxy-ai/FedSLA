from __future__ import annotations

import os
from typing import Dict, List, Tuple

import torch

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.utils import clone_state
from openfgl.flcore.hytg_sp_gin_psa.model import (
    GraphSpectralPropagationGIN,
    upgrade_model_to_psa,
)


TensorState = Dict[str, torch.Tensor]


class HyTGSPGINPSAClient(HyTGSPGINClient):
    """Propagation-aware private spectral adapter client."""

    SHARED_PREFIX = "graph_convs."
    SPECTRAL_PREFIX = (
        "spectral_readout.",
        "spectral_adapters.",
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
        self.psa_mode = str(
            os.environ.get("PSA_MODE", "off")
        ).strip().lower()
        self.psa_placement = str(
            os.environ.get("PSA_PLACEMENT", "all")
        ).strip().lower()
        self.psa_adapter_kind = str(
            os.environ.get("PSA_ADAPTER_KIND", "spectral")
        ).strip().lower()
        self.psa_order = int(os.environ.get("PSA_ORDER", "5"))
        self.psa_rank = int(os.environ.get("PSA_RANK", "2"))
        self.psa_max_residual_ratio = float(
            os.environ.get(
                "PSA_MAX_RESIDUAL_RATIO", "0.25"
            )
        )
        self.psa_diagnostics = str(
            os.environ.get("PSA_DIAGNOSTICS", "1")
        ).strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        self.psa_diagnostic_every = int(
            os.environ.get("PSA_DIAGNOSTIC_EVERY", "5")
        )
        self.psa_diagnostic_start = int(
            os.environ.get("PSA_DIAGNOSTIC_START", "10")
        )
        self.psa_diagnostic_gamma = float(
            os.environ.get("PSA_DIAGNOSTIC_GAMMA", "0.2")
        )
        self.psa_diagnostic_max_batches = int(
            os.environ.get(
                "PSA_DIAGNOSTIC_MAX_BATCHES", "1"
            )
        )
        self._validate_psa_config()

        self._psa_round = 0
        self._psa_diagnostic_rows: List[
            Dict[str, object]
        ] = []

        if self.psa_mode == "on":
            if not self.spectral_enabled:
                raise RuntimeError(
                    "PSA_MODE=on requires SPECTRAL_GAMMA_MAX > 0"
                )
            upgraded = upgrade_model_to_psa(
                self.task.model,
                placement=self.psa_placement,
                adapter_kind=self.psa_adapter_kind,
                psa_order=self.psa_order,
                psa_rank=self.psa_rank,
                psa_max_residual_ratio=(
                    self.psa_max_residual_ratio
                ),
            )
            self.task.load_custom_model(upgraded)
            active_names = set(
                upgraded.active_private_parameter_names()
            )
            active_parameters = [
                parameter
                for name, parameter
                in upgraded.named_parameters()
                if name in active_names
            ]
            if not active_parameters:
                raise RuntimeError(
                    "PSA exposes no active private parameters"
                )
            self._spectral_optimizer = torch.optim.Adam(
                active_parameters,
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

    def _validate_psa_config(self) -> None:
        if self.psa_mode not in {"off", "on"}:
            raise ValueError("PSA_MODE must be off or on")
        if self.psa_order < 2:
            raise ValueError("PSA_ORDER must be at least 2")
        if self.psa_rank < 1:
            raise ValueError("PSA_RANK must be positive")
        if self.psa_max_residual_ratio <= 0.0:
            raise ValueError(
                "PSA_MAX_RESIDUAL_RATIO must be positive"
            )
        if self.psa_adapter_kind not in {"spectral", "mlp"}:
            raise ValueError(
                "PSA_ADAPTER_KIND must be spectral or mlp"
            )
        if self.psa_diagnostic_every < 1:
            raise ValueError(
                "PSA_DIAGNOSTIC_EVERY must be positive"
            )
        if self.psa_diagnostic_start < 0:
            raise ValueError(
                "PSA_DIAGNOSTIC_START must be non-negative"
            )
        if not 0.0 <= self.psa_diagnostic_gamma <= 1.0:
            raise ValueError(
                "PSA_DIAGNOSTIC_GAMMA must be in [0,1]"
            )
        if self.psa_diagnostic_max_batches < 0:
            raise ValueError(
                "PSA_DIAGNOSTIC_MAX_BATCHES must be non-negative"
            )

    def _active_psa_names(self) -> Tuple[str, ...]:
        model = self.task.model
        if isinstance(model, GraphSpectralPropagationGIN):
            return model.active_private_parameter_names()
        return tuple(
            name
            for name, _ in model.named_parameters()
            if name.startswith("spectral_readout.")
        )

    def _set_training_scope(
        self,
        spectral_only: bool,
    ) -> None:
        active = set(self._active_psa_names())
        for name, parameter in self.task.model.named_parameters():
            is_private = name in active
            parameter.requires_grad_(
                is_private
                if spectral_only
                else not is_private
            )

    def _spectral_parameter_state(self) -> TensorState:
        active = set(self._active_psa_names())
        return {
            name: parameter.detach().clone()
            for name, parameter
            in self.task.model.named_parameters()
            if name in active
        }

    def _spectral_parameter_count(self) -> int:
        active = set(self._active_psa_names())
        return int(
            sum(
                parameter.numel()
                for name, parameter
                in self.task.model.named_parameters()
                if name in active
            )
        )

    def _should_diagnose(self) -> bool:
        return (
            self.psa_mode == "on"
            and self.psa_diagnostics
            and self._psa_round >= self.psa_diagnostic_start
            and self._psa_round % self.psa_diagnostic_every == 0
        )

    def _diagnostic_loader(self):
        train_loader = self._train_loader()
        probe_loader = self._probe_loader(train_loader)
        _, gate_loader = self._spectral_protocol_loaders(
            train_loader,
            probe_loader,
        )
        return gate_loader

    @staticmethod
    def _flatten_energy(
        row: Dict[str, object],
        key: str,
    ) -> None:
        value = row.pop(key, None)
        if value is None:
            return
        values = (
            value.detach().cpu().tolist()
            if torch.is_tensor(value)
            else list(value)
        )
        for index, item in enumerate(values):
            row[f"{key}_{index}"] = float(item)

    @torch.no_grad()
    def _collect_psa_diagnostics(self) -> None:
        self._psa_diagnostic_rows = []
        if not self._should_diagnose():
            return
        model = self.task.model
        if not isinstance(model, GraphSpectralPropagationGIN):
            return
        loader = self._diagnostic_loader()
        if loader is None:
            return

        selected_gamma = float(
            getattr(self, "_selected_gamma", 0.0)
        )
        diagnostic_gamma = (
            selected_gamma
            if selected_gamma > 0.0
            else min(
                self.gamma_max,
                self.psa_diagnostic_gamma,
            )
        )
        if diagnostic_gamma <= 0.0:
            return

        for batch_index, batch in enumerate(loader):
            if (
                self.psa_diagnostic_max_batches > 0
                and batch_index >= self.psa_diagnostic_max_batches
            ):
                break
            batch = self._batch_to_device(batch)
            rows = model.layer_spectral_diagnostics(
                batch,
                diagnostic_gamma,
            )
            for row in rows:
                resolved = {
                    "round": int(self._psa_round),
                    "client_id": int(self.client_id),
                    "batch_index": int(batch_index),
                    "placement": self.psa_placement,
                    "adapter_kind": model.psa_adapter_kind,
                    "selected_gamma": selected_gamma,
                    "diagnostic_only": int(
                        selected_gamma <= 0.0
                    ),
                    **row,
                }
                for key in (
                    "input_energy",
                    "shared_energy",
                    "adapted_energy",
                ):
                    self._flatten_energy(resolved, key)
                self._psa_diagnostic_rows.append(resolved)

    def execute(self) -> None:
        if self.psa_mode == "off":
            super().execute()
            return
        super().execute()
        server_message = self.message_pool.get(
            "server", {}
        )
        self._psa_round = int(
            server_message.get("round", 0)
        ) + 1
        self._collect_psa_diagnostics()

    def send_message(self) -> None:
        super().send_message()
        if self.psa_mode == "off":
            return
        message = self.message_pool[
            f"client_{self.client_id}"
        ]
        model = self.task.model
        message.update(
            {
                "psa_mode": self.psa_mode,
                "psa_placement": self.psa_placement,
                "psa_adapter_kind": (
                    model.psa_adapter_kind
                    if isinstance(
                        model,
                        GraphSpectralPropagationGIN,
                    )
                    else self.psa_adapter_kind
                ),
                "psa_active_layers": (
                    list(model.psa_layer_indices)
                    if isinstance(
                        model,
                        GraphSpectralPropagationGIN,
                    )
                    else []
                ),
                "psa_readout_enabled": int(
                    bool(
                        getattr(
                            model,
                            "psa_readout_enabled",
                            True,
                        )
                    )
                ),
                "psa_private_parameter_count": int(
                    self._spectral_parameter_count()
                ),
                "psa_diagnostics_enabled": int(
                    self.psa_diagnostics
                ),
                "psa_diagnostic_rows": list(
                    self._psa_diagnostic_rows
                ),
                "psa_deployed_extra_upload_params": 0,
            }
        )


__all__ = ["HyTGSPGINPSAClient"]
