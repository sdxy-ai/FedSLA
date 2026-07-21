from __future__ import annotations

import os
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.utils import clone_state
from openfgl.flcore.hytg_sp_gin_gsp.gsp_utils import (
    graph_structure_statistics,
    instance_spectral_fingerprint,
    parse_float_list,
)
from openfgl.flcore.hytg_sp_gin_gsp.model import (
    GraphSpectralReadoutGINGSP,
    upgrade_model_to_gsp,
)


class HyTGSPGINGSPClient(HyTGSPGINClient):
    """Graph-instance-conditioned spectral personalization client.

    ``off`` is an exact parent branch. ``probe`` follows the parent training
    path and records graph-level spectral fingerprints and gamma preferences.
    ``on`` replaces only the private spectral readout by graph-conditioned
    experts. The shared ``graph_convs.*`` endpoint is unchanged.
    """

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

        self.gsp_mode = str(
            os.environ.get("GSP_MODE", "off")
        ).strip().lower()
        self.gsp_num_experts = int(
            os.environ.get("GSP_NUM_EXPERTS", "3")
        )
        self.gsp_expert_rank = int(
            os.environ.get("GSP_EXPERT_RANK", "1")
        )
        self.gsp_router_hidden = int(
            os.environ.get("GSP_ROUTER_HIDDEN", "16")
        )
        self.gsp_expert_strength = float(
            os.environ.get("GSP_EXPERT_STRENGTH", "0.25")
        )
        self.gsp_temperature = float(
            os.environ.get("GSP_TEMPERATURE", "0.5")
        )
        self.gsp_router_mode = str(
            os.environ.get("GSP_ROUTER_MODE", "spectral")
        ).strip().lower()
        self.gsp_probe_every = int(
            os.environ.get("GSP_PROBE_EVERY", "5")
        )
        self.gsp_probe_warmup = int(
            os.environ.get("GSP_PROBE_WARMUP", "10")
        )
        self.gsp_probe_gamma_max = float(
            os.environ.get("GSP_PROBE_GAMMA_MAX", "0.2")
        )
        self.gsp_probe_gamma_factors = parse_float_list(
            os.environ.get(
                "GSP_PROBE_GAMMA_CANDIDATES",
                "0,0.25,0.5,1.0",
            ),
            include_zero=True,
        )
        self.gsp_log_max_batches = int(
            os.environ.get("GSP_LOG_MAX_BATCHES", "0")
        )
        self.gsp_diagnostic_gamma = float(
            os.environ.get("GSP_DIAGNOSTIC_GAMMA", "0.2")
        )
        self.gsp_diagnostics = self._env_bool(
            "GSP_DIAGNOSTICS",
            default=(self.gsp_mode == "probe"),
        )
        self._validate_gsp_config()

        # Only the formal branch replaces the model. Probe and off therefore
        # preserve the parent computation and RNG trajectory.
        if self.gsp_mode == "on" and self.spectral_enabled:
            upgraded = upgrade_model_to_gsp(
                self.task.model,
                num_experts=self.gsp_num_experts,
                expert_rank=self.gsp_expert_rank,
                router_hidden_dim=self.gsp_router_hidden,
                expert_strength=self.gsp_expert_strength,
                router_temperature=self.gsp_temperature,
                router_mode=self.gsp_router_mode,
            )
            self.task.load_custom_model(upgraded)
            spectral_parameters = [
                parameter
                for name, parameter
                in self.task.model.named_parameters()
                if name.startswith(self.SPECTRAL_PREFIX)
            ]
            self._spectral_optimizer = torch.optim.Adam(
                spectral_parameters,
                lr=self.spectral_lr,
                weight_decay=self.spectral_weight_decay,
            )
            self.shared_parameter_names = tuple(
                name
                for name, _ in self.task.model.named_parameters()
                if name.startswith(self.SHARED_PREFIX)
            )
            self.private_parameter_names = tuple(
                name
                for name, _ in self.task.model.named_parameters()
                if name not in self.shared_parameter_names
            )
            self._received_shared_state = self._shared_state()
            self._trained_shared_state = clone_state(
                self._received_shared_state
            )

        self._gsp_round = 0
        self._gsp_probe_rows: List[Dict[str, object]] = []
        self._gsp_route_rows: List[Dict[str, object]] = []
        self._gsp_summary: Dict[str, object] = {}

    @staticmethod
    def _env_bool(name: str, *, default: bool) -> bool:
        raw = os.environ.get(name)
        if raw is None:
            return bool(default)
        value = str(raw).strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return True
        if value in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"{name} must be boolean")

    def _validate_gsp_config(self) -> None:
        if self.gsp_mode not in {"off", "probe", "on"}:
            raise ValueError("GSP_MODE must be off, probe, or on")
        if self.gsp_num_experts < 1:
            raise ValueError("GSP_NUM_EXPERTS must be positive")
        if self.gsp_expert_rank < 1:
            raise ValueError("GSP_EXPERT_RANK must be positive")
        if self.gsp_router_hidden < 1:
            raise ValueError("GSP_ROUTER_HIDDEN must be positive")
        if self.gsp_expert_strength < 0.0:
            raise ValueError(
                "GSP_EXPERT_STRENGTH must be non-negative"
            )
        if self.gsp_temperature <= 0.0:
            raise ValueError("GSP_TEMPERATURE must be positive")
        if self.gsp_router_mode not in {
            "spectral",
            "structure",
            "uniform",
        }:
            raise ValueError(
                "GSP_ROUTER_MODE must be spectral, structure, or uniform"
            )
        if self.gsp_probe_every < 1:
            raise ValueError("GSP_PROBE_EVERY must be positive")
        if self.gsp_probe_warmup < 0:
            raise ValueError(
                "GSP_PROBE_WARMUP must be non-negative"
            )
        if not 0.0 <= self.gsp_probe_gamma_max <= 1.0:
            raise ValueError(
                "GSP_PROBE_GAMMA_MAX must be in [0,1]"
            )
        if self.gsp_log_max_batches < 0:
            raise ValueError(
                "GSP_LOG_MAX_BATCHES must be non-negative"
            )
        if not 0.0 <= self.gsp_diagnostic_gamma <= 1.0:
            raise ValueError(
                "GSP_DIAGNOSTIC_GAMMA must be in [0,1]"
            )

    def _gsp_should_log(self) -> bool:
        return (
            self._gsp_round >= self.gsp_probe_warmup
            and self._gsp_round % self.gsp_probe_every == 0
        )

    def _gsp_gate_loader(self):
        train_loader = self._train_loader()
        probe_loader = self._probe_loader(train_loader)
        if not self.spectral_enabled:
            return probe_loader
        _, gate_loader = self._spectral_protocol_loaders(
            train_loader,
            probe_loader,
        )
        return gate_loader

    def _gsp_max_batches(self) -> int:
        if self.gsp_log_max_batches > 0:
            return self.gsp_log_max_batches
        if getattr(self, "gate_eval_source", "") == "calibration":
            return int(getattr(self, "calibration_max_batches", 0))
        return int(self.spectral_val_max_batches)

    @staticmethod
    def _fingerprint_from_batch(
        model,
        batch,
    ) -> torch.Tensor:
        node_embedding = model.encode_nodes(batch)
        base_embedding = global_add_pool(
            node_embedding,
            batch.batch,
        )
        basis = model.spectral_basis.graph_basis(
            node_embedding,
            batch.edge_index,
            batch.batch,
        )
        graph_size, mean_degree = graph_structure_statistics(
            batch.batch,
            batch.edge_index,
        )
        return instance_spectral_fingerprint(
            base_embedding,
            basis[1:],
            graph_size=graph_size,
            mean_degree=mean_degree,
        )

    @torch.no_grad()
    def _collect_probe_rows(self, loader) -> None:
        self._gsp_probe_rows = []
        if (
            self.gsp_mode != "probe"
            or not self.spectral_enabled
            or not self._gsp_should_log()
            or loader is None
        ):
            return

        model = self.task.model
        previous_training = bool(model.training)
        previous_gate = float(model.spectral_gate())
        model.eval()
        graph_offset = 0

        try:
            for batch in self._limited_batches(
                loader,
                self._gsp_max_batches(),
            ):
                batch = self._batch_to_device(batch)
                labels = batch.y.reshape(-1).long()
                fingerprint = self._fingerprint_from_batch(
                    model,
                    batch,
                ).detach().cpu()

                candidate_outputs = {}
                for factor in self.gsp_probe_gamma_factors:
                    gamma = min(
                        1.0,
                        max(
                            0.0,
                            float(factor)
                            * self.gsp_probe_gamma_max,
                        ),
                    )
                    model.set_spectral_gate(gamma)
                    _, logits = model(batch)
                    losses = F.cross_entropy(
                        logits,
                        labels,
                        reduction="none",
                    )
                    predictions = torch.argmax(logits, dim=-1)
                    candidate_outputs[float(factor)] = (
                        gamma,
                        losses.detach().cpu(),
                        predictions.detach().cpu(),
                    )

                for local_index in range(int(labels.numel())):
                    fp = fingerprint[local_index].tolist()
                    for factor, (
                        gamma,
                        losses,
                        predictions,
                    ) in candidate_outputs.items():
                        self._gsp_probe_rows.append(
                            {
                                "round": int(self._gsp_round),
                                "client_id": int(self.client_id),
                                "graph_index": int(
                                    graph_offset + local_index
                                ),
                                "label": int(
                                    labels[local_index].item()
                                ),
                                "gamma_factor": float(factor),
                                "gamma": float(gamma),
                                "loss": float(
                                    losses[local_index].item()
                                ),
                                "prediction": int(
                                    predictions[local_index].item()
                                ),
                                "fingerprint": fp,
                            }
                        )
                graph_offset += int(labels.numel())
        finally:
            model.set_spectral_gate(previous_gate)
            model.train(previous_training)

    @torch.no_grad()
    def _collect_route_rows(self, loader) -> None:
        self._gsp_route_rows = []
        self._gsp_summary = {}
        if (
            self.gsp_mode != "on"
            or not isinstance(
                self.task.model,
                GraphSpectralReadoutGINGSP,
            )
            or not self._gsp_should_log()
            or loader is None
        ):
            return

        model = self.task.model
        previous_training = bool(model.training)
        previous_gate = float(model.spectral_gate())
        diagnostic_gamma = (
            previous_gate
            if previous_gate > 0.0
            else min(
                self.gamma_max,
                self.gsp_diagnostic_gamma,
            )
        )
        if diagnostic_gamma <= 0.0:
            return

        model.eval()
        graph_offset = 0
        entropy_values: List[float] = []
        delta_values: List[float] = []
        gain_values: List[float] = []
        usage = torch.zeros(
            self.gsp_num_experts,
            dtype=torch.float64,
        )

        try:
            model.set_spectral_gate(diagnostic_gamma)
            for batch in self._limited_batches(
                loader,
                self._gsp_max_batches(),
            ):
                batch = self._batch_to_device(batch)
                labels = batch.y.reshape(-1).long()

                model.set_gsp_instance_enabled(False)
                _, client_logits = model(batch)
                client_losses = F.cross_entropy(
                    client_logits,
                    labels,
                    reduction="none",
                )

                model.set_gsp_instance_enabled(True)
                _, gsp_logits = model(batch)
                gsp_losses = F.cross_entropy(
                    gsp_logits,
                    labels,
                    reduction="none",
                )
                details = model.gsp_last_details()
                weights = details["routing_weights"]
                fingerprint = details["fingerprint"]
                entropy = details["routing_entropy"]
                delta_norm = details["response_delta_norm"]

                usage += weights.double().sum(dim=0)
                entropy_values.extend(entropy.tolist())
                delta_values.extend(delta_norm.tolist())
                gains = (
                    client_losses.detach().cpu()
                    - gsp_losses.detach().cpu()
                )
                gain_values.extend(gains.tolist())

                predictions = torch.argmax(
                    gsp_logits,
                    dim=-1,
                ).detach().cpu()
                for local_index in range(int(labels.numel())):
                    self._gsp_route_rows.append(
                        {
                            "round": int(self._gsp_round),
                            "client_id": int(self.client_id),
                            "graph_index": int(
                                graph_offset + local_index
                            ),
                            "label": int(
                                labels[local_index].item()
                            ),
                            "prediction": int(
                                predictions[local_index].item()
                            ),
                            "selected_gamma": float(previous_gate),
                            "diagnostic_gamma": float(
                                diagnostic_gamma
                            ),
                            "diagnostic_only": int(
                                previous_gate <= 0.0
                            ),
                            "client_only_loss": float(
                                client_losses[local_index].item()
                            ),
                            "gsp_loss": float(
                                gsp_losses[local_index].item()
                            ),
                            "gsp_gain": float(
                                gains[local_index].item()
                            ),
                            "routing_entropy": float(
                                entropy[local_index].item()
                            ),
                            "response_delta_norm": float(
                                delta_norm[local_index].item()
                            ),
                            "fingerprint": (
                                fingerprint[local_index].tolist()
                            ),
                            "routing_weights": (
                                weights[local_index].tolist()
                            ),
                        }
                    )
                graph_offset += int(labels.numel())
        finally:
            model.set_gsp_instance_enabled(True)
            model.set_spectral_gate(previous_gate)
            model.train(previous_training)

        usage_total = float(usage.sum().item())
        normalized_usage = (
            (usage / usage_total).tolist()
            if usage_total > 0.0
            else [0.0] * self.gsp_num_experts
        )
        self._gsp_summary = {
            "round": int(self._gsp_round),
            "client_id": int(self.client_id),
            "router_mode": self.gsp_router_mode,
            "num_experts": int(self.gsp_num_experts),
            "expert_rank": int(self.gsp_expert_rank),
            "graph_count": int(graph_offset),
            "route_entropy_mean": float(
                sum(entropy_values)
                / max(1, len(entropy_values))
            ),
            "response_delta_norm_mean": float(
                sum(delta_values)
                / max(1, len(delta_values))
            ),
            "gsp_gain_mean": float(
                sum(gain_values)
                / max(1, len(gain_values))
            ),
            "expert_usage": normalized_usage,
        }

    def execute(self) -> None:
        if self.gsp_mode == "off":
            super().execute()
            return

        # Prevent stale diagnostics from being re-sent on non-probe rounds.
        self._gsp_probe_rows = []
        self._gsp_route_rows = []
        self._gsp_summary = {}
        super().execute()
        server_message = self.message_pool.get("server", {})
        self._gsp_round = int(server_message.get("round", 0)) + 1
        if not self.gsp_diagnostics or not self._gsp_should_log():
            return
        loader = self._gsp_gate_loader()
        self._collect_probe_rows(loader)
        self._collect_route_rows(loader)

    def send_message(self) -> None:
        super().send_message()
        if self.gsp_mode == "off":
            return

        message = self.message_pool[f"client_{self.client_id}"]
        message.update(
            {
                "gsp_mode": self.gsp_mode,
                "gsp_router_mode": self.gsp_router_mode,
                "gsp_diagnostics": int(self.gsp_diagnostics),
                # Private GSP parameters and fingerprints are not part of the
                # deployed federated message. Experimental telemetry is sent
                # only when GSP_DIAGNOSTICS=1.
                "gsp_deployed_extra_upload_params": 0,
            }
        )
        if self.gsp_diagnostics:
            message.update(
                {
                    "gsp_probe_rows": list(self._gsp_probe_rows),
                    "gsp_route_rows": list(self._gsp_route_rows),
                    "gsp_summary": dict(self._gsp_summary),
                    "gsp_diagnostic_only": 1,
                }
            )


__all__ = ["HyTGSPGINGSPClient"]
