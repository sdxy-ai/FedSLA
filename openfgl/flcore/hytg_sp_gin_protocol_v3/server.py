from __future__ import annotations

import json
import os
from pathlib import Path
from typing import (
    Dict,
    List,
    Sequence,
    Tuple,
)

import numpy as np
import torch

from openfgl.flcore.base import BaseServer
from openfgl.flcore.gcfl_plus.models import (
    CrossDomainGIN,
)
from openfgl.flcore.hytg_sp_gin.utils import (
    TensorState,
    clone_state,
    normalized_weights,
    weighted_average_states,
)


class HyTGSPGINServer(BaseServer):
    """Single-global-backbone server for v2.1 independent-calibration readout."""

    def __init__(
        self,
        args,
        global_data,
        data_dir,
        message_pool,
        device,
    ):
        self.args = args
        self.global_data = global_data
        self.data_dir = data_dir
        self.message_pool = message_pool
        self.device = device
        self.personalized = True
        self.task = None

        self.num_clients = int(
            args.num_clients
        )
        self.round = 0

        bootstrap_model = CrossDomainGIN(
            nhid=int(self.args.hid_dim),
            nlayer=int(self.args.num_layers),
        ).to(self.device)

        self.global_state: TensorState = {
            name: parameter.detach().clone()
            for name, parameter
            in bootstrap_model.named_parameters()
        }

        if not self.global_state:
            raise RuntimeError(
                "CrossDomainGIN produced an empty "
                "shared state"
            )
        if not all(
            name.startswith("graph_convs.")
            for name in self.global_state
        ):
            raise RuntimeError(
                "Server shared state contains "
                "non-graph-convolution keys"
            )

        self.shared_parameter_names = tuple(
            self.global_state.keys()
        )
        self.cluster_indices = [
            list(range(self.num_clients))
        ]

        self.agg_weight = str(
            getattr(
                args,
                "agg_weight",
                "sample",
            )
        ).strip().lower()
        self.sp_k = int(
            getattr(args, "sp_k", 7)
        )

        self.gamma_max = float(
            os.environ.get(
                "SPECTRAL_GAMMA_MAX",
                getattr(
                    args,
                    "spectral_gamma_max",
                    0.2,
                ),
            )
        )
        self.gate_eval_source = str(
            os.environ.get(
                "SPECTRAL_GATE_EVAL_SOURCE",
                getattr(
                    args,
                    "spectral_gate_eval_source",
                    "calibration",
                ),
            )
        ).strip().lower()
        self.calibration_ratio = float(
            os.environ.get(
                "SPECTRAL_CALIBRATION_RATIO",
                getattr(
                    args,
                    "spectral_calibration_ratio",
                    0.2,
                ),
            )
        )

        self.gate_tau = float(
            os.environ.get(
                "SPECTRAL_GATE_TAU",
                getattr(
                    args,
                    "spectral_gate_tau",
                    1.0,
                ),
            )
        )
        self.gate_eps = float(
            os.environ.get(
                "SPECTRAL_GATE_EPS",
                getattr(
                    args,
                    "spectral_gate_eps",
                    1e-12,
                ),
            )
        )
        self.gate_start_round = int(
            os.environ.get(
                "SPECTRAL_GATE_START_ROUND",
                getattr(
                    args,
                    "spectral_gate_start_round",
                    1,
                ),
            )
        )
        self.gate_min_scale = float(
            os.environ.get(
                "SPECTRAL_GATE_MIN_SCALE",
                getattr(
                    args,
                    "spectral_gate_min_scale",
                    1e-8,
                ),
            )
        )

        self._validate_config()

        self.spectral_gamma_cap_by_client: Dict[
            int, float
        ] = {
            client_id: 0.0
            for client_id in range(
                self.num_clients
            )
        }
        self.spectral_distance_by_client: Dict[
            int, float
        ] = {
            client_id: 0.0
            for client_id in range(
                self.num_clients
            )
        }
        self.spectral_normalized_drift_by_client: Dict[
            int, float
        ] = {
            client_id: 0.0
            for client_id in range(
                self.num_clients
            )
        }

        self.spectral_gate_scale = 0.0
        self.spectral_center = torch.zeros(
            self.sp_k,
            dtype=torch.float32,
        )

        self.hytg_summary = (
            self._empty_summary()
        )
        self._result_dir = (
            self._build_result_dir()
        )

    def _validate_config(self) -> None:
        if self.num_clients < 1:
            raise ValueError(
                "num_clients must be positive"
            )
        if self.agg_weight not in {
            "sample",
            "uniform",
        }:
            raise ValueError(
                "agg_weight must be sample "
                "or uniform"
            )
        if self.sp_k < 2:
            raise ValueError(
                "sp_k must be at least 2"
            )
        if not 0.0 <= self.gamma_max <= 1.0:
            raise ValueError(
                "SPECTRAL_GAMMA_MAX "
                "must be in [0,1]"
            )
        if self.gate_eval_source not in {
            "calibration",
            "official_val",
        }:
            raise ValueError(
                "SPECTRAL_GATE_EVAL_SOURCE must be "
                "'calibration' or 'official_val'"
            )
        if not 0.0 < self.calibration_ratio < 1.0:
            raise ValueError(
                "SPECTRAL_CALIBRATION_RATIO must be in (0,1)"
            )
        if self.gate_tau <= 0.0:
            raise ValueError(
                "SPECTRAL_GATE_TAU "
                "must be positive"
            )
        if self.gate_eps <= 0.0:
            raise ValueError(
                "SPECTRAL_GATE_EPS "
                "must be positive"
            )
        if self.gate_start_round < 0:
            raise ValueError(
                "SPECTRAL_GATE_START_ROUND "
                "must be non-negative"
            )
        if self.gate_min_scale < 0.0:
            raise ValueError(
                "SPECTRAL_GATE_MIN_SCALE "
                "must be non-negative"
            )

    def _build_result_dir(self) -> Path:
        root = Path(
            getattr(
                self.args,
                "result_root",
                "./results",
            )
        )
        name = str(
            getattr(
                self.args,
                "exp_name",
                "hytg_sp_gin",
            )
        )
        seed = getattr(
            self.args,
            "seed",
            None,
        )

        if seed is not None:
            suffix = f"_seed_{seed}"

            if not name.endswith(suffix):
                name = f"{name}{suffix}"

        return root / name

    def _empty_summary(
        self,
    ) -> Dict[str, float]:
        return {
            "hytg_cluster_count": 1.0,
            "hytg_split_events": 0.0,
            "hytg_mean_cluster_size": float(
                self.num_clients
            ),
            "hytg_min_cluster_size": float(
                self.num_clients
            ),
            "hytg_max_cluster_size": float(
                self.num_clients
            ),
            "hytg_signature_dim": float(
                self.sp_k
            ),
            "hytg_signature_norm_mean": 0.0,
            "hytg_signature_norm_max": 0.0,
            "hytg_update_norm_mean": 0.0,
            "hytg_update_norm_max": 0.0,
            "spectral_gamma_applied_mean": 0.0,
            "spectral_gamma_applied_max": 0.0,
            "spectral_gamma_cap_mean": 0.0,
            "spectral_gamma_cap_max": 0.0,
            "spectral_acceptance_rate": 0.0,
            "spectral_val_macro_f1_gain_mean": 0.0,
            "spectral_val_macro_f1_gain_min": 0.0,
            "spectral_val_loss_gain_mean": 0.0,
            "spectral_val_loss_gain_min": 0.0,
            "spectral_f1_gain_ema_mean": 0.0,
            "spectral_loss_gain_ema_mean": 0.0,
            "spectral_parameter_count_mean": 0.0,
            "spectral_parameter_norm_mean": 0.0,
            "spectral_response_norm_mean": 0.0,
            "spectral_distance_mean": 0.0,
            "spectral_distance_max": 0.0,
            "spectral_gate_scale": 0.0,
            "sp_entropy_before_mean": 0.0,
            "sp_entropy_after_mean": 0.0,
            "sp_entropy_delta_mean": 0.0,
            # Compatibility aliases.
            "adapter_gate_applied_mean": 0.0,
            "adapter_gate_applied_max": 0.0,
            "adapter_candidate_gate_mean": 0.0,
            "adapter_acceptance_rate": 0.0,
            "adapter_val_relative_gain_mean": 0.0,
            "adapter_val_relative_gain_min": 0.0,
            "adapter_parameter_count_mean": 0.0,
            "adapter_parameter_norm_mean": 0.0,
            "adapter_params_avg": 0.0,
            "adapter_params_total": 0.0,
        }

    def send_message(self) -> None:
        sampled = [
            int(value)
            for value in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]

        mapping = {
            client_id: clone_state(
                self.global_state
            )
            for client_id in sampled
        }

        state_count = int(
            sum(
                value.numel()
                for state in mapping.values()
                for value in state.values()
            )
        )

        self.message_pool["server"] = {
            "round": int(self.round),
            "global_state": clone_state(
                self.global_state
            ),
            "global_state_by_client": mapping,
            "cluster_indices": [
                list(range(self.num_clients))
            ],
            "hytg_summary": dict(
                self.hytg_summary
            ),
            "supa_summary": dict(
                self.hytg_summary
            ),
            "backbone": "gin",
            "probe": (
                "parameter_free_chebyshev"
            ),
            "shared_scope": (
                "graph_convs_only"
            ),
            "personalization_scope": (
                "decoupled_private_graph_multiscale_"
                "lowrank_spectral_readout_v21_calibration"
            ),
            "aggregation_mode": (
                "single_global_backbone_"
                "private_graph_spectral_readout_v21_calibration"
            ),
            "spectral_gamma_cap_by_client": {
                int(key): float(value)
                for key, value in (
                    self
                    .spectral_gamma_cap_by_client
                    .items()
                )
            },
            "spectral_distance_by_client": {
                int(key): float(value)
                for key, value in (
                    self
                    .spectral_distance_by_client
                    .items()
                )
            },
            "spectral_normalized_drift_by_client": {
                int(key): float(value)
                for key, value in (
                    self
                    .spectral_normalized_drift_by_client
                    .items()
                )
            },
            "spectral_gate_scale": float(
                self.spectral_gate_scale
            ),
            "spectral_gamma_max": float(
                self.gamma_max
            ),
            "spectral_gate_eval_source": str(
                self.gate_eval_source
            ),
            "spectral_calibration_ratio": float(
                self.calibration_ratio
            ),
            "spectral_gate_tau": float(
                self.gate_tau
            ),
            "spectral_center": (
                self.spectral_center
                .detach()
                .clone()
            ),
            "shared_parameter_names": list(
                self.shared_parameter_names
            ),
            "num_download_params": int(
                state_count
                + len(sampled) * 3
                + self.sp_k
            ),
        }

    def _collect_messages(
        self,
    ) -> Tuple[List[int], Dict[int, dict]]:
        sampled = [
            int(value)
            for value in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]

        if set(sampled) != set(
            range(self.num_clients)
        ):
            raise RuntimeError(
                "HyTG-SP-GIN v2.0 requires "
                "full client participation"
            )

        messages: Dict[int, dict] = {}
        expected_keys = set(
            self.shared_parameter_names
        )

        for client_id in sampled:
            message = self.message_pool.get(
                f"client_{client_id}",
                {},
            )
            state = message.get(
                "global_state",
                {},
            )
            signature = torch.as_tensor(
                message.get(
                    "hytg_signature"
                ),
                dtype=torch.float32,
            ).reshape(-1)
            sample_count = int(
                message.get(
                    "num_samples",
                    0,
                )
            )

            if not state:
                raise RuntimeError(
                    "Missing trained shared state "
                    f"from client {client_id}"
                )
            if set(state) != expected_keys:
                raise RuntimeError(
                    "Client shared-state keys "
                    "differ from server keys for "
                    f"client {client_id}"
                )
            if signature.numel() != self.sp_k:
                raise RuntimeError(
                    "Unexpected spectral signature "
                    "dimension from client "
                    f"{client_id}: "
                    f"{signature.numel()}"
                )
            if not torch.isfinite(
                signature
            ).all():
                raise RuntimeError(
                    "Non-finite spectral signature "
                    f"from client {client_id}"
                )
            if sample_count <= 0:
                raise RuntimeError(
                    "Invalid sample count from "
                    f"client {client_id}"
                )

            client_gate_source = str(
                message.get(
                    "spectral_gate_eval_source",
                    self.gate_eval_source,
                )
            ).strip().lower()

            if (
                client_gate_source
                != self.gate_eval_source
            ):
                raise RuntimeError(
                    "Client/server gate protocol mismatch "
                    f"for client {client_id}: "
                    f"client={client_gate_source}, "
                    f"server={self.gate_eval_source}"
                )

            messages[client_id] = message

        return sampled, messages

    def _compute_next_caps(
        self,
        sampled: Sequence[int],
        messages: Dict[int, dict],
    ) -> Tuple[
        torch.Tensor,
        Dict[int, float],
        Dict[int, float],
        Dict[int, float],
        float,
    ]:
        signatures = [
            torch.as_tensor(
                messages[client_id][
                    "hytg_signature"
                ],
                dtype=torch.float32,
            ).detach().cpu().reshape(-1)
            for client_id in sampled
        ]
        counts = [
            int(
                messages[client_id][
                    "num_samples"
                ]
            )
            for client_id in sampled
        ]
        weights = normalized_weights(
            counts,
            self.agg_weight,
        )

        center = torch.zeros_like(
            signatures[0]
        )

        for weight, signature in zip(
            weights,
            signatures,
        ):
            center.add_(
                signature,
                alpha=float(weight),
            )

        distances = {
            int(client_id): float(
                torch.linalg.vector_norm(
                    signature - center
                ).item()
            )
            for client_id, signature
            in zip(sampled, signatures)
        }

        scale = float(
            np.sqrt(
                sum(
                    float(weight)
                    * distances[int(client_id)]
                    ** 2
                    for weight, client_id
                    in zip(weights, sampled)
                )
            )
        )

        next_round = int(self.round) + 1
        enabled = bool(
            next_round >= self.gate_start_round
            and scale >= self.gate_min_scale
            and self.gamma_max > 0.0
        )

        normalized: Dict[int, float] = {}
        caps: Dict[int, float] = {}

        for client_id in sampled:
            distance = distances[
                int(client_id)
            ]

            if not enabled:
                normalized_value = 0.0
                cap = 0.0
            else:
                normalized_value = float(
                    distance
                    / (
                        scale
                        + self.gate_eps
                    )
                )
                cap_fraction = float(
                    min(
                        1.0,
                        max(
                            0.0,
                            normalized_value
                            / self.gate_tau,
                        ),
                    )
                )
                cap = float(
                    self.gamma_max
                    * cap_fraction
                )

            normalized[
                int(client_id)
            ] = normalized_value
            caps[int(client_id)] = cap

        return (
            center,
            caps,
            distances,
            normalized,
            scale,
        )

    def _write_snapshot(
        self,
        sampled: Sequence[int],
        messages: Dict[int, dict],
    ) -> None:
        self._result_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        record = {
            "round": int(self.round),
            "cluster_indices": [
                list(range(self.num_clients))
            ],
            "split_events": [],
            "rejected_splits": [],
            "aggregation_mode": (
                "single_global_backbone_"
                "private_graph_spectral_readout_v21_calibration"
            ),
            "spectral_center": (
                self.spectral_center.tolist()
            ),
            "spectral_gate_scale": float(
                self.spectral_gate_scale
            ),
            "spectral_gate_eval_source": str(
                self.gate_eval_source
            ),
            "spectral_calibration_ratio": float(
                self.calibration_ratio
            ),
            "spectral_readouts": [
                {
                    "client_id": int(
                        client_id
                    ),
                    "gamma_cap": float(
                        messages[client_id].get(
                            "spectral_gamma_cap",
                            0.0,
                        )
                    ),
                    "selected_gamma": float(
                        messages[client_id].get(
                            "spectral_selected_gamma",
                            0.0,
                        )
                    ),
                    "accepted": int(
                        messages[client_id].get(
                            "spectral_accepted",
                            0,
                        )
                    ),
                    "accept_reason": str(
                        messages[client_id].get(
                            "spectral_accept_reason",
                            "",
                        )
                    ),
                    "gate_eval_source": str(
                        messages[client_id].get(
                            "spectral_gate_eval_source",
                            self.gate_eval_source,
                        )
                    ),
                    "eval_split": str(
                        messages[client_id].get(
                            "spectral_eval_split",
                            "",
                        )
                    ),
                    "calibration_ratio": float(
                        messages[client_id].get(
                            "spectral_calibration_ratio",
                            self.calibration_ratio,
                        )
                    ),
                    "calibration_seed": int(
                        messages[client_id].get(
                            "spectral_calibration_seed",
                            0,
                        )
                    ),
                    "calibration_split_digest": str(
                        messages[client_id].get(
                            "spectral_calibration_split_digest",
                            "",
                        )
                    ),
                    "spectral_train_graph_count": int(
                        messages[client_id].get(
                            "spectral_train_graph_count",
                            0,
                        )
                    ),
                    "calibration_graph_count": int(
                        messages[client_id].get(
                            "spectral_calibration_graph_count",
                            0,
                        )
                    ),
                    "spectral_train_label_hist": dict(
                        messages[client_id].get(
                            "spectral_train_label_hist",
                            {},
                        )
                    ),
                    "calibration_label_hist": dict(
                        messages[client_id].get(
                            "spectral_calibration_label_hist",
                            {},
                        )
                    ),
                    "calibration_base_loss": float(
                        messages[client_id].get(
                            "spectral_calibration_base_loss",
                            messages[client_id].get(
                                "spectral_val_base_loss",
                                0.0,
                            ),
                        )
                    ),
                    "calibration_best_loss": float(
                        messages[client_id].get(
                            "spectral_calibration_best_loss",
                            messages[client_id].get(
                                "spectral_val_best_loss",
                                0.0,
                            ),
                        )
                    ),
                    "calibration_loss_relative_gain": float(
                        messages[client_id].get(
                            "spectral_calibration_loss_relative_gain",
                            messages[client_id].get(
                                "spectral_val_loss_relative_gain",
                                0.0,
                            ),
                        )
                    ),
                    "calibration_base_macro_f1": float(
                        messages[client_id].get(
                            "spectral_calibration_base_macro_f1",
                            messages[client_id].get(
                                "spectral_val_base_macro_f1",
                                0.0,
                            ),
                        )
                    ),
                    "calibration_best_macro_f1": float(
                        messages[client_id].get(
                            "spectral_calibration_best_macro_f1",
                            messages[client_id].get(
                                "spectral_val_best_macro_f1",
                                0.0,
                            ),
                        )
                    ),
                    "calibration_macro_f1_gain": float(
                        messages[client_id].get(
                            "spectral_calibration_macro_f1_gain",
                            messages[client_id].get(
                                "spectral_val_macro_f1_gain",
                                0.0,
                            ),
                        )
                    ),
                    "val_base_loss": float(
                        messages[client_id].get(
                            "spectral_val_base_loss",
                            0.0,
                        )
                    ),
                    "val_best_loss": float(
                        messages[client_id].get(
                            "spectral_val_best_loss",
                            0.0,
                        )
                    ),
                    "val_loss_relative_gain": float(
                        messages[client_id].get(
                            "spectral_val_loss_relative_gain",
                            0.0,
                        )
                    ),
                    "val_base_macro_f1": float(
                        messages[client_id].get(
                            "spectral_val_base_macro_f1",
                            0.0,
                        )
                    ),
                    "val_best_macro_f1": float(
                        messages[client_id].get(
                            "spectral_val_best_macro_f1",
                            0.0,
                        )
                    ),
                    "val_macro_f1_gain": float(
                        messages[client_id].get(
                            "spectral_val_macro_f1_gain",
                            0.0,
                        )
                    ),
                    "f1_gain_ema": float(
                        messages[client_id].get(
                            "spectral_f1_gain_ema",
                            0.0,
                        )
                    ),
                    "loss_gain_ema": float(
                        messages[client_id].get(
                            "spectral_loss_gain_ema",
                            0.0,
                        )
                    ),
                    "train_loss_mean": float(
                        messages[client_id].get(
                            "spectral_train_loss_mean",
                            0.0,
                        )
                    ),
                    "train_batches": int(
                        messages[client_id].get(
                            "spectral_train_batches",
                            0,
                        )
                    ),
                    "next_gamma_cap": float(
                        self
                        .spectral_gamma_cap_by_client[
                            client_id
                        ]
                    ),
                    "spectral_distance": float(
                        self
                        .spectral_distance_by_client[
                            client_id
                        ]
                    ),
                    "normalized_drift": float(
                        self
                        .spectral_normalized_drift_by_client[
                            client_id
                        ]
                    ),
                    "parameter_count": int(
                        messages[client_id].get(
                            "spectral_parameter_count",
                            0,
                        )
                    ),
                    "parameter_norm": float(
                        messages[client_id].get(
                            "spectral_parameter_norm",
                            0.0,
                        )
                    ),
                    "response_norm": float(
                        messages[client_id].get(
                            "spectral_response_norm",
                            0.0,
                        )
                    ),
                    "order_response_norms": list(
                        messages[client_id].get(
                            "spectral_order_response_norms",
                            [],
                        )
                    ),
                    "candidate_metrics": list(
                        messages[client_id].get(
                            "spectral_candidate_metrics",
                            [],
                        )
                    ),
                }
                for client_id in sampled
            ],
            "adapter_gates": [
                {
                    "client_id": int(
                        client_id
                    ),
                    "applied_gate": float(
                        messages[client_id].get(
                            "spectral_selected_gamma",
                            0.0,
                        )
                    ),
                    "candidate_gate": float(
                        messages[client_id].get(
                            "spectral_gamma_cap",
                            0.0,
                        )
                    ),
                    "accepted": int(
                        messages[client_id].get(
                            "spectral_accepted",
                            0,
                        )
                    ),
                    "val_relative_gain": float(
                        messages[client_id].get(
                            "spectral_val_loss_relative_gain",
                            0.0,
                        )
                    ),
                    "val_macro_f1_gain": float(
                        messages[client_id].get(
                            "spectral_val_macro_f1_gain",
                            0.0,
                        )
                    ),
                    "next_gate": float(
                        self
                        .spectral_gamma_cap_by_client[
                            client_id
                        ]
                    ),
                    "normalized_drift": float(
                        self
                        .spectral_normalized_drift_by_client[
                            client_id
                        ]
                    ),
                    "adapter_parameter_count": int(
                        messages[client_id].get(
                            "spectral_parameter_count",
                            0,
                        )
                    ),
                    "adapter_parameter_norm": float(
                        messages[client_id].get(
                            "spectral_parameter_norm",
                            0.0,
                        )
                    ),
                }
                for client_id in sampled
            ],
            "summary": dict(
                self.hytg_summary
            ),
        }

        path = (
            self._result_dir
            / "hytg_clusters.jsonl"
        )

        with path.open(
            "a",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    def execute(self) -> None:
        sampled, messages = (
            self._collect_messages()
        )

        states = [
            messages[client_id][
                "global_state"
            ]
            for client_id in sampled
        ]
        counts = [
            int(
                messages[client_id][
                    "num_samples"
                ]
            )
            for client_id in sampled
        ]

        aggregation_control = str(
            os.environ.get(
                "HYTG_PROTOCOL_V3_AGG",
                "endpoint",
            )
        ).strip().lower()

        if aggregation_control not in {
            "endpoint",
            "delta",
        }:
            raise ValueError(
                "HYTG_PROTOCOL_V3_AGG must "
                "be 'endpoint' or 'delta', got "
                f"{aggregation_control!r}"
            )

        if aggregation_control == "endpoint":
            self.global_state = (
                weighted_average_states(
                    states,
                    counts,
                    mode=self.agg_weight,
                )
            )
        else:
            base_states = [
                messages[client_id][
                    "shared_base_state"
                ]
                for client_id in sampled
            ]

            if self.agg_weight == "sample":
                total_size = float(sum(counts))
                if total_size <= 0.0:
                    raise RuntimeError(
                        "Non-positive sample total"
                    )
                scalar_weights = [
                    float(count)
                    for count in counts
                ]
                divisor = total_size
            elif self.agg_weight in {
                "uniform",
                "equal",
            }:
                scalar_weights = [
                    1.0
                    for _ in sampled
                ]
                divisor = float(len(sampled))
            else:
                raise ValueError(
                    "Unsupported agg_weight for "
                    "delta control: "
                    f"{self.agg_weight!r}"
                )

            next_state: TensorState = {}

            for name in self.global_state:
                weighted_deltas = [
                    torch.mul(
                        (
                            state[name].detach()
                            - base_state[
                                name
                            ].detach()
                        ),
                        scalar_weight,
                    )
                    for (
                        state,
                        base_state,
                        scalar_weight,
                    ) in zip(
                        states,
                        base_states,
                        scalar_weights,
                    )
                ]

                mean_delta = torch.div(
                    torch.sum(
                        torch.stack(
                            weighted_deltas
                        ),
                        dim=0,
                    ),
                    divisor,
                ).clone()

                value = (
                    self.global_state[
                        name
                    ]
                    .detach()
                    .clone()
                )
                value.data += mean_delta
                next_state[name] = value

            self.global_state = next_state

        (
            self.spectral_center,
            self.spectral_gamma_cap_by_client,
            self.spectral_distance_by_client,
            self.spectral_normalized_drift_by_client,
            self.spectral_gate_scale,
        ) = self._compute_next_caps(
            sampled,
            messages,
        )

        def values(
            key: str,
            default: float = 0.0,
        ) -> List[float]:
            return [
                float(
                    messages[client_id].get(
                        key,
                        default,
                    )
                )
                for client_id in sampled
            ]

        signature_norms = [
            float(
                torch.linalg.vector_norm(
                    torch.as_tensor(
                        messages[client_id][
                            "hytg_signature"
                        ],
                        dtype=torch.float32,
                    )
                ).item()
            )
            for client_id in sampled
        ]
        update_norms = values(
            "hytg_update_norm"
        )
        entropy_before = values(
            "sp_entropy_before"
        )
        entropy_after = values(
            "sp_entropy_after"
        )
        applied = values(
            "spectral_selected_gamma"
        )
        caps = values(
            "spectral_gamma_cap"
        )
        accepted = values(
            "spectral_accepted"
        )
        f1_gains = values(
            "spectral_val_macro_f1_gain"
        )
        loss_gains = values(
            "spectral_val_loss_relative_gain"
        )
        f1_emas = values(
            "spectral_f1_gain_ema"
        )
        loss_emas = values(
            "spectral_loss_gain_ema"
        )
        parameter_counts = values(
            "spectral_parameter_count"
        )
        parameter_norms = values(
            "spectral_parameter_norm"
        )
        response_norms = values(
            "spectral_response_norm"
        )
        distances = [
            float(
                self
                .spectral_distance_by_client[
                    client_id
                ]
            )
            for client_id in sampled
        ]

        parameter_count_mean = float(
            np.mean(parameter_counts)
        )
        parameter_count_total = float(
            np.sum(parameter_counts)
        )

        self.hytg_summary = {
            "hytg_cluster_count": 1.0,
            "hytg_split_events": 0.0,
            "hytg_mean_cluster_size": float(
                self.num_clients
            ),
            "hytg_min_cluster_size": float(
                self.num_clients
            ),
            "hytg_max_cluster_size": float(
                self.num_clients
            ),
            "hytg_signature_dim": float(
                self.sp_k
            ),
            "hytg_signature_norm_mean": float(
                np.mean(signature_norms)
            ),
            "hytg_signature_norm_max": float(
                max(signature_norms)
            ),
            "hytg_update_norm_mean": float(
                np.mean(update_norms)
            ),
            "hytg_update_norm_max": float(
                max(update_norms)
            ),
            "spectral_gamma_applied_mean": float(
                np.mean(applied)
            ),
            "spectral_gamma_applied_max": float(
                max(applied)
            ),
            "spectral_gamma_cap_mean": float(
                np.mean(caps)
            ),
            "spectral_gamma_cap_max": float(
                max(caps)
            ),
            "spectral_acceptance_rate": float(
                np.mean(accepted)
            ),
            "spectral_val_macro_f1_gain_mean": float(
                np.mean(f1_gains)
            ),
            "spectral_val_macro_f1_gain_min": float(
                min(f1_gains)
            ),
            "spectral_val_loss_gain_mean": float(
                np.mean(loss_gains)
            ),
            "spectral_val_loss_gain_min": float(
                min(loss_gains)
            ),
            "spectral_f1_gain_ema_mean": float(
                np.mean(f1_emas)
            ),
            "spectral_loss_gain_ema_mean": float(
                np.mean(loss_emas)
            ),
            "spectral_parameter_count_mean": (
                parameter_count_mean
            ),
            "spectral_parameter_norm_mean": float(
                np.mean(parameter_norms)
            ),
            "spectral_response_norm_mean": float(
                np.mean(response_norms)
            ),
            "spectral_distance_mean": float(
                np.mean(distances)
            ),
            "spectral_distance_max": float(
                max(distances)
            ),
            "spectral_gate_scale": float(
                self.spectral_gate_scale
            ),
            "sp_entropy_before_mean": float(
                np.mean(entropy_before)
            ),
            "sp_entropy_after_mean": float(
                np.mean(entropy_after)
            ),
            "sp_entropy_delta_mean": float(
                np.mean(
                    np.asarray(entropy_after)
                    - np.asarray(entropy_before)
                )
            ),
            # Compatibility aliases and trainer-statistics candidates.
            "adapter_gate_applied_mean": float(
                np.mean(applied)
            ),
            "adapter_gate_applied_max": float(
                max(applied)
            ),
            "adapter_candidate_gate_mean": float(
                np.mean(caps)
            ),
            "adapter_acceptance_rate": float(
                np.mean(accepted)
            ),
            "adapter_val_relative_gain_mean": float(
                np.mean(loss_gains)
            ),
            "adapter_val_relative_gain_min": float(
                min(loss_gains)
            ),
            "adapter_parameter_count_mean": (
                parameter_count_mean
            ),
            "adapter_parameter_norm_mean": float(
                np.mean(parameter_norms)
            ),
            "adapter_params_avg": (
                parameter_count_mean
            ),
            "adapter_params_total": (
                parameter_count_total
            ),
        }

        self._write_snapshot(
            sampled,
            messages,
        )
        self.round += 1
        self.send_message()
