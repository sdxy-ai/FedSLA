from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from openfgl.flcore.base import BaseServer
from openfgl.flcore.fedsla_hytg.utils import (
    clone_state,
    flatten_state_delta,
    pairwise_dtw,
    split_cluster_min_cut,
    update_dispersion,
    weighted_average_states,
)


TensorState = Dict[str, torch.Tensor]


class FedSLAHyTGServer(BaseServer):
    """Gain-validated HyTG server with utility-aware soft fallback.

    The server maintains an all-client global model and pure cluster models.
    Both are sent to each client. Each client selects a validation-supported
    convex blend before local training.

    This server intentionally does not call BaseServer.__init__(), because
    fixed topology-skew experiments do not provide global graph split files.
    """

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

        self.round = 0
        self.global_state: Optional[
            TensorState
        ] = None
        self.cluster_state_by_client: Dict[
            int,
            TensorState,
        ] = {}

        # Candidate states sent in the preceding round. They are needed to
        # reconstruct each client's utility-selected receive state and compute
        # the true local update delta.
        self.last_sent_global_state: Optional[
            TensorState
        ] = None
        self.last_sent_cluster_state_by_client: Dict[
            int,
            TensorState,
        ] = {}

        self.num_clients = int(
            args.num_clients
        )
        self.cluster_indices: List[
            List[int]
        ] = [
            list(
                range(self.num_clients)
            )
        ]
        self.signature_history: Dict[
            int,
            List[torch.Tensor],
        ] = {
            client_id: []
            for client_id
            in range(self.num_clients)
        }

        self.seq_length = int(
            getattr(
                args,
                "hytg_seq_length",
                5,
            )
        )
        self.split_start = int(
            getattr(
                args,
                "hytg_split_start",
                5,
            )
        )
        self.split_dispersion = float(
            getattr(
                args,
                "hytg_split_dispersion",
                0.35,
            )
        )
        self.split_gain_min = float(
            getattr(
                args,
                "hytg_split_gain_min",
                0.10,
            )
        )
        self.min_cluster_size = int(
            getattr(
                args,
                "hytg_min_cluster_size",
                2,
            )
        )
        # Utility-aware HyTG uses one stable split by default.
        self.max_clusters = int(
            getattr(
                args,
                "hytg_max_clusters",
                2,
            )
        )
        self.standardize = bool(
            getattr(
                args,
                "hytg_standardize",
                False,
            )
        )
        self.agg_weight = str(
            getattr(
                args,
                "agg_weight",
                "sample",
            )
        ).strip().lower()

        self._validate_config()

        self.hytg_split_diagnostics = {
            "hytg_split_candidate_count": 0.0,
            "hytg_split_rejected_count": 0.0,
            "hytg_split_gain_mean": 0.0,
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
        }
        self.hytg_rejected_splits: List[
            dict
        ] = []
        self.hytg_utility_by_client: List[
            dict
        ] = []

        self.hytg_summary = (
            self._empty_summary()
        )
        self._result_dir = (
            self._build_result_dir()
        )

    def _validate_config(
        self,
    ) -> None:
        if self.num_clients < 1:
            raise ValueError(
                "num_clients must be positive"
            )
        if self.seq_length < 2:
            raise ValueError(
                "hytg_seq_length must be >= 2"
            )
        if self.split_start < 0:
            raise ValueError(
                "hytg_split_start must be "
                "non-negative"
            )
        if not (
            0.0
            <= self.split_dispersion
            <= 1.0
        ):
            raise ValueError(
                "hytg_split_dispersion must "
                "be in [0,1]"
            )
        if not (
            0.0
            <= self.split_gain_min
            <= 1.0
        ):
            raise ValueError(
                "hytg_split_gain_min must "
                "be in [0,1]"
            )
        if self.min_cluster_size < 1:
            raise ValueError(
                "hytg_min_cluster_size must "
                "be positive"
            )
        if self.max_clusters < 1:
            raise ValueError(
                "hytg_max_clusters must "
                "be positive"
            )
        if (
            self.max_clusters
            > self.num_clients
        ):
            raise ValueError(
                "hytg_max_clusters cannot "
                "exceed num_clients"
            )
        if self.agg_weight not in {
            "sample",
            "uniform",
        }:
            raise ValueError(
                "agg_weight must be "
                "'sample' or 'uniform'"
            )

    def _build_result_dir(
        self,
    ) -> Path:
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
                "fedsla_hytg",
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
        size = float(
            self.num_clients
        )

        return {
            "hytg_cluster_count": 1.0,
            "hytg_split_events": 0.0,
            "hytg_mean_cluster_size": size,
            "hytg_min_cluster_size": size,
            "hytg_max_cluster_size": size,
            "hytg_dispersion_mean": 0.0,
            "hytg_dispersion_max": 0.0,
            "hytg_update_norm_mean": 0.0,
            "hytg_update_norm_max": 0.0,
            "hytg_adapter_scale_mean": 0.0,
            "hytg_adapter_active_ratio": 0.0,
            "hytg_adapter_eligible_ratio": 0.0,
            "hytg_signature_dim": 0.0,
            "hytg_split_candidate_count": 0.0,
            "hytg_split_rejected_count": 0.0,
            "hytg_split_gain_mean": 0.0,
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
            "hytg_utility_eligible_ratio": 0.0,
            "hytg_utility_gate_mean": 0.0,
            "hytg_utility_gate_min": 0.0,
            "hytg_utility_gate_max": 0.0,
            "hytg_utility_active_ratio": 0.0,
            "hytg_utility_gain_mean": 0.0,
            "hytg_utility_positive_ratio": 0.0,
            "hytg_utility_global_score_mean": 0.0,
            "hytg_utility_cluster_score_mean": 0.0,
            "hytg_utility_selected_score_mean": 0.0,
            "hytg_utility_global_loss_mean": 0.0,
            "hytg_utility_cluster_loss_mean": 0.0,
            "hytg_utility_selected_loss_mean": 0.0,
            "hytg_utility_loss_gain_mean": 0.0,
            "hytg_candidate_state_distance_mean": 0.0,
            "hytg_candidate_state_distance_min": 0.0,
            "hytg_candidate_state_distance_max": 0.0,
        }

    @staticmethod
    def _state_for_client(
        mapping,
        client_id: int,
    ) -> Optional[TensorState]:
        if not isinstance(mapping, dict):
            return None

        state = mapping.get(client_id)
        if state is None:
            state = mapping.get(
                str(client_id)
            )

        return state

    @staticmethod
    def _blend_states(
        global_state: TensorState,
        cluster_state: TensorState,
        gamma: float,
    ) -> TensorState:
        gamma = float(
            min(
                max(gamma, 0.0),
                1.0,
            )
        )

        if (
            set(global_state)
            != set(cluster_state)
        ):
            raise RuntimeError(
                "Global and cluster states "
                "have different keys"
            )

        output: TensorState = {}

        for key, global_value in (
            global_state.items()
        ):
            cluster_value = (
                cluster_state[key]
            )

            if not (
                torch.is_tensor(global_value)
                and torch.is_tensor(
                    cluster_value
                )
            ):
                continue

            cluster_value = cluster_value.to(
                device=global_value.device,
                dtype=global_value.dtype,
            )

            if (
                torch.is_floating_point(
                    global_value
                )
                or torch.is_complex(
                    global_value
                )
            ):
                value = (
                    (1.0 - gamma)
                    * global_value
                    + gamma
                    * cluster_value
                )
            else:
                value = (
                    cluster_value
                    if gamma >= 0.5
                    else global_value
                )

            output[key] = (
                value.detach().clone()
            )

        return output

    @staticmethod
    def _relative_state_distance(
        first: TensorState,
        second: TensorState,
    ) -> float:
        squared_delta = 0.0
        squared_reference = 0.0

        for key in set(first) & set(second):
            first_value = first[key]
            second_value = second[key]

            if not (
                torch.is_tensor(first_value)
                and torch.is_tensor(second_value)
            ):
                continue
            if not (
                torch.is_floating_point(first_value)
                or torch.is_complex(first_value)
            ):
                continue

            second_value = second_value.to(
                device=first_value.device,
                dtype=first_value.dtype,
            )
            delta = (
                second_value - first_value
            ).detach().float()
            reference = (
                first_value.detach().float()
            )

            squared_delta += float(
                torch.sum(delta * delta).item()
            )
            squared_reference += float(
                torch.sum(
                    reference * reference
                ).item()
            )

        return float(
            (squared_delta ** 0.5)
            / max(
                squared_reference ** 0.5,
                1e-12,
            )
        )

    def send_message(
        self,
    ) -> None:
        sampled = [
            int(value)
            for value
            in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]

        if self.cluster_state_by_client:
            cluster_mapping = {
                client_id: clone_state(
                    self.cluster_state_by_client[
                        client_id
                    ]
                )
                for client_id in sampled
                if client_id
                in self.cluster_state_by_client
            }
        elif self.global_state is not None:
            cluster_mapping = {
                client_id: clone_state(
                    self.global_state
                )
                for client_id in sampled
            }
        else:
            cluster_mapping = {}

        self.last_sent_global_state = (
            None
            if self.global_state is None
            else clone_state(
                self.global_state
            )
        )
        self.last_sent_cluster_state_by_client = {
            client_id: clone_state(state)
            for client_id, state
            in cluster_mapping.items()
        }

        self.message_pool["server"] = {
            "round": int(self.round),
            "global_state": (
                {}
                if self.global_state is None
                else clone_state(
                    self.global_state
                )
            ),
            # Parent FedSLA compatibility. The HyTG client rewrites its
            # own entry to the utility-selected blend before training.
            "global_state_by_client": {
                client_id: clone_state(
                    state
                )
                for client_id, state
                in cluster_mapping.items()
            },
            "cluster_state_by_client": {
                client_id: clone_state(
                    state
                )
                for client_id, state
                in cluster_mapping.items()
            },
            "cluster_indices": [
                list(cluster)
                for cluster
                in self.cluster_indices
            ],
            "hytg_summary": dict(
                self.hytg_summary
            ),
            "supa_summary": dict(
                self.hytg_summary
            ),
        }

    def _collect_messages(
        self,
    ) -> Tuple[
        List[int],
        Dict[int, dict],
    ]:
        sampled = [
            int(value)
            for value
            in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]

        expected = set(
            range(self.num_clients)
        )
        if set(sampled) != expected:
            raise RuntimeError(
                "FedSLA-HyTG requires full "
                "participation"
            )

        messages: Dict[
            int,
            dict,
        ] = {}

        for client_id in sampled:
            message = self.message_pool.get(
                f"client_{client_id}",
                {},
            )
            state = message.get(
                "global_state",
                {},
            )
            count = int(
                message.get(
                    "num_samples",
                    0,
                )
            )

            if not state:
                raise RuntimeError(
                    "Missing HyTG state for "
                    f"client {client_id}"
                )
            if count <= 0:
                raise RuntimeError(
                    "Invalid sample count for "
                    f"client {client_id}"
                )

            messages[
                client_id
            ] = message

        return sampled, messages

    def _append_signatures(
        self,
        messages: Dict[int, dict],
    ) -> int:
        signature_dim = 0

        for client_id, message in (
            messages.items()
        ):
            signature = message.get(
                "hytg_signature"
            )
            if signature is None:
                continue

            value = torch.as_tensor(
                signature,
                dtype=torch.float32,
            ).detach().cpu().reshape(-1)

            if value.numel() == 0:
                continue
            if not torch.isfinite(
                value
            ).all():
                raise RuntimeError(
                    "Non-finite HyTG signature "
                    f"from client {client_id}"
                )

            self.signature_history[
                client_id
            ].append(value)
            self.signature_history[
                client_id
            ] = self.signature_history[
                client_id
            ][-self.seq_length:]

            signature_dim = max(
                signature_dim,
                int(value.numel()),
            )

        return signature_dim

    def _reference_state(
        self,
        client_id: int,
        message: dict,
    ) -> Optional[TensorState]:
        if (
            self.last_sent_global_state
            is None
        ):
            return None

        cluster_state = (
            self.last_sent_cluster_state_by_client
            .get(client_id)
        )
        if cluster_state is None:
            cluster_state = (
                self.last_sent_global_state
            )

        gamma = float(
            message.get(
                "hytg_utility_gate",
                1.0,
            )
        )

        return self._blend_states(
            self.last_sent_global_state,
            cluster_state,
            gamma,
        )

    def _cluster_deltas(
        self,
        cluster: Sequence[int],
        messages: Dict[int, dict],
    ) -> Tuple[
        List[torch.Tensor],
        List[int],
    ]:
        deltas: List[
            torch.Tensor
        ] = []
        counts: List[int] = []

        for client_id in cluster:
            client_id = int(
                client_id
            )
            state = messages[
                client_id
            ]["global_state"]
            reference = (
                self._reference_state(
                    client_id,
                    messages[client_id],
                )
            )
            delta = flatten_state_delta(
                state,
                reference,
            )

            if delta.numel() == 0:
                continue
            if not torch.isfinite(
                delta
            ).all():
                raise RuntimeError(
                    "Non-finite update from "
                    f"client {client_id}"
                )

            deltas.append(delta)
            counts.append(
                int(
                    messages[
                        client_id
                    ]["num_samples"]
                )
            )

        return deltas, counts

    def _can_split(
        self,
        cluster: Sequence[int],
    ) -> bool:
        return (
            self.round
            >= self.split_start
            and len(cluster)
            >= (
                2
                * self.min_cluster_size
            )
            and all(
                len(
                    self.signature_history[
                        int(client_id)
                    ]
                )
                >= self.seq_length
                for client_id in cluster
            )
        )

    def _validate_partition(
        self,
        clusters: Sequence[
            Sequence[int]
        ],
    ) -> None:
        flat = [
            int(client_id)
            for cluster in clusters
            for client_id in cluster
        ]

        if sorted(flat) != list(
            range(self.num_clients)
        ):
            raise RuntimeError(
                "HyTG partition lost or "
                "duplicated clients"
            )

    def _split_clusters(
        self,
        messages: Dict[int, dict],
    ) -> Tuple[
        List[dict],
        List[float],
    ]:
        available_splits = max(
            0,
            self.max_clusters
            - len(
                self.cluster_indices
            ),
        )
        new_clusters: List[
            List[int]
        ] = []
        split_events: List[
            dict
        ] = []
        dispersions: List[
            float
        ] = []

        candidate_count = 0
        rejected_count = 0
        accepted_gains: List[
            float
        ] = []
        rejected_records: List[
            dict
        ] = []

        for cluster in (
            self.cluster_indices
        ):
            cluster = sorted(
                int(value)
                for value in cluster
            )
            deltas, counts = (
                self._cluster_deltas(
                    cluster,
                    messages,
                )
            )
            parent_dispersion = float(
                update_dispersion(
                    deltas,
                    counts,
                )
            )
            dispersions.append(
                parent_dispersion
            )

            candidate_split = None

            if (
                available_splits > 0
                and self._can_split(
                    cluster
                )
                and parent_dispersion
                >= self.split_dispersion
            ):
                distances = pairwise_dtw(
                    cluster,
                    self.signature_history,
                    sequence_length=(
                        self.seq_length
                    ),
                    standardize=(
                        self.standardize
                    ),
                )
                candidate_split = (
                    split_cluster_min_cut(
                        cluster,
                        distances,
                        min_cluster_size=(
                            self.min_cluster_size
                        ),
                    )
                )

            if candidate_split is None:
                new_clusters.append(
                    cluster
                )
                continue

            candidate_count += 1
            first, second = (
                candidate_split
            )
            first = sorted(
                int(value)
                for value in first
            )
            second = sorted(
                int(value)
                for value in second
            )

            child_dispersions = []
            child_weights = []

            for child in [
                first,
                second,
            ]:
                (
                    child_deltas,
                    child_counts,
                ) = self._cluster_deltas(
                    child,
                    messages,
                )
                child_dispersions.append(
                    float(
                        update_dispersion(
                            child_deltas,
                            child_counts,
                        )
                    )
                )
                child_weights.append(
                    float(
                        sum(
                            int(
                                messages[
                                    client_id
                                ][
                                    "num_samples"
                                ]
                            )
                            for client_id
                            in child
                        )
                    )
                )

            total_weight = float(
                sum(child_weights)
            )
            if total_weight <= 0.0:
                weighted_child = (
                    parent_dispersion
                )
            else:
                weighted_child = float(
                    sum(
                        weight * value
                        for weight, value
                        in zip(
                            child_weights,
                            child_dispersions,
                        )
                    )
                    / total_weight
                )

            split_gain = float(
                (
                    parent_dispersion
                    - weighted_child
                )
                / max(
                    parent_dispersion,
                    1e-12,
                )
            )

            event = {
                "parent": cluster,
                "first": first,
                "second": second,
                "dispersion": float(
                    parent_dispersion
                ),
                "child_dispersions": [
                    float(value)
                    for value
                    in child_dispersions
                ],
                "weighted_child_dispersion": float(
                    weighted_child
                ),
                "split_gain": float(
                    split_gain
                ),
                "required_gain": float(
                    self.split_gain_min
                ),
            }

            if (
                split_gain
                < self.split_gain_min
            ):
                rejected_count += 1
                rejected_records.append(
                    event
                )
                new_clusters.append(
                    cluster
                )

                for client_id in cluster:
                    self.signature_history[
                        client_id
                    ] = []
                continue

            new_clusters.extend(
                [first, second]
            )
            available_splits -= 1
            accepted_gains.append(
                split_gain
            )
            split_events.append(
                event
            )

            for client_id in cluster:
                self.signature_history[
                    client_id
                ] = []

        self._validate_partition(
            new_clusters
        )
        self.cluster_indices = (
            new_clusters
        )
        self.hytg_split_diagnostics = {
            "hytg_split_candidate_count": float(
                candidate_count
            ),
            "hytg_split_rejected_count": float(
                rejected_count
            ),
            "hytg_split_gain_mean": float(
                np.mean(
                    accepted_gains
                )
                if accepted_gains
                else 0.0
            ),
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
        }
        self.hytg_rejected_splits = (
            rejected_records
        )

        return (
            split_events,
            dispersions,
        )

    def _aggregate_clusters(
        self,
        messages: Dict[int, dict],
    ) -> Dict[
        int,
        TensorState,
    ]:
        output: Dict[
            int,
            TensorState,
        ] = {}

        for cluster in (
            self.cluster_indices
        ):
            states = [
                messages[
                    client_id
                ]["global_state"]
                for client_id in cluster
            ]
            counts = [
                int(
                    messages[
                        client_id
                    ]["num_samples"]
                )
                for client_id in cluster
            ]

            cluster_state = (
                weighted_average_states(
                    states,
                    counts,
                    mode=self.agg_weight,
                )
            )

            for client_id in cluster:
                output[
                    int(client_id)
                ] = clone_state(
                    cluster_state
                )

        return output

    @staticmethod
    def _finite_mean(
        values: Sequence[float],
    ) -> float:
        finite = [
            float(value)
            for value in values
            if math.isfinite(
                float(value)
            )
        ]

        return float(
            np.mean(finite)
            if finite
            else 0.0
        )

    def _utility_diagnostics(
        self,
        sampled: Sequence[int],
        messages: Dict[int, dict],
    ) -> Dict[str, float]:
        records = []
        gates = []
        eligible = []
        gains = []
        global_scores = []
        cluster_scores = []
        selected_scores = []
        global_losses = []
        cluster_losses = []
        selected_losses = []
        loss_gains = []

        for client_id in sampled:
            message = messages[
                int(client_id)
            ]
            gate = float(
                message.get(
                    "hytg_utility_gate",
                    0.0,
                )
            )
            is_eligible = float(
                message.get(
                    "hytg_utility_eligible",
                    0.0,
                )
            )
            gain = float(
                message.get(
                    "hytg_utility_gain",
                    0.0,
                )
            )
            global_score = float(
                message.get(
                    "hytg_utility_global_score",
                    0.0,
                )
            )
            cluster_score = float(
                message.get(
                    "hytg_utility_cluster_score",
                    0.0,
                )
            )
            selected_score = float(
                message.get(
                    "hytg_utility_selected_score",
                    0.0,
                )
            )
            global_loss = float(
                message.get(
                    "hytg_utility_global_loss",
                    0.0,
                )
            )
            cluster_loss = float(
                message.get(
                    "hytg_utility_cluster_loss",
                    0.0,
                )
            )
            selected_loss = float(
                message.get(
                    "hytg_utility_selected_loss",
                    0.0,
                )
            )
            loss_gain = float(
                message.get(
                    "hytg_utility_loss_gain",
                    0.0,
                )
            )

            gates.append(gate)
            eligible.append(
                is_eligible
            )
            gains.append(gain)
            global_scores.append(
                global_score
            )
            cluster_scores.append(
                cluster_score
            )
            selected_scores.append(
                selected_score
            )
            global_losses.append(
                global_loss
            )
            cluster_losses.append(
                cluster_loss
            )
            selected_losses.append(
                selected_loss
            )
            loss_gains.append(
                loss_gain
            )

            records.append(
                {
                    "client_id": int(
                        client_id
                    ),
                    "eligible": float(
                        is_eligible
                    ),
                    "gate": float(gate),
                    "raw_gate": float(
                        message.get(
                            "hytg_utility_raw_gate",
                            gate,
                        )
                    ),
                    "gain": float(gain),
                    "global_score": float(
                        global_score
                    ),
                    "cluster_score": float(
                        cluster_score
                    ),
                    "selected_score": float(
                        selected_score
                    ),
                    "global_loss": float(
                        global_loss
                    ),
                    "cluster_loss": float(
                        cluster_loss
                    ),
                    "selected_loss": float(
                        selected_loss
                    ),
                    "loss_gain": float(
                        loss_gain
                    ),
                    "candidate_scores": dict(
                        message.get(
                            "hytg_utility_scores",
                            {},
                        )
                    ),
                    "candidate_losses": dict(
                        message.get(
                            "hytg_utility_losses",
                            {},
                        )
                    ),
                }
            )

        self.hytg_utility_by_client = (
            records
        )

        return {
            "hytg_utility_eligible_ratio": float(
                np.mean(eligible)
            ),
            "hytg_utility_gate_mean": float(
                np.mean(gates)
            ),
            "hytg_utility_gate_min": float(
                min(gates)
            ),
            "hytg_utility_gate_max": float(
                max(gates)
            ),
            "hytg_utility_active_ratio": float(
                np.mean(
                    [
                        value > 1e-12
                        for value in gates
                    ]
                )
            ),
            "hytg_utility_gain_mean": (
                self._finite_mean(gains)
            ),
            "hytg_utility_positive_ratio": float(
                np.mean(
                    [
                        value > 1e-12
                        for value in gains
                    ]
                )
            ),
            "hytg_utility_global_score_mean": (
                self._finite_mean(
                    global_scores
                )
            ),
            "hytg_utility_cluster_score_mean": (
                self._finite_mean(
                    cluster_scores
                )
            ),
            "hytg_utility_selected_score_mean": (
                self._finite_mean(
                    selected_scores
                )
            ),
            "hytg_utility_global_loss_mean": (
                self._finite_mean(
                    global_losses
                )
            ),
            "hytg_utility_cluster_loss_mean": (
                self._finite_mean(
                    cluster_losses
                )
            ),
            "hytg_utility_selected_loss_mean": (
                self._finite_mean(
                    selected_losses
                )
            ),
            "hytg_utility_loss_gain_mean": (
                self._finite_mean(
                    loss_gains
                )
            ),
        }

    def _write_snapshot(
        self,
        split_events: Sequence[dict],
        dispersions: Sequence[float],
    ) -> None:
        self._result_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        record = {
            "round": int(
                self.round
            ),
            "cluster_indices": [
                list(cluster)
                for cluster
                in self.cluster_indices
            ],
            "split_events": list(
                split_events
            ),
            "rejected_splits": list(
                self.hytg_rejected_splits
            ),
            "dispersions": [
                float(value)
                for value in dispersions
            ],
            "split_diagnostics": dict(
                self.hytg_split_diagnostics
            ),
            "utility_by_client": list(
                self.hytg_utility_by_client
            ),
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

    def execute(
        self,
    ) -> None:
        sampled, messages = (
            self._collect_messages()
        )
        signature_dim = (
            self._append_signatures(
                messages
            )
        )

        (
            split_events,
            dispersions,
        ) = self._split_clusters(
            messages
        )

        all_states = [
            messages[
                client_id
            ]["global_state"]
            for client_id in sampled
        ]
        all_counts = [
            int(
                messages[
                    client_id
                ]["num_samples"]
            )
            for client_id in sampled
        ]

        self.global_state = (
            weighted_average_states(
                all_states,
                all_counts,
                mode=self.agg_weight,
            )
        )
        self.cluster_state_by_client = (
            self._aggregate_clusters(
                messages
            )
        )

        candidate_distances = [
            self._relative_state_distance(
                self.global_state,
                self.cluster_state_by_client[
                    int(client_id)
                ],
            )
            for client_id in sampled
        ]

        update_norms = [
            float(
                messages[
                    client_id
                ].get(
                    "hytg_update_norm",
                    0.0,
                )
            )
            for client_id in sampled
        ]
        adapter_scales = [
            float(
                messages[
                    client_id
                ].get(
                    "hytg_effective_adapter_scale",
                    0.0,
                )
            )
            for client_id in sampled
        ]
        adapter_eligible = [
            float(
                messages[
                    client_id
                ].get(
                    "hytg_adapter_eligible",
                    0.0,
                )
            )
            for client_id in sampled
        ]
        sizes = [
            len(cluster)
            for cluster
            in self.cluster_indices
        ]

        utility_summary = (
            self._utility_diagnostics(
                sampled,
                messages,
            )
        )

        self.hytg_summary = {
            "hytg_cluster_count": float(
                len(
                    self.cluster_indices
                )
            ),
            "hytg_split_events": float(
                len(split_events)
            ),
            "hytg_mean_cluster_size": float(
                np.mean(sizes)
            ),
            "hytg_min_cluster_size": float(
                min(sizes)
            ),
            "hytg_max_cluster_size": float(
                max(sizes)
            ),
            "hytg_dispersion_mean": float(
                np.mean(dispersions)
                if dispersions
                else 0.0
            ),
            "hytg_dispersion_max": float(
                max(dispersions)
                if dispersions
                else 0.0
            ),
            "hytg_update_norm_mean": float(
                np.mean(update_norms)
            ),
            "hytg_update_norm_max": float(
                max(update_norms)
            ),
            "hytg_adapter_scale_mean": float(
                np.mean(
                    adapter_scales
                )
            ),
            "hytg_adapter_active_ratio": float(
                np.mean(
                    [
                        value > 1e-12
                        for value
                        in adapter_scales
                    ]
                )
            ),
            "hytg_adapter_eligible_ratio": float(
                np.mean(
                    adapter_eligible
                )
            ),
            "hytg_signature_dim": float(
                signature_dim
            ),
            "hytg_candidate_state_distance_mean": float(
                np.mean(candidate_distances)
            ),
            "hytg_candidate_state_distance_min": float(
                min(candidate_distances)
            ),
            "hytg_candidate_state_distance_max": float(
                max(candidate_distances)
            ),
            **utility_summary,
        }
        self.hytg_summary.update(
            self.hytg_split_diagnostics
        )

        self._write_snapshot(
            split_events,
            dispersions,
        )

        self.round += 1

        self.message_pool["server"] = {
            "round": int(self.round),
            "global_state": clone_state(
                self.global_state
            ),
            "global_state_by_client": {
                client_id: clone_state(
                    state
                )
                for client_id, state
                in self.cluster_state_by_client.items()
            },
            "cluster_state_by_client": {
                client_id: clone_state(
                    state
                )
                for client_id, state
                in self.cluster_state_by_client.items()
            },
            "cluster_indices": [
                list(cluster)
                for cluster
                in self.cluster_indices
            ],
            "hytg_summary": dict(
                self.hytg_summary
            ),
            "supa_summary": dict(
                self.hytg_summary
            ),
        }