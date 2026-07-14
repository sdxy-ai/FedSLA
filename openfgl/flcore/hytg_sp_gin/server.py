from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from openfgl.flcore.base import BaseServer
from openfgl.flcore.hytg_sp_gin.utils import (
    TensorState,
    clone_state,
    constrained_spectral_split,
    flatten_state_delta,
    pairwise_dtw,
    update_dispersion,
    weighted_average_states,
)


class HyTGSPGINServer(BaseServer):
    """Temporal spectral clustering server for the GIN backbone."""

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

        self.global_state: Optional[
            TensorState
        ] = None
        self.state_by_client: Dict[
            int,
            TensorState,
        ] = {}
        self.last_sent_state_by_client: Dict[
            int,
            TensorState,
        ] = {}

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

        self._split_diagnostics = {
            "hytg_split_candidate_count": 0.0,
            "hytg_split_rejected_count": 0.0,
            "hytg_split_gain_mean": 0.0,
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
        }
        self.hytg_summary = (
            self._empty_summary()
        )
        self.rejected_splits: List[
            dict
        ] = []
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
        if not (
            1
            <= self.max_clusters
            <= self.num_clients
        ):
            raise ValueError(
                "Invalid hytg_max_clusters"
            )
        if self.agg_weight not in {
            "sample",
            "uniform",
        }:
            raise ValueError(
                "agg_weight must be sample "
                "or uniform"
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
            "hytg_signature_dim": 0.0,
            "hytg_signature_norm_mean": 0.0,
            "hytg_signature_norm_max": 0.0,
            "hytg_split_candidate_count": 0.0,
            "hytg_split_rejected_count": 0.0,
            "hytg_split_gain_mean": 0.0,
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
            "sp_entropy_before_mean": 0.0,
            "sp_entropy_after_mean": 0.0,
            "sp_entropy_delta_mean": 0.0,
        }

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

        if self.state_by_client:
            mapping = {
                client_id: clone_state(
                    self.state_by_client[
                        client_id
                    ]
                )
                for client_id in sampled
                if client_id
                in self.state_by_client
            }
        elif self.global_state is not None:
            mapping = {
                client_id: clone_state(
                    self.global_state
                )
                for client_id in sampled
            }
        else:
            mapping = {}

        self.last_sent_state_by_client = {
            client_id: clone_state(state)
            for client_id, state
            in mapping.items()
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
            "global_state": (
                {}
                if self.global_state is None
                else clone_state(
                    self.global_state
                )
            ),
            "global_state_by_client": mapping,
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
            "backbone": "gin",
            "probe": (
                "parameter_free_chebyshev"
            ),
            "num_download_params": int(
                state_count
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

        if set(sampled) != set(
            range(self.num_clients)
        ):
            raise RuntimeError(
                "HyTG-SP-GIN requires full "
                "client participation"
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
            sample_count = int(
                message.get(
                    "num_samples",
                    0,
                )
            )

            if not state:
                raise RuntimeError(
                    "Missing GIN state from "
                    f"client {client_id}"
                )
            if sample_count <= 0:
                raise RuntimeError(
                    "Invalid sample count from "
                    f"client {client_id}"
                )

            messages[
                client_id
            ] = message

        return sampled, messages

    def _append_signatures(
        self,
        messages: Dict[int, dict],
    ) -> Tuple[
        int,
        List[float],
    ]:
        signature_dim = 0
        norms: List[float] = []

        for client_id, message in (
            messages.items()
        ):
            signature = torch.as_tensor(
                message.get(
                    "hytg_signature"
                ),
                dtype=torch.float32,
            ).detach().cpu().reshape(-1)

            if signature.numel() == 0:
                raise RuntimeError(
                    "Empty spectral fingerprint "
                    f"from client {client_id}"
                )
            if not torch.isfinite(
                signature
            ).all():
                raise RuntimeError(
                    "Non-finite fingerprint from "
                    f"client {client_id}"
                )

            history = self.signature_history[
                client_id
            ]
            history.append(signature)
            self.signature_history[
                client_id
            ] = history[
                -self.seq_length:
            ]

            signature_dim = max(
                signature_dim,
                int(signature.numel()),
            )
            norms.append(
                float(
                    torch.linalg.vector_norm(
                        signature
                    ).item()
                )
            )

        dimensions = {
            int(
                message.get(
                    "hytg_signature_dim",
                    0,
                )
            )
            for message
            in messages.values()
        }
        if len(dimensions) != 1:
            raise RuntimeError(
                "Fingerprint dimensions differ "
                "across clients"
            )

        return signature_dim, norms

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
            client_id = int(client_id)
            state = messages[
                client_id
            ]["global_state"]
            reference = (
                self.last_sent_state_by_client.get(
                    client_id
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
                    "Non-finite client update"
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
            >= 2 * self.min_cluster_size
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
        flattened = [
            int(client_id)
            for cluster in clusters
            for client_id in cluster
        ]

        if sorted(flattened) != list(
            range(self.num_clients)
        ):
            raise RuntimeError(
                "Client partition lost or "
                "duplicated clients"
            )

    def _split_clusters(
        self,
        messages: Dict[int, dict],
    ) -> Tuple[
        List[dict],
        List[float],
    ]:
        available = max(
            0,
            self.max_clusters
            - len(self.cluster_indices),
        )
        updated: List[
            List[int]
        ] = []
        events: List[dict] = []
        dispersions: List[
            float
        ] = []
        accepted_gains: List[
            float
        ] = []
        rejected: List[dict] = []
        candidate_count = 0

        for cluster in self.cluster_indices:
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

            partition = None
            if (
                available > 0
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
                partition = (
                    constrained_spectral_split(
                        cluster,
                        distances,
                        min_cluster_size=(
                            self.min_cluster_size
                        ),
                    )
                )

            if partition is None:
                updated.append(cluster)
                continue

            candidate_count += 1
            first, second = partition
            child_dispersions = []
            child_weights = []

            for child in [
                first,
                second,
            ]:
                child_deltas, child_counts = (
                    self._cluster_deltas(
                        child,
                        messages,
                    )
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
                                    int(client_id)
                                ]["num_samples"]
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
                child_average = (
                    parent_dispersion
                )
            else:
                child_average = float(
                    sum(
                        weight * dispersion
                        for weight, dispersion
                        in zip(
                            child_weights,
                            child_dispersions,
                        )
                    )
                    / total_weight
                )

            gain = float(
                (
                    parent_dispersion
                    - child_average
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
                "dispersion": (
                    parent_dispersion
                ),
                "child_dispersions": (
                    child_dispersions
                ),
                "weighted_child_dispersion": (
                    child_average
                ),
                "split_gain": gain,
                "required_gain": float(
                    self.split_gain_min
                ),
            }

            if gain < self.split_gain_min:
                rejected.append(event)
                updated.append(cluster)

                for client_id in cluster:
                    self.signature_history[
                        client_id
                    ] = []
                continue

            updated.extend(
                [first, second]
            )
            events.append(event)
            accepted_gains.append(gain)
            available -= 1

            for client_id in cluster:
                self.signature_history[
                    client_id
                ] = []

        self._validate_partition(updated)
        self.cluster_indices = updated
        self.rejected_splits = rejected
        self._split_diagnostics = {
            "hytg_split_candidate_count": float(
                candidate_count
            ),
            "hytg_split_rejected_count": float(
                len(rejected)
            ),
            "hytg_split_gain_mean": float(
                np.mean(accepted_gains)
                if accepted_gains
                else 0.0
            ),
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
        }

        return events, dispersions

    def _aggregate_clusters(
        self,
        messages: Dict[int, dict],
    ) -> Dict[int, TensorState]:
        output: Dict[
            int,
            TensorState,
        ] = {}

        for cluster in self.cluster_indices:
            states = [
                messages[
                    int(client_id)
                ]["global_state"]
                for client_id in cluster
            ]
            counts = [
                int(
                    messages[
                        int(client_id)
                    ]["num_samples"]
                )
                for client_id in cluster
            ]
            average = weighted_average_states(
                states,
                counts,
                mode=self.agg_weight,
            )

            for client_id in cluster:
                output[
                    int(client_id)
                ] = clone_state(
                    average
                )

        return output

    def _write_snapshot(
        self,
        split_events: Sequence[dict],
        dispersions: Sequence[float],
        messages: Dict[int, dict],
    ) -> None:
        self._result_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        record = {
            "round": int(self.round),
            "cluster_indices": [
                list(cluster)
                for cluster
                in self.cluster_indices
            ],
            "split_events": list(
                split_events
            ),
            "rejected_splits": list(
                self.rejected_splits
            ),
            "dispersions": [
                float(value)
                for value in dispersions
            ],
            "probe": {
                "type": (
                    "parameter_free_chebyshev"
                ),
                "backbone": "gin",
                "sp_k": int(
                    next(
                        iter(messages.values())
                    ).get(
                        "sp_k",
                        0,
                    )
                ),
            },
            "client_probe_diagnostics": [
                {
                    "client_id": int(
                        client_id
                    ),
                    "signature_norm": float(
                        torch.linalg.vector_norm(
                            torch.as_tensor(
                                message[
                                    "hytg_signature"
                                ],
                                dtype=torch.float32,
                            )
                        ).item()
                    ),
                    "entropy_before": float(
                        message.get(
                            "sp_entropy_before",
                            0.0,
                        )
                    ),
                    "entropy_after": float(
                        message.get(
                            "sp_entropy_after",
                            0.0,
                        )
                    ),
                    "graph_count": int(
                        message.get(
                            "sp_graph_count",
                            0,
                        )
                    ),
                }
                for client_id, message
                in sorted(
                    messages.items()
                )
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

    def execute(
        self,
    ) -> None:
        sampled, messages = (
            self._collect_messages()
        )
        (
            signature_dim,
            signature_norms,
        ) = self._append_signatures(
            messages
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
        self.state_by_client = (
            self._aggregate_clusters(
                messages
            )
        )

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
        entropy_before = [
            float(
                messages[
                    client_id
                ].get(
                    "sp_entropy_before",
                    0.0,
                )
            )
            for client_id in sampled
        ]
        entropy_after = [
            float(
                messages[
                    client_id
                ].get(
                    "sp_entropy_after",
                    0.0,
                )
            )
            for client_id in sampled
        ]
        cluster_sizes = [
            len(cluster)
            for cluster
            in self.cluster_indices
        ]

        self.hytg_summary = {
            "hytg_cluster_count": float(
                len(self.cluster_indices)
            ),
            "hytg_split_events": float(
                len(split_events)
            ),
            "hytg_mean_cluster_size": float(
                np.mean(cluster_sizes)
            ),
            "hytg_min_cluster_size": float(
                min(cluster_sizes)
            ),
            "hytg_max_cluster_size": float(
                max(cluster_sizes)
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
            "hytg_signature_dim": float(
                signature_dim
            ),
            "hytg_signature_norm_mean": float(
                np.mean(signature_norms)
            ),
            "hytg_signature_norm_max": float(
                max(signature_norms)
            ),
            "sp_entropy_before_mean": float(
                np.mean(entropy_before)
            ),
            "sp_entropy_after_mean": float(
                np.mean(entropy_after)
            ),
            "sp_entropy_delta_mean": float(
                np.mean(
                    np.asarray(
                        entropy_after
                    )
                    - np.asarray(
                        entropy_before
                    )
                )
            ),
            **self._split_diagnostics,
        }

        self._write_snapshot(
            split_events,
            dispersions,
            messages,
        )
        self.round += 1
        self.send_message()
