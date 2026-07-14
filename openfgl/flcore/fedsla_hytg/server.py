from __future__ import annotations

import json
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


class FedSLAHyTGServer(BaseServer):
    """Hierarchical temporal clustering server for FedSLA-HyTG v1."""

    def __init__(
        self,
        args,
        global_data,
        data_dir,
        message_pool,
        device,
    ):
        # Do not call BaseServer.__init__ here.
        #
        # BaseServer creates a global GraphClsTask and attempts to load
        # glb_train_0.pkl / glb_val_0.pkl / glb_test_0.pkl. These global
        # split files are unavailable in the fixed topology-skew setup.
        #
        # HyTG is personalized and evaluates client models on local data,
        # so the server does not require a global task or server model.
        self.args = args
        self.global_data = global_data
        self.data_dir = data_dir
        self.message_pool = message_pool
        self.device = device
        self.personalized = True
        self.task = None

        self.round = 0
        self.global_state: Optional[
            Dict[str, torch.Tensor]
        ] = None
        self.global_state_by_client: Dict[
            int,
            Dict[str, torch.Tensor],
        ] = {}
        self.last_sent_state_by_client: Dict[
            int,
            Dict[str, torch.Tensor],
        ] = {}

        self.num_clients = int(args.num_clients)
        self.cluster_indices: List[List[int]] = [
            list(range(self.num_clients))
        ]
        self.signature_history: Dict[
            int,
            List[torch.Tensor],
        ] = {
            client_id: []
            for client_id in range(self.num_clients)
        }

        self.seq_length = int(
            getattr(args, "hytg_seq_length", 5)
        )
        self.split_start = int(
            getattr(args, "hytg_split_start", 5)
        )
        self.split_dispersion = float(
            getattr(args, "hytg_split_dispersion", 0.35)
        )
        self.split_gain_min = float(
            getattr(
                args,
                "hytg_split_gain_min",
                0.10,
            )
        )
        self.min_cluster_size = int(
            getattr(args, "hytg_min_cluster_size", 2)
        )
        self.max_clusters = int(
            getattr(args, "hytg_max_clusters", 5)
        )
        self.standardize = bool(
            getattr(args, "hytg_standardize", False)
        )
        self.agg_weight = str(
            getattr(args, "agg_weight", "sample")
        ).strip().lower()

        if self.seq_length < 2:
            raise ValueError(
                "hytg_seq_length must be >= 2"
            )
        if self.split_start < 0:
            raise ValueError(
                "hytg_split_start must be non-negative"
            )
        if not 0.0 <= self.split_dispersion <= 1.0:
            raise ValueError(
                "hytg_split_dispersion must be in [0,1]"
            )
        if self.min_cluster_size < 1:
            raise ValueError(
                "hytg_min_cluster_size must be positive"
            )
        if self.max_clusters < 1:
            raise ValueError(
                "hytg_max_clusters must be positive"
            )

        if not 0.0 <= self.split_gain_min <= 1.0:
            raise ValueError(
                "hytg_split_gain_min must be in [0,1]"
            )
        self.hytg_split_diagnostics = {
            "hytg_split_candidate_count": 0.0,
            "hytg_split_rejected_count": 0.0,
            "hytg_split_gain_mean": 0.0,
            "hytg_split_gain_min_required": float(
                self.split_gain_min
            ),
        }
        self.hytg_rejected_splits = []

        self.hytg_summary = self._empty_summary()
        self._result_dir = self._build_result_dir()

    def _build_result_dir(self) -> Path:
        root = Path(
            getattr(self.args, "result_root", "./results")
        )
        name = str(
            getattr(self.args, "exp_name", "fedsla_hytg")
        )

        # run_exp.py normally appends "_seed_<seed>" to exp_name.
        # Avoid appending the same seed suffix a second time.
        seed = getattr(self.args, "seed", None)
        if seed is not None:
            suffix = f"_seed_{seed}"
            if not name.endswith(suffix):
                name = f"{name}{suffix}"

        return root / name

    def _empty_summary(self) -> Dict[str, float]:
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
            "hytg_dispersion_mean": 0.0,
            "hytg_dispersion_max": 0.0,
            "hytg_update_norm_mean": 0.0,
            "hytg_update_norm_max": 0.0,
            "hytg_adapter_scale_mean": 0.0,
            "hytg_adapter_active_ratio": 0.0,
            "hytg_adapter_eligible_ratio": 0.0,
            "hytg_signature_dim": 0.0,
        }

    def send_message(self):
        sampled = [
            int(value)
            for value in self.message_pool.get(
                "sampled_clients",
                [],
            )
        ]

        if self.global_state_by_client:
            state_by_client = {
                client_id: clone_state(
                    self.global_state_by_client[client_id]
                )
                for client_id in sampled
                if client_id
                in self.global_state_by_client
            }
        elif self.global_state is not None:
            state_by_client = {
                client_id: clone_state(self.global_state)
                for client_id in sampled
            }
        else:
            state_by_client = {}

        self.last_sent_state_by_client = {
            client_id: clone_state(state)
            for client_id, state
            in state_by_client.items()
        }

        self.message_pool["server"] = {
            "round": int(self.round),
            "global_state": (
                {}
                if self.global_state is None
                else clone_state(self.global_state)
            ),
            "global_state_by_client": state_by_client,
            "cluster_indices": [
                list(cluster)
                for cluster in self.cluster_indices
            ],
            "hytg_summary": dict(self.hytg_summary),
            # Trainer compatibility: custom scalar summaries are
            # exposed through the existing server-summary channel.
            "supa_summary": dict(self.hytg_summary),
        }

    def _collect_messages(self):
        sampled = [
            int(value)
            for value in self.message_pool[
                "sampled_clients"
            ]
        ]
        if len(sampled) != self.num_clients:
            raise RuntimeError(
                "FedSLA-HyTG v1 requires full participation "
                "(--client_frac 1.0)"
            )

        messages = {}
        for client_id in sampled:
            message = self.message_pool.get(
                f"client_{client_id}",
                {},
            )
            state = message.get("global_state", {})
            count = int(message.get("num_samples", 0))
            if not state or count <= 0:
                raise RuntimeError(
                    f"Missing HyTG state for client {client_id}"
                )
            messages[client_id] = message
        return sampled, messages

    def _append_signatures(self, messages):
        signature_dim = 0
        for client_id, message in messages.items():
            signature = message.get("hytg_signature")
            if signature is None:
                continue
            value = torch.as_tensor(
                signature,
                dtype=torch.float32,
            ).detach().cpu().reshape(-1)
            if value.numel() == 0:
                continue
            if not torch.isfinite(value).all():
                raise RuntimeError(
                    f"Non-finite HyTG signature: client {client_id}"
                )
            self.signature_history[client_id].append(value)
            self.signature_history[client_id] = (
                self.signature_history[client_id][
                    -self.seq_length:
                ]
            )
            signature_dim = max(
                signature_dim,
                int(value.numel()),
            )
        return signature_dim

    def _cluster_deltas(
        self,
        cluster: Sequence[int],
        messages,
    ) -> Tuple[List[torch.Tensor], List[int]]:
        deltas = []
        counts = []
        for client_id in cluster:
            state = messages[client_id]["global_state"]
            reference = self.last_sent_state_by_client.get(
                int(client_id)
            )
            delta = flatten_state_delta(
                state,
                reference,
            )
            if delta.numel() > 0:
                deltas.append(delta)
                counts.append(
                    int(
                        messages[client_id][
                            "num_samples"
                        ]
                    )
                )
        return deltas, counts

    def _can_split(
        self,
        cluster: Sequence[int],
    ) -> bool:
        return (
            self.round >= self.split_start
            and len(cluster)
            >= 2 * self.min_cluster_size
            and all(
                len(self.signature_history[int(client_id)])
                >= self.seq_length
                for client_id in cluster
            )
        )

    def _split_clusters(self, messages):
        available_splits = max(
            0,
            self.max_clusters
            - len(self.cluster_indices),
        )
        new_clusters: List[List[int]] = []
        split_events = []
        dispersions = []

        candidate_count = 0
        rejected_count = 0
        accepted_gains: List[float] = []
        rejected_records = []

        for cluster in self.cluster_indices:
            cluster = sorted(
                int(value)
                for value in cluster
            )
            deltas, counts = self._cluster_deltas(
                cluster,
                messages,
            )
            parent_dispersion = update_dispersion(
                deltas,
                counts,
            )
            dispersions.append(parent_dispersion)

            candidate_split = None
            if (
                available_splits > 0
                and self._can_split(cluster)
                and parent_dispersion
                >= self.split_dispersion
            ):
                distances = pairwise_dtw(
                    cluster,
                    self.signature_history,
                    sequence_length=self.seq_length,
                    standardize=self.standardize,
                )
                candidate_split = split_cluster_min_cut(
                    cluster,
                    distances,
                    min_cluster_size=self.min_cluster_size,
                )

            if candidate_split is None:
                new_clusters.append(cluster)
                continue

            candidate_count += 1
            first, second = candidate_split

            child_dispersions = []
            child_weights = []
            for child in [first, second]:
                child_deltas, child_counts = (
                    self._cluster_deltas(
                        child,
                        messages,
                    )
                )
                child_dispersions.append(
                    update_dispersion(
                        child_deltas,
                        child_counts,
                    )
                )
                child_weights.append(
                    float(
                        sum(
                            int(
                                messages[client_id][
                                    "num_samples"
                                ]
                            )
                            for client_id in child
                        )
                    )
                )

            total_weight = float(
                sum(child_weights)
            )
            if total_weight <= 0.0:
                weighted_child_dispersion = float(
                    parent_dispersion
                )
            else:
                weighted_child_dispersion = float(
                    sum(
                        weight * value
                        for weight, value in zip(
                            child_weights,
                            child_dispersions,
                        )
                    )
                    / total_weight
                )

            absolute_gain = float(
                parent_dispersion
                - weighted_child_dispersion
            )
            relative_gain = float(
                absolute_gain
                / max(parent_dispersion, 1e-12)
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
                    for value in child_dispersions
                ],
                "weighted_child_dispersion": float(
                    weighted_child_dispersion
                ),
                "split_gain": float(
                    relative_gain
                ),
                "required_gain": float(
                    self.split_gain_min
                ),
            }

            if relative_gain < self.split_gain_min:
                rejected_count += 1
                rejected_records.append(event)
                new_clusters.append(cluster)

                # Require a fresh temporal window before reconsidering
                # the same rejected split.
                for client_id in cluster:
                    self.signature_history[
                        client_id
                    ] = []
                continue

            new_clusters.extend(
                [first, second]
            )
            available_splits -= 1
            accepted_gains.append(relative_gain)
            split_events.append(event)

            # Require a fresh temporal window before splitting either
            # child cluster again.
            for client_id in cluster:
                self.signature_history[
                    client_id
                ] = []

        self.cluster_indices = new_clusters
        self.hytg_split_diagnostics = {
            "hytg_split_candidate_count": float(
                candidate_count
            ),
            "hytg_split_rejected_count": float(
                rejected_count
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
        self.hytg_rejected_splits = (
            rejected_records
        )
        return split_events, dispersions



    def _aggregate_clusters(self, messages):
        state_by_client = {}
        for cluster in self.cluster_indices:
            states = [
                messages[client_id]["global_state"]
                for client_id in cluster
            ]
            counts = [
                int(
                    messages[client_id]["num_samples"]
                )
                for client_id in cluster
            ]
            cluster_state = weighted_average_states(
                states,
                counts,
                mode=self.agg_weight,
            )
            for client_id in cluster:
                state_by_client[int(client_id)] = clone_state(
                    cluster_state
                )
        return state_by_client

    def _write_snapshot(
        self,
        split_events,
        dispersions,
    ):
        self._result_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        record = {
            "round": int(self.round),
            "cluster_indices": [
                list(cluster)
                for cluster in self.cluster_indices
            ],
            "split_events": split_events,
            "dispersions": [
                float(value)
                for value in dispersions
            ],
            "summary": dict(self.hytg_summary),
        }
        record["rejected_splits"] = list(
            self.hytg_rejected_splits
        )
        record["split_diagnostics"] = dict(
            self.hytg_split_diagnostics
        )
        path = self._result_dir / "hytg_clusters.jsonl"
        with path.open(
            "a",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    def execute(self):
        sampled, messages = self._collect_messages()
        signature_dim = self._append_signatures(
            messages
        )

        split_events, dispersions = (
            self._split_clusters(messages)
        )
        state_by_client = self._aggregate_clusters(
            messages
        )

        all_states = [
            messages[client_id]["global_state"]
            for client_id in sampled
        ]
        all_counts = [
            int(messages[client_id]["num_samples"])
            for client_id in sampled
        ]
        self.global_state = weighted_average_states(
            all_states,
            all_counts,
            mode=self.agg_weight,
        )
        self.global_state_by_client = state_by_client

        update_norms = [
            float(
                messages[client_id].get(
                    "hytg_update_norm",
                    0.0,
                )
            )
            for client_id in sampled
        ]
        adapter_scales = [
            float(
                messages[client_id].get(
                    "hytg_effective_adapter_scale",
                    0.0
                    if messages[client_id].get(
                        "hytg_mode"
                    ) == "cluster_only"
                    else messages[client_id].get(
                        "adapter_gate",
                        0.0,
                    ),
                )
            )
            for client_id in sampled
        ]
        adapter_eligible = [
            float(
                messages[client_id].get(
                    "hytg_adapter_eligible",
                    0.0,
                )
            )
            for client_id in sampled
        ]
        sizes = [
            len(cluster)
            for cluster in self.cluster_indices
        ]

        self.hytg_summary = {
            "hytg_cluster_count": float(
                len(self.cluster_indices)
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
                np.mean(adapter_scales)
            ),
            "hytg_adapter_active_ratio": float(
                np.mean(
                    [
                        value > 1e-12
                        for value in adapter_scales
                    ]
                )
            ),
            "hytg_adapter_eligible_ratio": float(
                np.mean(adapter_eligible)
            ),
            "hytg_signature_dim": float(
                signature_dim
            ),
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
                client_id: clone_state(state)
                for client_id, state
                in self.global_state_by_client.items()
            },
            "cluster_indices": [
                list(cluster)
                for cluster in self.cluster_indices
            ],
            "hytg_summary": dict(self.hytg_summary),
            "supa_summary": dict(self.hytg_summary),
        }