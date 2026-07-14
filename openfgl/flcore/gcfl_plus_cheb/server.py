from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch

from openfgl.flcore.base import BaseServer


TensorState = Dict[str, torch.Tensor]


def clone_state(state: TensorState) -> TensorState:
    return {
        key: value.detach().clone()
        for key, value in state.items()
        if torch.is_tensor(value)
    }


def flatten_state(state: TensorState) -> torch.Tensor:
    parts = [
        value.detach().reshape(-1)
        for value in state.values()
        if torch.is_tensor(value)
    ]
    if not parts:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(parts)


class GCFLPlusChebServer(BaseServer):
    """GCFL+ server using the FedSLA Cheb shared state."""

    def __init__(
        self,
        args,
        global_data,
        data_dir,
        message_pool,
        device,
    ):
        # Fixed topology-skew runs have no server-side global split files.
        self.args = args
        self.global_data = global_data
        self.data_dir = data_dir
        self.message_pool = message_pool
        self.device = device
        self.personalized = True
        self.task = None

        self.num_clients = int(args.num_clients)
        self.round = 0
        self.cluster_indices: List[List[int]] = [
            list(range(self.num_clients))
        ]
        self.gradient_sequences: Dict[int, List[float]] = {
            client_id: [] for client_id in range(self.num_clients)
        }

        self.eps1 = float(getattr(args, "gcfl_eps1", 0.05))
        self.eps2 = float(getattr(args, "gcfl_eps2", 0.1))
        self.sequence_length = int(
            getattr(args, "gcfl_seq_length", 5)
        )
        self.standardize = bool(
            getattr(args, "gcfl_standardize", False)
        )
        # Original GCFL+ condition is round > 20.
        self.split_start = int(
            getattr(args, "gcfl_split_start", 20)
        )

        if self.num_clients < 1:
            raise ValueError("num_clients must be positive")
        if self.sequence_length < 2:
            raise ValueError("gcfl_seq_length must be >= 2")
        if self.eps1 < 0.0 or self.eps2 < 0.0:
            raise ValueError("GCFL thresholds must be non-negative")

        self.global_state: Optional[TensorState] = None
        self.state_by_client: Dict[int, TensorState] = {}
        self.shared_keys: List[str] = []
        self._result_dir = self._build_result_dir()

    def _build_result_dir(self) -> Path:
        root = Path(getattr(self.args, "result_root", "./results"))
        name = str(getattr(self.args, "exp_name", "gcfl_plus_cheb"))
        seed = getattr(self.args, "seed", None)

        if seed is not None:
            suffix = f"_seed_{seed}"
            if not name.endswith(suffix):
                name = f"{name}{suffix}"

        return root / name

    def send_message(self) -> None:
        sampled = [
            int(value)
            for value in self.message_pool.get("sampled_clients", [])
        ]
        mapping = {
            client_id: clone_state(self.state_by_client[client_id])
            for client_id in sampled
            if client_id in self.state_by_client
        }
        representative = (
            {} if self.global_state is None else clone_state(self.global_state)
        )

        self.message_pool["server"] = {
            "round": int(self.round),
            "global_state": representative,
            "global_state_by_client": mapping,
            "cluster_indices": [
                list(cluster) for cluster in self.cluster_indices
            ],
            # Trainer uses this key for download-parameter accounting.
            "weight": representative,
            "backbone": "fedsla_cheb",
        }

    def _collect_messages(self) -> Tuple[List[int], Dict[int, dict]]:
        sampled = [
            int(value)
            for value in self.message_pool.get("sampled_clients", [])
        ]
        expected = set(range(self.num_clients))
        if set(sampled) != expected:
            raise RuntimeError(
                "GCFL+-Cheb requires full client participation"
            )

        messages: Dict[int, dict] = {}
        for client_id in sampled:
            message = self.message_pool.get(f"client_{client_id}", {})
            base = message.get("W", {})
            delta = message.get("dW", {})
            count = int(message.get("num_samples", 0))

            if not base or not delta:
                raise RuntimeError(
                    f"Missing GCFL+-Cheb W/dW from client {client_id}"
                )
            if count <= 0:
                raise RuntimeError(
                    f"Invalid sample count from client {client_id}: {count}"
                )
            if set(base) != set(delta):
                raise RuntimeError(
                    f"W/dW keys differ on client {client_id}"
                )
            messages[client_id] = message

        if not self.shared_keys:
            self.shared_keys = list(messages[sampled[0]]["W"].keys())

        expected_keys = set(self.shared_keys)
        for client_id in sampled:
            if set(messages[client_id]["W"]) != expected_keys:
                raise RuntimeError(
                    f"Shared-state keys differ on client {client_id}"
                )

        return sampled, messages

    @staticmethod
    def _dtw_distance(
        first: Sequence[float],
        second: Sequence[float],
    ) -> float:
        n = len(first)
        m = len(second)
        table = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
        table[0, 0] = 0.0

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(float(first[i - 1]) - float(second[j - 1]))
                table[i, j] = cost + min(
                    table[i - 1, j],
                    table[i, j - 1],
                    table[i - 1, j - 1],
                )

        return float(table[n, m])

    def _prepare_sequence(self, values: Sequence[float]) -> np.ndarray:
        sequence = np.asarray(values, dtype=np.float64)
        if self.standardize:
            std = float(sequence.std())
            if std > 1e-12:
                sequence = (sequence - sequence.mean()) / std
            else:
                sequence = sequence - sequence.mean()
        return sequence

    def _pairwise_distances(self, cluster: Sequence[int]) -> np.ndarray:
        sequences = [
            self._prepare_sequence(
                self.gradient_sequences[int(client_id)][
                    -self.sequence_length:
                ]
            )
            for client_id in cluster
        ]
        size = len(cluster)
        distances = np.zeros((size, size), dtype=np.float64)

        for i in range(size):
            for j in range(i + 1, size):
                value = self._dtw_distance(sequences[i], sequences[j])
                distances[i, j] = value
                distances[j, i] = value

        return distances

    @staticmethod
    def _min_cut(
        distances: np.ndarray,
        cluster: Sequence[int],
    ) -> Optional[Tuple[List[int], List[int]]]:
        size = len(cluster)
        if size < 3:
            return None

        max_distance = float(np.max(distances))
        similarities = max_distance - distances
        graph = nx.Graph()
        graph.add_nodes_from(range(size))

        for i in range(size):
            for j in range(i + 1, size):
                weight = float(max(similarities[i, j], 0.0))
                graph.add_edge(i, j, weight=max(weight, 1e-12))

        _, partition = nx.stoer_wagner(graph, weight="weight")
        first = sorted(int(cluster[index]) for index in partition[0])
        second = sorted(int(cluster[index]) for index in partition[1])

        if not first or not second:
            return None
        return first, second

    def _cluster_update_norms(
        self,
        cluster: Sequence[int],
        messages: Dict[int, dict],
    ) -> Tuple[float, float]:
        vectors = [
            flatten_state(messages[int(client_id)]["dW"])
            for client_id in cluster
        ]
        if not vectors:
            return 0.0, 0.0

        stacked = torch.stack(vectors, dim=0)
        maximum = float(
            torch.linalg.vector_norm(stacked, dim=1).max().item()
        )
        mean_norm = float(
            torch.linalg.vector_norm(torch.mean(stacked, dim=0)).item()
        )
        return mean_norm, maximum

    def _split_clusters(
        self,
        messages: Dict[int, dict],
    ) -> Tuple[List[dict], List[dict]]:
        updated: List[List[int]] = []
        events: List[dict] = []
        diagnostics: List[dict] = []

        for cluster in self.cluster_indices:
            cluster = sorted(int(value) for value in cluster)
            mean_norm, max_norm = self._cluster_update_norms(
                cluster,
                messages,
            )
            ready = (
                self.round > self.split_start
                and len(cluster) > 2
                and all(
                    len(self.gradient_sequences[client_id])
                    >= self.sequence_length
                    for client_id in cluster
                )
            )
            mean_condition = bool(
                mean_norm < self.eps1
            )
            max_condition = bool(
                max_norm > self.eps2
            )
            trigger = bool(
                ready
                and mean_condition
                and max_condition
            )

            diagnostics.append(
                {
                    "cluster": list(cluster),
                    "cluster_size": int(len(cluster)),
                    "mean_update_norm": float(mean_norm),
                    "max_update_norm": float(max_norm),
                    "ready": bool(ready),
                    "mean_condition": bool(mean_condition),
                    "max_condition": bool(max_condition),
                    "trigger": bool(trigger),
                    "eps1": float(self.eps1),
                    "eps2": float(self.eps2),
                }
            )

            partition = None
            if trigger:
                partition = self._min_cut(
                    self._pairwise_distances(cluster),
                    cluster,
                )

            if partition is None:
                updated.append(cluster)
                continue

            first, second = partition
            updated.extend([first, second])
            events.append(
                {
                    "parent": cluster,
                    "first": first,
                    "second": second,
                    "mean_update_norm": float(mean_norm),
                    "max_update_norm": float(max_norm),
                }
            )

        self.cluster_indices = updated
        if events:
            self.gradient_sequences = {
                client_id: []
                for client_id in range(self.num_clients)
            }

        return events, diagnostics

    def _aggregate_cluster_states(
        self,
        messages: Dict[int, dict],
    ) -> Dict[int, TensorState]:
        output: Dict[int, TensorState] = {}

        for cluster in self.cluster_indices:
            total_samples = float(
                sum(
                    int(messages[client_id]["num_samples"])
                    for client_id in cluster
                )
            )
            if total_samples <= 0.0:
                raise RuntimeError("Cluster has no samples")

            average_delta: TensorState = {}
            for key in self.shared_keys:
                accumulator = None
                for client_id in cluster:
                    weight = (
                        float(messages[client_id]["num_samples"])
                        / total_samples
                    )
                    term = messages[client_id]["dW"][key].detach() * weight
                    accumulator = (
                        term.clone()
                        if accumulator is None
                        else accumulator + term
                    )
                average_delta[key] = accumulator

            for client_id in cluster:
                base = messages[client_id]["W"]
                output[client_id] = {
                    key: (base[key].detach() + average_delta[key]).clone()
                    for key in self.shared_keys
                }

        return output

    def _weighted_global_state(
        self,
        messages: Dict[int, dict],
    ) -> TensorState:
        total = float(
            sum(int(message["num_samples"]) for message in messages.values())
        )
        output: TensorState = {}

        for key in self.shared_keys:
            accumulator = None
            for message in messages.values():
                weight = float(message["num_samples"]) / total
                endpoint = message["W"][key] + message["dW"][key]
                term = endpoint.detach() * weight
                accumulator = (
                    term.clone()
                    if accumulator is None
                    else accumulator + term
                )
            output[key] = accumulator

        return output

    def _write_snapshot(
        self,
        split_events: Sequence[dict],
        cluster_diagnostics: Sequence[dict],
    ) -> None:
        self._result_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "round": int(self.round),
            "cluster_indices": [
                list(cluster) for cluster in self.cluster_indices
            ],
            "split_happened": bool(split_events),
            "split_events": list(split_events),
            "cluster_diagnostics": list(cluster_diagnostics),
            "backbone": "fedsla_cheb",
            "eps1": float(self.eps1),
            "eps2": float(self.eps2),
            "sequence_length": int(self.sequence_length),
            "standardize": bool(self.standardize),
            "split_start": int(self.split_start),
        }
        path = self._result_dir / "gcfl_clusters.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    def execute(self) -> None:
        sampled, messages = self._collect_messages()

        for client_id in sampled:
            value = float(messages[client_id]["convGradsNorm"])
            if not math.isfinite(value):
                raise RuntimeError(
                    f"Non-finite GCFL+ gradient norm from client {client_id}"
                )
            self.gradient_sequences[client_id].append(value)

        (
            split_events,
            cluster_diagnostics,
        ) = self._split_clusters(messages)
        self.state_by_client = self._aggregate_cluster_states(messages)
        self.global_state = self._weighted_global_state(messages)
        self._write_snapshot(
            split_events,
            cluster_diagnostics,
        )
        self.round += 1
        self.send_message()
