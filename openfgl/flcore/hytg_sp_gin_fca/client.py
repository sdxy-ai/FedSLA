from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.model import ChebyshevGraphBasis
from openfgl.flcore.hytg_sp_gin_fca.utils import (
    finite_vector,
    flatten_vector,
    infer_client_dataset,
    macro_f1,
    normalized_graph_order_energy,
)


class HyTGSPGINFCAClient(HyTGSPGINClient):
    """Simulator-side frequency conflict audit; deployed training is unchanged."""

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(
            args, client_id, data, data_dir, message_pool, device,
        )
        self.fca_mode = os.environ.get("FCA_MODE", "on").strip().lower()
        self.fca_start_round = int(os.environ.get("FCA_START_ROUND", "5"))
        self.fca_every = int(os.environ.get("FCA_EVERY", "5"))
        self.fca_gamma = float(
            os.environ.get("FCA_DIAGNOSTIC_GAMMA", "0.2")
        )
        self.fca_max_batches = int(
            os.environ.get("FCA_MAX_BATCHES", "0")
        )
        self.fca_eps = float(os.environ.get("FCA_EPS", "1e-12"))
        if self.fca_mode not in {"off", "on"}:
            raise ValueError("FCA_MODE must be off or on")
        if self.fca_every < 1 or self.fca_start_round < 0:
            raise ValueError("Invalid FCA schedule")
        if not 0.0 <= self.fca_gamma <= 1.0:
            raise ValueError("FCA_DIAGNOSTIC_GAMMA must be in [0,1]")
        self.fca_dataset = infer_client_dataset(args, client_id)
        self._fca_round = 0
        self._fca_before: Optional[torch.Tensor] = None
        self._fca_trained_delta: Optional[torch.Tensor] = None
        self._fca_profile_rows: List[Dict[str, object]] = []
        self._fca_utility_rows: List[Dict[str, object]] = []
        self._fca_update_rows: List[Dict[str, object]] = []


    def _train_spectral_readout(self, train_loader, gamma_cap: float):
        before = (
            self.task.model.spectral_response_matrix()
            .detach().cpu().clone()
        )
        result = super()._train_spectral_readout(
            train_loader, gamma_cap,
        )
        after = (
            self.task.model.spectral_response_matrix()
            .detach().cpu().clone()
        )
        self._fca_trained_delta = after - before
        return result

    def _should_audit(self) -> bool:
        return (
            self.fca_mode == "on"
            and self.spectral_enabled
            and self._fca_round >= self.fca_start_round
            and self._fca_round % self.fca_every == 0
        )

    def _audit_loader(self):
        train_loader = self._train_loader()
        probe_loader = self._probe_loader(train_loader)
        _, calibration_loader = self._spectral_protocol_loaders(
            train_loader, probe_loader,
        )
        return calibration_loader

    @staticmethod
    def _metrics(labels, predictions, loss_sum: float, count: int):
        if count <= 0:
            return {"loss": 0.0, "macro_f1": 0.0, "accuracy": 0.0}
        y = torch.cat(labels)
        p = torch.cat(predictions)
        return {
            "loss": float(loss_sum / count),
            "macro_f1": float(macro_f1(y, p)),
            "accuracy": float((y == p).float().mean().item()),
        }

    @torch.no_grad()
    def _collect(self, loader) -> None:
        self._fca_profile_rows = []
        self._fca_utility_rows = []
        self._fca_update_rows = []
        if not self._should_audit() or loader is None:
            return

        model = self.task.model
        previous_training = bool(model.training)
        previous_gate = float(model.spectral_gate())
        model.eval()
        order_count = int(self.readout_order - 1)
        raw_builder = ChebyshevGraphBasis(
            order_count=int(self.readout_order)
        )
        raw_rows, hidden_rows = [], []
        names = ["base", "full"]
        names += [f"only_{k}" for k in range(order_count)]
        names += [f"drop_{k}" for k in range(order_count)]
        losses = {name: 0.0 for name in names}
        counts = {name: 0 for name in names}
        labels_all = {name: [] for name in names}
        preds_all = {name: [] for name in names}
        gamma = min(float(self.gamma_max), float(self.fca_gamma))
        response = model.spectral_response_matrix().to(
            device=self.device, dtype=torch.float32,
        )

        try:
            for batch in self._limited_batches(
                loader, self.fca_max_batches,
            ):
                batch = self._batch_to_device(batch)
                labels = batch.y.reshape(-1).long()

                raw_basis = raw_builder.node_basis(
                    batch.x.float(), batch.edge_index,
                )
                raw_rows.append(
                    normalized_graph_order_energy(
                        raw_basis, batch.batch, self.fca_eps,
                    ).cpu()
                )

                node = model.encode_nodes(batch)
                base = global_add_pool(node, batch.batch)
                graph_basis = model.spectral_basis.graph_basis(
                    node, batch.edge_index, batch.batch,
                )
                hidden = torch.stack(
                    [
                        torch.linalg.vector_norm(
                            value.detach().float(), dim=1,
                        )
                        for value in graph_basis
                    ],
                    dim=1,
                )
                hidden = hidden / hidden.sum(
                    dim=1, keepdim=True,
                ).clamp_min(self.fca_eps)
                hidden_rows.append(hidden.cpu())

                contributions = [
                    response[k].to(base) * graph_basis[k + 1]
                    for k in range(order_count)
                ]
                full = torch.stack(contributions).sum(dim=0)
                embeddings = {
                    "base": base,
                    "full": base + gamma * full,
                }
                for k in range(order_count):
                    embeddings[f"only_{k}"] = (
                        base + gamma * contributions[k]
                    )
                    embeddings[f"drop_{k}"] = (
                        base + gamma * (full - contributions[k])
                    )

                for name, embedding in embeddings.items():
                    logits = model.classify_graph_embedding(embedding)
                    losses[name] += float(
                        F.cross_entropy(
                            logits, labels, reduction="sum",
                        ).item()
                    )
                    predictions = torch.argmax(logits, dim=-1)
                    count = int(labels.numel())
                    counts[name] += count
                    labels_all[name].append(labels.detach().cpu())
                    preds_all[name].append(predictions.detach().cpu())
        finally:
            model.set_spectral_gate(previous_gate)
            model.train(previous_training)

        if raw_rows:
            raw_mean = torch.cat(raw_rows).mean(dim=0)
            hidden_mean = torch.cat(hidden_rows).mean(dim=0)
            self._fca_profile_rows.append(
                {
                    "round": int(self._fca_round),
                    "client_id": int(self.client_id),
                    "dataset": self.fca_dataset,
                    "graph_count": int(sum(x.size(0) for x in raw_rows)),
                    **flatten_vector("raw_energy", finite_vector(raw_mean)),
                    **flatten_vector(
                        "hidden_energy", finite_vector(hidden_mean),
                    ),
                }
            )

        metrics = {
            name: self._metrics(
                labels_all[name], preds_all[name],
                losses[name], counts[name],
            )
            for name in names
        }
        base_metrics = metrics["base"]
        full_metrics = metrics["full"]
        self._fca_utility_rows.append(
            {
                "round": int(self._fca_round),
                "client_id": int(self.client_id),
                "dataset": self.fca_dataset,
                "order": -1,
                "mode": "full",
                "diagnostic_gamma": gamma,
                "loss_gain_vs_base": (
                    base_metrics["loss"] - full_metrics["loss"]
                ),
                "macro_f1_gain_vs_base": (
                    full_metrics["macro_f1"]
                    - base_metrics["macro_f1"]
                ),
                "accuracy_gain_vs_base": (
                    full_metrics["accuracy"]
                    - base_metrics["accuracy"]
                ),
                "drop_loss_penalty": 0.0,
                "drop_macro_f1_penalty": 0.0,
                "graph_count": int(counts["base"]),
            }
        )
        for k in range(order_count):
            only = metrics[f"only_{k}"]
            dropped = metrics[f"drop_{k}"]
            self._fca_utility_rows.append(
                {
                    "round": int(self._fca_round),
                    "client_id": int(self.client_id),
                    "dataset": self.fca_dataset,
                    "order": int(k + 1),
                    "mode": "order",
                    "diagnostic_gamma": gamma,
                    "loss_gain_vs_base": (
                        base_metrics["loss"] - only["loss"]
                    ),
                    "macro_f1_gain_vs_base": (
                        only["macro_f1"]
                        - base_metrics["macro_f1"]
                    ),
                    "accuracy_gain_vs_base": (
                        only["accuracy"]
                        - base_metrics["accuracy"]
                    ),
                    "drop_loss_penalty": (
                        dropped["loss"] - full_metrics["loss"]
                    ),
                    "drop_macro_f1_penalty": (
                        full_metrics["macro_f1"]
                        - dropped["macro_f1"]
                    ),
                    "graph_count": int(counts["base"]),
                }
            )

        delta = self._fca_trained_delta
        if delta is not None:
            for k in range(delta.size(0)):
                self._fca_update_rows.append(
                    {
                            "round": int(self._fca_round),
                            "client_id": int(self.client_id),
                            "dataset": self.fca_dataset,
                            "order": int(k + 1),
                            "update_norm": float(
                                torch.linalg.vector_norm(
                                    delta[k].float()
                                ).item()
                            ),
                            **flatten_vector(
                                "update", finite_vector(delta[k]),
                            ),
                        }
                    )

    def execute(self) -> None:
        if self.fca_mode == "off":
            return super().execute()
        self._fca_trained_delta = None
        if self.spectral_enabled:
            self._fca_before = (
                self.task.model.spectral_response_matrix()
                .detach().cpu().clone()
            )
        super().execute()
        self._fca_round = int(
            self.message_pool.get("server", {}).get("round", 0)
        ) + 1
        self._collect(self._audit_loader())

    def send_message(self) -> None:
        super().send_message()
        if self.fca_mode == "off":
            return
        message = self.message_pool[f"client_{self.client_id}"]
        message.update(
            {
                "fca_mode": self.fca_mode,
                "fca_dataset": self.fca_dataset,
                "fca_profile_rows": list(self._fca_profile_rows),
                "fca_utility_rows": list(self._fca_utility_rows),
                "fca_update_rows": list(self._fca_update_rows),
                "fca_diagnostic_only": 1,
                "fca_deployed_extra_upload_params": 0,
            }
        )


__all__ = ["HyTGSPGINFCAClient"]
