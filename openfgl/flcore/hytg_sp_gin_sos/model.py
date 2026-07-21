from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch_geometric.nn import global_add_pool

from openfgl.flcore.hytg_sp_gin.model import GraphSpectralReadoutGIN
from openfgl.flcore.hytg_sp_gin_sos.utils import (
    active_count,
    id_to_mask,
    mask_bits,
    mask_to_id,
)


class GraphSparseOrderSpectralGIN(GraphSpectralReadoutGIN):
    """Parent graph spectral readout with a private binary order mask.

    The mask is a buffer rather than a parameter. It is selected on each
    client's disjoint calibration subset and is never uploaded.
    """

    def __init__(
        self,
        input_dim: int,
        hid_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        spectral_order: int = 5,
        spectral_rank: int = 2,
        spectral_max_residual_ratio: float = 1.0,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hid_dim=hid_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            spectral_order=spectral_order,
            spectral_rank=spectral_rank,
            spectral_max_residual_ratio=spectral_max_residual_ratio,
        )
        self.register_buffer(
            "spectral_order_mask",
            torch.ones(spectral_order - 1, dtype=torch.float32),
            persistent=True,
        )

    @property
    def order_count(self) -> int:
        return int(self.spectral_order_mask.numel())

    def set_order_mask(self, mask: Sequence[int | float | bool]) -> None:
        if len(mask) != self.order_count:
            raise ValueError(
                f"Expected {self.order_count} mask entries, got {len(mask)}"
            )
        resolved = torch.tensor(
            [1.0 if float(value) > 0.5 else 0.0 for value in mask],
            dtype=self.spectral_order_mask.dtype,
            device=self.spectral_order_mask.device,
        )
        self.spectral_order_mask.copy_(resolved)

    def set_order_mask_id(self, mask_id: int) -> None:
        self.set_order_mask(id_to_mask(mask_id, self.order_count))

    def order_mask(self) -> torch.Tensor:
        return self.spectral_order_mask.detach().cpu().clone()

    def order_mask_id(self) -> int:
        return mask_to_id(self.spectral_order_mask.detach().cpu().tolist())

    def order_mask_bits(self) -> str:
        return mask_bits(self.spectral_order_mask.detach().cpu().tolist())

    def active_order_count(self) -> int:
        return active_count(self.spectral_order_mask.detach().cpu().tolist())

    def masked_response_matrix(self) -> torch.Tensor:
        mask = self.spectral_order_mask.to(
            device=self.spectral_readout.order_factors.device,
            dtype=self.spectral_readout.order_factors.dtype,
        ).unsqueeze(1)
        return self.spectral_readout.response_matrix() * mask

    def forward(self, data):
        gate_value = self.spectral_gate()
        mask_id = self.order_mask_id()
        full_mask_id = (1 << self.order_count) - 1

        # Preserve the exact parent path for identity and the full baseline.
        if gate_value <= 0.0 or mask_id == full_mask_id:
            return super().forward(data)

        node_embedding = self.encode_nodes(data)
        base_graph_embedding = global_add_pool(node_embedding, data.batch)

        # Empty mask is an exact base branch and avoids unnecessary basis work.
        if mask_id == 0:
            logits = self.classify_graph_embedding(base_graph_embedding)
            return base_graph_embedding, logits

        graph_basis = self.spectral_basis.graph_basis(
            node_embedding,
            data.edge_index,
            data.batch,
        )
        response = self.masked_response_matrix().to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )
        residual = torch.zeros_like(base_graph_embedding)
        for order_index, graph_feature in enumerate(graph_basis[1:]):
            residual = residual + response[order_index] * graph_feature

        with torch.no_grad():
            base_norm = torch.linalg.vector_norm(
                base_graph_embedding.detach().float(), dim=1, keepdim=True
            )
            residual_norm = torch.linalg.vector_norm(
                residual.detach().float(), dim=1, keepdim=True
            )
            allowed = self.spectral_readout.max_residual_ratio * base_norm
            scale = torch.clamp(
                allowed / (residual_norm + self.spectral_readout.eps),
                max=1.0,
            )
        residual = residual * scale.to(
            device=residual.device,
            dtype=residual.dtype,
        )
        gate = self.spectral_readout_gate.to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )
        personalized = base_graph_embedding + gate * residual
        logits = self.classify_graph_embedding(personalized)
        return personalized, logits


def upgrade_model_to_sos(
    model: GraphSpectralReadoutGIN,
) -> GraphSparseOrderSpectralGIN:
    if not isinstance(model, GraphSpectralReadoutGIN):
        raise TypeError("upgrade_model_to_sos expects GraphSpectralReadoutGIN")
    readout = model.spectral_readout
    reference = next(model.parameters())
    cuda_devices = []
    if reference.device.type == "cuda":
        cuda_devices = [
            int(reference.device.index if reference.device.index is not None else 0)
        ]
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        upgraded = GraphSparseOrderSpectralGIN(
            input_dim=int(model.pre[0].in_features),
            hid_dim=int(model.hid_dim),
            output_dim=int(model.readout[0].out_features),
            num_layers=int(model.num_layers),
            dropout=float(model.dropout),
            spectral_order=int(readout.order_count),
            spectral_rank=int(readout.rank),
            spectral_max_residual_ratio=float(readout.max_residual_ratio),
        ).to(device=reference.device, dtype=reference.dtype)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    unsupported_missing = [
        key for key in incompatible.missing_keys if key != "spectral_order_mask"
    ]
    if unsupported_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "SOS model upgrade failed: "
            f"missing={unsupported_missing}, unexpected={incompatible.unexpected_keys}"
        )
    upgraded.set_order_mask([1] * (int(readout.order_count) - 1))
    upgraded.train(model.training)
    return upgraded


__all__ = ["GraphSparseOrderSpectralGIN", "upgrade_model_to_sos"]
