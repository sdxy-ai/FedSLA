from __future__ import annotations

from typing import List

import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from openfgl.flcore.hytg_sp_gin.model import GraphSpectralReadoutGIN


class GraphConsensusResidualGIN(GraphSpectralReadoutGIN):
    """Global frequency consensus plus client-private low-rank residual."""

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
        private_scale: float = 1.0,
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
        if private_scale < 0.0:
            raise ValueError("private_scale must be non-negative")
        self.private_scale = float(private_scale)
        self.spectral_consensus = nn.Parameter(
            torch.zeros(
                spectral_order - 1,
                hid_dim,
                dtype=torch.float32,
            )
        )

    def consensus_response_matrix(self) -> torch.Tensor:
        return torch.tanh(self.spectral_consensus)

    def private_response_matrix(self) -> torch.Tensor:
        return self.spectral_readout.response_matrix()

    def combined_response_matrix(self) -> torch.Tensor:
        return (
            self.consensus_response_matrix()
            + self.private_scale * self.private_response_matrix()
        )

    def spectral_parameter_names(self) -> List[str]:
        return [
            name
            for name, _ in self.named_parameters()
            if name == "spectral_consensus"
            or name.startswith("spectral_readout.")
        ]

    def spectral_parameter_count(self) -> int:
        active = set(self.spectral_parameter_names())
        return int(
            sum(
                parameter.numel()
                for name, parameter in self.named_parameters()
                if name in active
            )
        )

    def spectral_parameter_norm(self) -> float:
        active = set(self.spectral_parameter_names())
        values = [
            parameter.detach().float().reshape(-1)
            for name, parameter in self.named_parameters()
            if name in active
        ]
        return (
            float(torch.linalg.vector_norm(torch.cat(values)).item())
            if values
            else 0.0
        )

    def spectral_response_norm(self) -> float:
        return float(
            torch.linalg.vector_norm(
                self.combined_response_matrix().detach().float()
            ).item()
        )

    def spectral_order_response_norms(self) -> torch.Tensor:
        return torch.linalg.vector_norm(
            self.combined_response_matrix().detach().float(),
            dim=1,
        )

    def spectral_response_matrix(self) -> torch.Tensor:
        return (
            self.combined_response_matrix()
            .detach()
            .float()
            .clone()
        )

    def forward(self, data):
        node_embedding = self.encode_nodes(data)
        base_graph_embedding = global_add_pool(
            node_embedding, data.batch,
        )
        gate_value = self.spectral_gate()
        if gate_value <= 0.0:
            logits = self.classify_graph_embedding(
                base_graph_embedding
            )
            return base_graph_embedding, logits

        graph_basis = self.spectral_basis.graph_basis(
            node_embedding,
            data.edge_index,
            data.batch,
        )
        response = self.combined_response_matrix().to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )
        residual = torch.zeros_like(base_graph_embedding)
        for order, graph_feature in enumerate(graph_basis[1:]):
            residual = residual + response[order] * graph_feature

        with torch.no_grad():
            base_norm = torch.linalg.vector_norm(
                base_graph_embedding.detach().float(),
                dim=1,
                keepdim=True,
            )
            residual_norm = torch.linalg.vector_norm(
                residual.detach().float(),
                dim=1,
                keepdim=True,
            )
            allowed = (
                self.spectral_readout.max_residual_ratio
                * base_norm
            )
            scale = torch.clamp(
                allowed
                / (
                    residual_norm
                    + self.spectral_readout.eps
                ),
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


def upgrade_model_to_fcr(
    model: GraphSpectralReadoutGIN,
    private_scale: float,
) -> GraphConsensusResidualGIN:
    if not isinstance(model, GraphSpectralReadoutGIN):
        raise TypeError(
            "upgrade_model_to_fcr expects GraphSpectralReadoutGIN"
        )
    readout = model.spectral_readout
    reference = next(model.parameters())
    cuda_devices = []
    if reference.device.type == "cuda":
        cuda_devices = [
            int(
                reference.device.index
                if reference.device.index is not None
                else 0
            )
        ]
    with torch.random.fork_rng(
        devices=cuda_devices,
        enabled=True,
    ):
        upgraded = GraphConsensusResidualGIN(
            input_dim=int(model.pre[0].in_features),
            hid_dim=int(model.hid_dim),
            output_dim=int(model.readout[0].out_features),
            num_layers=int(model.num_layers),
            dropout=float(model.dropout),
            spectral_order=int(readout.order_count),
            spectral_rank=int(readout.rank),
            spectral_max_residual_ratio=float(
                readout.max_residual_ratio
            ),
            private_scale=private_scale,
        ).to(
            device=reference.device,
            dtype=reference.dtype,
        )
    incompatible = upgraded.load_state_dict(
        model.state_dict(),
        strict=False,
    )
    unsupported_missing = [
        key
        for key in incompatible.missing_keys
        if key != "spectral_consensus"
    ]
    if unsupported_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "FCR model upgrade failed: "
            f"missing={unsupported_missing}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    upgraded.train(model.training)
    return upgraded


__all__ = [
    "GraphConsensusResidualGIN",
    "upgrade_model_to_fcr",
]
