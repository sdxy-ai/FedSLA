from __future__ import annotations

import math
from typing import List

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.nn.conv.gcn_conv import gcn_norm


class ProbeGIN(nn.Module):
    """GCFL+-compatible GIN with access to final node representations."""

    def __init__(
        self,
        input_dim: int,
        hid_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if hid_dim <= 0:
            raise ValueError("hid_dim must be positive")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")

        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.hid_dim = int(hid_dim)

        self.pre = nn.Sequential(
            nn.Linear(input_dim, hid_dim)
        )
        self.graph_convs = nn.ModuleList()

        # Registration deliberately mirrors the GCFL+ GIN implementation.
        self.nn1 = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, hid_dim),
        )
        self.graph_convs.append(
            GINConv(self.nn1)
        )

        for _ in range(self.num_layers - 1):
            self.nnk = nn.Sequential(
                nn.Linear(hid_dim, hid_dim),
                nn.ReLU(),
                nn.Linear(hid_dim, hid_dim),
            )
            self.graph_convs.append(
                GINConv(self.nnk)
            )

        self.post = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(hid_dim, output_dim)
        )

    def encode_nodes(self, data) -> torch.Tensor:
        x = self.pre(data.x)

        for conv in self.graph_convs:
            x = conv(
                x,
                data.edge_index,
            )
            x = F.relu(x)
            x = F.dropout(
                x,
                self.dropout,
                training=self.training,
            )

        return x

    def classify_graph_embedding(
        self,
        graph_embedding: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.post(graph_embedding)
        logits = F.dropout(
            logits,
            self.dropout,
            training=self.training,
        )
        return self.readout(logits)

    def forward(self, data):
        node_embedding = self.encode_nodes(data)
        graph_embedding = global_add_pool(
            node_embedding,
            data.batch,
        )
        logits = self.classify_graph_embedding(
            graph_embedding
        )
        return graph_embedding, logits


class ChebyshevGraphBasis(nn.Module):
    """Parameter-free node and graph Chebyshev basis builder.

    With normalized Laplacian L and lambda_max=2,

        L_tilde = 2L/lambda_max - I
                = L - I
                = -D^{-1/2} A D^{-1/2}.

    For a mini-batch of disjoint graphs, one sparse multiplication computes
    L_tilde X for all graphs. Each node-level Chebyshev basis is pooled
    separately, preventing cancellation that can occur when node residuals are
    combined before graph pooling.
    """

    def __init__(
        self,
        order_count: int = 5,
    ) -> None:
        super().__init__()

        if order_count < 2:
            raise ValueError(
                "order_count must be at least 2"
            )

        self.order_count = int(order_count)

    @staticmethod
    def scaled_laplacian_multiply(
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = int(x.size(0))

        if num_nodes == 0:
            return x

        if edge_index.numel() == 0:
            return torch.zeros_like(x)

        normalized_edge_index, edge_weight = gcn_norm(
            edge_index=edge_index,
            edge_weight=None,
            num_nodes=num_nodes,
            improved=False,
            add_self_loops=False,
            flow="source_to_target",
            dtype=x.dtype,
        )

        source = normalized_edge_index[0]
        target = normalized_edge_index[1]

        sparse_index = torch.stack(
            [target, source],
            dim=0,
        )
        normalized_adjacency = torch.sparse_coo_tensor(
            indices=sparse_index,
            values=edge_weight,
            size=(num_nodes, num_nodes),
            device=x.device,
            dtype=x.dtype,
        ).coalesce()

        return -torch.sparse.mm(
            normalized_adjacency,
            x,
        )

    def node_basis(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> List[torch.Tensor]:
        basis: List[torch.Tensor] = [x]

        first = self.scaled_laplacian_multiply(
            x,
            edge_index,
        )
        basis.append(first)

        for _ in range(2, self.order_count):
            current = (
                2.0
                * self.scaled_laplacian_multiply(
                    basis[-1],
                    edge_index,
                )
                - basis[-2]
            )
            basis.append(current)

        return basis

    def graph_basis(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> List[torch.Tensor]:
        return [
            global_add_pool(
                value,
                batch,
            )
            for value in self.node_basis(
                x,
                edge_index,
            )
        ]


class PrivateLowRankGraphSpectralReadout(nn.Module):
    """Client-private graph-level multiscale low-rank spectral readout.

    For pooled Chebyshev features g_k in R^d, k=1,...,K-1, learn

        C = tanh(UV),   C in R^{(K-1) x d},

    and form

        r = sum_k C_k elementwise-multiply g_k.

    U is initialized with a deterministic DCT-like basis and V is initialized
    to zero. Hence C=0 and the module is an exact no-op initially, while V has
    a non-zero first-step gradient. No random number is consumed by the private
    module initialization.

    Parameter count:
        (K-1) * rank + rank * hidden_dim.
    """

    def __init__(
        self,
        hidden_dim: int,
        order_count: int = 5,
        rank: int = 2,
        max_residual_ratio: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError(
                "hidden_dim must be positive"
            )
        if order_count < 2:
            raise ValueError(
                "order_count must be at least 2"
            )
        if rank <= 0:
            raise ValueError(
                "rank must be positive"
            )
        if rank > min(
            order_count - 1,
            hidden_dim,
        ):
            raise ValueError(
                "rank must not exceed min(K-1, hidden_dim)"
            )
        if max_residual_ratio <= 0.0:
            raise ValueError(
                "max_residual_ratio must be positive"
            )
        if eps <= 0.0:
            raise ValueError(
                "eps must be positive"
            )

        self.hidden_dim = int(hidden_dim)
        self.order_count = int(order_count)
        self.rank = int(rank)
        self.max_residual_ratio = float(
            max_residual_ratio
        )
        self.eps = float(eps)

        order_count_without_identity = (
            self.order_count - 1
        )

        # Deterministic orthonormal DCT-II-like initialization.
        order_index = torch.arange(
            order_count_without_identity,
            dtype=torch.float32,
        ).unsqueeze(1)
        rank_index = torch.arange(
            self.rank,
            dtype=torch.float32,
        ).unsqueeze(0)

        template = torch.cos(
            math.pi
            * (order_index + 0.5)
            * rank_index
            / float(order_count_without_identity)
        )
        template[:, 0] *= math.sqrt(
            1.0 / order_count_without_identity
        )

        if self.rank > 1:
            template[:, 1:] *= math.sqrt(
                2.0 / order_count_without_identity
            )

        self.order_factors = nn.Parameter(
            template
        )
        self.channel_factors = nn.Parameter(
            torch.zeros(
                self.rank,
                self.hidden_dim,
                dtype=torch.float32,
            )
        )

    def response_matrix(self) -> torch.Tensor:
        return torch.tanh(
            self.order_factors
            @ self.channel_factors
        )

    def parameter_count(self) -> int:
        return int(
            self.order_factors.numel()
            + self.channel_factors.numel()
        )

    def parameter_norm(self) -> float:
        flat = torch.cat(
            [
                self.order_factors.detach().float().reshape(-1),
                self.channel_factors.detach().float().reshape(-1),
            ],
            dim=0,
        )
        return float(
            torch.linalg.vector_norm(flat).item()
        )

    def response_norm(self) -> float:
        return float(
            torch.linalg.vector_norm(
                self.response_matrix()
                .detach()
                .float()
            ).item()
        )

    def order_response_norms(
        self,
    ) -> torch.Tensor:
        return torch.linalg.vector_norm(
            self.response_matrix()
            .detach()
            .float(),
            dim=1,
        )

    def forward(
        self,
        base_graph_embedding: torch.Tensor,
        higher_order_graph_embeddings: List[
            torch.Tensor
        ],
    ) -> torch.Tensor:
        if len(
            higher_order_graph_embeddings
        ) != self.order_count - 1:
            raise ValueError(
                "Unexpected number of graph spectral orders"
            )

        response = self.response_matrix().to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )

        residual = torch.zeros_like(
            base_graph_embedding
        )

        for order_index, graph_feature in enumerate(
            higher_order_graph_embeddings
        ):
            residual = (
                residual
                + response[order_index]
                * graph_feature
            )

        # Per-graph norm cap. This preserves client-specific direction while
        # bounding the correction relative to the base graph representation.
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
                self.max_residual_ratio
                * base_norm
            )
            scale = torch.clamp(
                allowed
                / (residual_norm + self.eps),
                max=1.0,
            )

        return residual * scale.to(
            device=residual.device,
            dtype=residual.dtype,
        )


class GraphSpectralReadoutGIN(ProbeGIN):
    """Single global GIN plus client-private graph spectral readout."""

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
        )

        self.spectral_basis = ChebyshevGraphBasis(
            order_count=spectral_order
        )
        self.spectral_readout = (
            PrivateLowRankGraphSpectralReadout(
                hidden_dim=hid_dim,
                order_count=spectral_order,
                rank=spectral_rank,
                max_residual_ratio=(
                    spectral_max_residual_ratio
                ),
            )
        )

        self.register_buffer(
            "spectral_readout_gate",
            torch.tensor(
                0.0,
                dtype=torch.float32,
            ),
            persistent=True,
        )

    def set_spectral_gate(
        self,
        value: float,
    ) -> None:
        resolved = float(
            min(
                1.0,
                max(0.0, value),
            )
        )
        self.spectral_readout_gate.fill_(
            resolved
        )

    def spectral_gate(self) -> float:
        return float(
            self.spectral_readout_gate.item()
        )

    def spectral_parameter_names(
        self,
    ) -> List[str]:
        return [
            name
            for name, _ in self.named_parameters()
            if name.startswith(
                "spectral_readout."
            )
        ]

    def spectral_parameter_count(self) -> int:
        return int(
            self.spectral_readout.parameter_count()
        )

    def spectral_parameter_norm(self) -> float:
        return float(
            self.spectral_readout.parameter_norm()
        )

    def spectral_response_norm(self) -> float:
        return float(
            self.spectral_readout.response_norm()
        )

    def spectral_order_response_norms(
        self,
    ) -> torch.Tensor:
        return (
            self.spectral_readout
            .order_response_norms()
            .clone()
        )

    def spectral_response_matrix(
        self,
    ) -> torch.Tensor:
        return (
            self.spectral_readout
            .response_matrix()
            .detach()
            .float()
            .clone()
        )

    # Compatibility aliases used by older trainer diagnostics.
    def set_adapter_gate(
        self,
        value: float,
    ) -> None:
        self.set_spectral_gate(value)

    def adapter_gate(self) -> float:
        return self.spectral_gate()

    def adapter_parameter_count(self) -> int:
        return self.spectral_parameter_count()

    def adapter_parameter_norm(self) -> float:
        return self.spectral_parameter_norm()

    def forward(self, data):
        node_embedding = self.encode_nodes(data)
        base_graph_embedding = global_add_pool(
            node_embedding,
            data.batch,
        )

        gate_value = self.spectral_gate()

        # Critical identity rule: do not build the spectral basis at gate zero.
        # The base forward path and RNG consumption remain exactly ProbeGIN.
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
        residual = self.spectral_readout(
            base_graph_embedding=graph_basis[0],
            higher_order_graph_embeddings=(
                graph_basis[1:]
            ),
        )
        gate = self.spectral_readout_gate.to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )
        personalized_graph_embedding = (
            base_graph_embedding
            + gate * residual
        )
        logits = self.classify_graph_embedding(
            personalized_graph_embedding
        )
        return personalized_graph_embedding, logits


# Backward-compatible alias for external imports that used the v1.9 name.
SpectralCalibrationGIN = GraphSpectralReadoutGIN
