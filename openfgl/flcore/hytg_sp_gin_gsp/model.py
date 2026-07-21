from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from openfgl.flcore.hytg_sp_gin.model import (
    GraphSpectralReadoutGIN,
    PrivateLowRankGraphSpectralReadout,
)
from openfgl.flcore.hytg_sp_gin_gsp.gsp_utils import (
    graph_structure_statistics,
    instance_spectral_fingerprint,
)


class GraphConditionedSpectralReadout(
    PrivateLowRankGraphSpectralReadout
):
    """Client-private base response plus graph-conditioned low-rank experts.

    The parent client response is ``tanh(UV)``. GSP augments its raw response
    for graph ``n`` with a private mixture of low-rank expert residuals:

        C_n = tanh(UV + rho * sum_m pi_nm A_m B_m).

    The fingerprint, router, and experts never leave the client. Expert channel
    factors are zero initialized, so construction is initially an exact parent
    response despite non-uniform router weights.
    """

    def __init__(
        self,
        hidden_dim: int,
        order_count: int = 5,
        rank: int = 2,
        max_residual_ratio: float = 1.0,
        eps: float = 1e-12,
        *,
        num_experts: int = 3,
        expert_rank: int = 1,
        router_hidden_dim: int = 16,
        expert_strength: float = 0.25,
        router_temperature: float = 0.5,
        router_mode: str = "spectral",
        detach_fingerprint: bool = True,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            order_count=order_count,
            rank=rank,
            max_residual_ratio=max_residual_ratio,
            eps=eps,
        )
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        if expert_rank < 1:
            raise ValueError("expert_rank must be positive")
        if expert_rank > min(order_count - 1, hidden_dim):
            raise ValueError("expert_rank is too large")
        if router_hidden_dim < 1:
            raise ValueError("router_hidden_dim must be positive")
        if expert_strength < 0.0:
            raise ValueError("expert_strength must be non-negative")
        if router_temperature <= 0.0:
            raise ValueError("router_temperature must be positive")
        if router_mode not in {"spectral", "structure", "uniform"}:
            raise ValueError(
                "router_mode must be spectral, structure, or uniform"
            )

        self.num_experts = int(num_experts)
        self.expert_rank = int(expert_rank)
        self.router_hidden_dim = int(router_hidden_dim)
        self.expert_strength = float(expert_strength)
        self.router_temperature = float(router_temperature)
        self.router_mode = str(router_mode)
        self.detach_fingerprint = bool(detach_fingerprint)
        # K-1 normalized order energies + entropy + relative higher-order
        # energy + log graph size + log mean degree.
        self.fingerprint_dim = int(order_count - 1 + 4)
        self.instance_enabled = True

        order_indices = torch.arange(
            order_count - 1,
            dtype=torch.float32,
        ).view(1, order_count - 1, 1)
        rank_indices = torch.arange(
            expert_rank,
            dtype=torch.float32,
        ).view(1, 1, expert_rank)
        expert_indices = torch.arange(
            num_experts,
            dtype=torch.float32,
        ).view(num_experts, 1, 1)
        phase = expert_indices * math.pi / float(max(1, num_experts))
        template = torch.cos(
            math.pi
            * (order_indices + 0.5)
            * (rank_indices + 1.0)
            / float(order_count - 1)
            + phase
        )
        template = template / torch.linalg.vector_norm(
            template,
            dim=1,
            keepdim=True,
        ).clamp_min(eps)

        self.expert_order_factors = nn.Parameter(template)
        self.expert_channel_factors = nn.Parameter(
            torch.zeros(
                num_experts,
                expert_rank,
                hidden_dim,
                dtype=torch.float32,
            )
        )
        self.router = nn.Sequential(
            nn.Linear(self.fingerprint_dim, router_hidden_dim),
            nn.Tanh(),
            nn.Linear(router_hidden_dim, num_experts),
        )
        self._initialize_router_deterministically()
        self._last_details: Dict[str, torch.Tensor] = {}

    def _initialize_router_deterministically(self) -> None:
        """Avoid consuming RNG while providing non-degenerate initial routes."""
        with torch.no_grad():
            first = self.router[0]
            second = self.router[2]

            row = torch.arange(
                first.out_features,
                dtype=first.weight.dtype,
            ).unsqueeze(1)
            column = torch.arange(
                first.in_features,
                dtype=first.weight.dtype,
            ).unsqueeze(0)
            first.weight.copy_(
                0.15
                * torch.sin((row + 1.0) * (column + 1.0))
                / math.sqrt(float(first.in_features))
            )
            first.bias.zero_()

            row2 = torch.arange(
                second.out_features,
                dtype=second.weight.dtype,
            ).unsqueeze(1)
            column2 = torch.arange(
                second.in_features,
                dtype=second.weight.dtype,
            ).unsqueeze(0)
            second.weight.copy_(
                0.15
                * torch.cos((row2 + 1.0) * (column2 + 1.0))
                / math.sqrt(float(second.in_features))
            )
            second.bias.zero_()

    def set_instance_enabled(self, value: bool) -> None:
        self.instance_enabled = bool(value)

    def base_raw_response_matrix(self) -> torch.Tensor:
        return self.order_factors @ self.channel_factors

    def response_matrix(self) -> torch.Tensor:
        # Compatibility method used by parent diagnostics.
        return torch.tanh(self.base_raw_response_matrix())

    def expert_raw_response_matrices(self) -> torch.Tensor:
        return torch.einsum(
            "mor,mrh->moh",
            self.expert_order_factors,
            self.expert_channel_factors,
        )

    def expert_response_matrices(self) -> torch.Tensor:
        return torch.tanh(self.expert_raw_response_matrices())

    def parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))

    def parameter_norm(self) -> float:
        values = [
            parameter.detach().float().reshape(-1)
            for parameter in self.parameters()
        ]
        if not values:
            return 0.0
        return float(
            torch.linalg.vector_norm(torch.cat(values, dim=0)).item()
        )

    def _router_input(self, fingerprint: torch.Tensor) -> torch.Tensor:
        if self.router_mode == "spectral":
            return fingerprint
        if self.router_mode == "structure":
            output = torch.zeros_like(fingerprint)
            output[:, -2:] = fingerprint[:, -2:]
            return output
        return torch.zeros_like(fingerprint)

    def routing_weights(
        self,
        fingerprint: torch.Tensor,
    ) -> torch.Tensor:
        if self.router_mode == "uniform" or self.num_experts == 1:
            return torch.full(
                (fingerprint.size(0), self.num_experts),
                1.0 / float(self.num_experts),
                device=fingerprint.device,
                dtype=fingerprint.dtype,
            )

        values = (
            fingerprint.detach()
            if self.detach_fingerprint
            else fingerprint
        )
        logits = self.router(self._router_input(values))
        return torch.softmax(
            logits / self.router_temperature,
            dim=1,
        )

    def graph_response_matrices(
        self,
        fingerprint: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_raw = self.base_raw_response_matrix()
        batch_size = int(fingerprint.size(0))

        if not self.instance_enabled or self.expert_strength <= 0.0:
            weights = torch.full(
                (batch_size, self.num_experts),
                1.0 / float(self.num_experts),
                device=base_raw.device,
                dtype=base_raw.dtype,
            )
            response = torch.tanh(base_raw).unsqueeze(0).expand(
                batch_size,
                -1,
                -1,
            )
            return response, weights

        weights = self.routing_weights(
            fingerprint.to(
                device=base_raw.device,
                dtype=base_raw.dtype,
            )
        )
        expert_raw = self.expert_raw_response_matrices()
        instance_delta = torch.einsum(
            "bm,moh->boh",
            weights,
            expert_raw,
        )
        response = torch.tanh(
            base_raw.unsqueeze(0)
            + self.expert_strength * instance_delta
        )
        return response, weights

    def last_details(self) -> Dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu().clone()
            for key, value in self._last_details.items()
        }

    def forward(
        self,
        base_graph_embedding: torch.Tensor,
        higher_order_graph_embeddings: List[torch.Tensor],
        *,
        graph_size: Optional[torch.Tensor] = None,
        mean_degree: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if len(higher_order_graph_embeddings) != self.order_count - 1:
            raise ValueError("Unexpected number of graph spectral orders")

        fingerprint = instance_spectral_fingerprint(
            base_graph_embedding,
            higher_order_graph_embeddings,
            graph_size=graph_size,
            mean_degree=mean_degree,
            eps=self.eps,
        ).to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )
        responses, weights = self.graph_response_matrices(fingerprint)

        residual = torch.zeros_like(base_graph_embedding)
        for order_index, graph_feature in enumerate(
            higher_order_graph_embeddings
        ):
            residual = (
                residual
                + responses[:, order_index, :] * graph_feature
            )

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
            allowed = self.max_residual_ratio * base_norm
            scale = torch.clamp(
                allowed / (residual_norm + self.eps),
                max=1.0,
            )
            entropy = -(
                weights.float().clamp_min(self.eps)
                * weights.float().clamp_min(self.eps).log()
            ).sum(dim=1)
            if self.num_experts > 1:
                entropy = entropy / math.log(float(self.num_experts))
            base_response = self.response_matrix().detach().float()
            response_delta = (
                responses.detach().float()
                - base_response.unsqueeze(0)
            )
            self._last_details = {
                "fingerprint": fingerprint.detach().float(),
                "routing_weights": weights.detach().float(),
                "routing_entropy": entropy,
                "response_delta_norm": torch.linalg.vector_norm(
                    response_delta,
                    dim=(1, 2),
                ),
                "residual_norm": residual_norm.reshape(-1),
                "cap_scale": scale.reshape(-1),
            }

        return residual * scale.to(
            device=residual.device,
            dtype=residual.dtype,
        )


class GraphSpectralReadoutGINGSP(GraphSpectralReadoutGIN):
    """Parent spectral GIN with a client-private graph-conditioned readout."""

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
        *,
        num_experts: int = 3,
        expert_rank: int = 1,
        router_hidden_dim: int = 16,
        expert_strength: float = 0.25,
        router_temperature: float = 0.5,
        router_mode: str = "spectral",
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
        original = self.spectral_readout
        replacement = GraphConditionedSpectralReadout(
            hidden_dim=hid_dim,
            order_count=spectral_order,
            rank=spectral_rank,
            max_residual_ratio=spectral_max_residual_ratio,
            eps=float(getattr(original, "eps", 1e-12)),
            num_experts=num_experts,
            expert_rank=expert_rank,
            router_hidden_dim=router_hidden_dim,
            expert_strength=expert_strength,
            router_temperature=router_temperature,
            router_mode=router_mode,
        )
        reference = next(original.parameters())
        replacement = replacement.to(
            device=reference.device,
            dtype=reference.dtype,
        )
        incompatible = replacement.load_state_dict(
            original.state_dict(),
            strict=False,
        )
        allowed_missing_prefixes = (
            "expert_order_factors",
            "expert_channel_factors",
            "router.",
        )
        unsupported_missing = [
            key
            for key in incompatible.missing_keys
            if not key.startswith(allowed_missing_prefixes)
        ]
        if incompatible.unexpected_keys or unsupported_missing:
            raise RuntimeError(
                "Could not upgrade spectral readout: "
                f"missing={unsupported_missing}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        self.spectral_readout = replacement

    def set_gsp_instance_enabled(self, value: bool) -> None:
        self.spectral_readout.set_instance_enabled(value)

    def gsp_last_details(self) -> Dict[str, torch.Tensor]:
        return self.spectral_readout.last_details()

    def forward(self, data):
        node_embedding = self.encode_nodes(data)
        base_graph_embedding = global_add_pool(
            node_embedding,
            data.batch,
        )

        gate_value = self.spectral_gate()
        if gate_value <= 0.0:
            logits = self.classify_graph_embedding(base_graph_embedding)
            return base_graph_embedding, logits

        graph_basis = self.spectral_basis.graph_basis(
            node_embedding,
            data.edge_index,
            data.batch,
        )
        graph_size, mean_degree = graph_structure_statistics(
            data.batch,
            data.edge_index,
        )
        residual = self.spectral_readout(
            base_graph_embedding=graph_basis[0],
            higher_order_graph_embeddings=graph_basis[1:],
            graph_size=graph_size,
            mean_degree=mean_degree,
        )
        gate = self.spectral_readout_gate.to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )
        personalized = base_graph_embedding + gate * residual
        logits = self.classify_graph_embedding(personalized)
        return personalized, logits


def upgrade_model_to_gsp(
    model: GraphSpectralReadoutGIN,
    *,
    num_experts: int,
    expert_rank: int,
    router_hidden_dim: int,
    expert_strength: float,
    router_temperature: float,
    router_mode: str,
) -> GraphSpectralReadoutGINGSP:
    """Upgrade a trained parent model without changing its learned state."""
    if not isinstance(model, GraphSpectralReadoutGIN):
        raise TypeError("upgrade_model_to_gsp expects GraphSpectralReadoutGIN")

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

    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        upgraded = GraphSpectralReadoutGINGSP(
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
            num_experts=num_experts,
            expert_rank=expert_rank,
            router_hidden_dim=router_hidden_dim,
            expert_strength=expert_strength,
            router_temperature=router_temperature,
            router_mode=router_mode,
        ).to(
            device=reference.device,
            dtype=reference.dtype,
        )

    incompatible = upgraded.load_state_dict(
        model.state_dict(),
        strict=False,
    )
    allowed_missing_prefixes = (
        "spectral_readout.expert_order_factors",
        "spectral_readout.expert_channel_factors",
        "spectral_readout.router.",
    )
    unsupported_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    if incompatible.unexpected_keys or unsupported_missing:
        raise RuntimeError(
            "GSP model upgrade failed: "
            f"missing={unsupported_missing}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    upgraded.train(model.training)
    return upgraded


__all__ = [
    "GraphConditionedSpectralReadout",
    "GraphSpectralReadoutGINGSP",
    "upgrade_model_to_gsp",
]
