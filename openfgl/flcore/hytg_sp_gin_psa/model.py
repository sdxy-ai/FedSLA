from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import global_add_pool

from openfgl.flcore.hytg_sp_gin.model import (
    ChebyshevGraphBasis,
    GraphSpectralReadoutGIN,
)
from openfgl.flcore.hytg_sp_gin_psa.psa_utils import (
    normalized_order_energy,
    parse_layer_indices,
    placement_adapter_kind,
    placement_uses_readout,
    total_variation_distance,
)


class PrivateLowRankNodeSpectralAdapter(nn.Module):
    """Client-private node-level Chebyshev adapter."""

    def __init__(
        self,
        hidden_dim: int,
        order_count: int = 5,
        rank: int = 2,
        max_residual_ratio: float = 0.25,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if order_count < 2:
            raise ValueError("order_count must be at least 2")
        if rank < 1 or rank > min(order_count - 1, hidden_dim):
            raise ValueError("Invalid spectral adapter rank")
        if max_residual_ratio <= 0.0:
            raise ValueError("max_residual_ratio must be positive")
        self.hidden_dim = int(hidden_dim)
        self.order_count = int(order_count)
        self.rank = int(rank)
        self.max_residual_ratio = float(max_residual_ratio)
        self.eps = float(eps)
        self.basis_builder = ChebyshevGraphBasis(order_count=order_count)

        order_index = torch.arange(
            order_count - 1, dtype=torch.float32
        ).unsqueeze(1)
        rank_index = torch.arange(rank, dtype=torch.float32).unsqueeze(0)
        template = torch.cos(
            math.pi
            * (order_index + 0.5)
            * (rank_index + 1.0)
            / float(order_count - 1)
        )
        template = template / torch.linalg.vector_norm(
            template, dim=0, keepdim=True
        ).clamp_min(eps)

        self.order_factors = nn.Parameter(template)
        self.channel_factors = nn.Parameter(
            torch.zeros(rank, hidden_dim, dtype=torch.float32)
        )
        self._last_details: Dict[str, object] = {}

    def response_matrix(self) -> torch.Tensor:
        return torch.tanh(self.order_factors @ self.channel_factors)

    def parameter_count(self) -> int:
        return int(self.order_factors.numel() + self.channel_factors.numel())

    def parameter_norm(self) -> float:
        flat = torch.cat(
            [
                self.order_factors.detach().float().reshape(-1),
                self.channel_factors.detach().float().reshape(-1),
            ]
        )
        return float(torch.linalg.vector_norm(flat).item())

    def response_norm(self) -> float:
        return float(
            torch.linalg.vector_norm(
                self.response_matrix().detach().float()
            ).item()
        )

    def order_response_norms(self) -> torch.Tensor:
        return torch.linalg.vector_norm(
            self.response_matrix().detach().float(), dim=1
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        basis = self.basis_builder.node_basis(x, edge_index)
        response = self.response_matrix().to(
            device=x.device, dtype=x.dtype
        )
        residual = torch.zeros_like(reference)
        for order_index, node_feature in enumerate(basis[1:]):
            residual = residual + response[order_index] * node_feature

        with torch.no_grad():
            reference_norm = torch.linalg.vector_norm(
                reference.detach().float()
            )
            residual_norm = torch.linalg.vector_norm(
                residual.detach().float()
            )
            allowed = self.max_residual_ratio * reference_norm
            scale = torch.clamp(
                allowed / (residual_norm + self.eps), max=1.0
            )
            self._last_details = {
                "input_energy": normalized_order_energy(
                    basis, eps=self.eps
                ).cpu(),
                "raw_residual_norm": float(residual_norm.item()),
                "reference_norm": float(reference_norm.item()),
                "cap_scale": float(scale.item()),
                "response_norm": self.response_norm(),
            }

        return residual * scale.to(
            device=residual.device, dtype=residual.dtype
        )

    def last_details(self) -> Dict[str, object]:
        output: Dict[str, object] = {}
        for key, value in self._last_details.items():
            output[key] = (
                value.detach().cpu().clone()
                if torch.is_tensor(value)
                else value
            )
        return output


class PrivateLowRankNodeMLPAdapter(nn.Module):
    """Parameter-matched non-spectral propagation adapter."""

    def __init__(
        self,
        hidden_dim: int,
        rank: int = 2,
        max_residual_ratio: float = 0.25,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if rank < 1 or rank > hidden_dim:
            raise ValueError("Invalid MLP adapter rank")
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.max_residual_ratio = float(max_residual_ratio)
        self.eps = float(eps)

        row = torch.arange(hidden_dim, dtype=torch.float32).unsqueeze(1)
        column = torch.arange(rank, dtype=torch.float32).unsqueeze(0)
        template = torch.cos(
            math.pi
            * (row + 0.5)
            * (column + 1.0)
            / float(hidden_dim)
        )
        template = template / torch.linalg.vector_norm(
            template, dim=0, keepdim=True
        ).clamp_min(eps)
        self.down = nn.Parameter(template)
        self.up = nn.Parameter(
            torch.zeros(rank, hidden_dim, dtype=torch.float32)
        )
        self._last_details: Dict[str, object] = {}

    def parameter_count(self) -> int:
        return int(self.down.numel() + self.up.numel())

    def parameter_norm(self) -> float:
        flat = torch.cat(
            [
                self.down.detach().float().reshape(-1),
                self.up.detach().float().reshape(-1),
            ]
        )
        return float(torch.linalg.vector_norm(flat).item())

    def response_norm(self) -> float:
        return float(
            torch.linalg.vector_norm(
                (self.down @ self.up).detach().float()
            ).item()
        )

    def order_response_norms(self) -> torch.Tensor:
        return torch.tensor([self.response_norm()], dtype=torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        del edge_index
        residual = (x @ self.down) @ self.up
        with torch.no_grad():
            reference_norm = torch.linalg.vector_norm(
                reference.detach().float()
            )
            residual_norm = torch.linalg.vector_norm(
                residual.detach().float()
            )
            allowed = self.max_residual_ratio * reference_norm
            scale = torch.clamp(
                allowed / (residual_norm + self.eps), max=1.0
            )
            self._last_details = {
                "raw_residual_norm": float(residual_norm.item()),
                "reference_norm": float(reference_norm.item()),
                "cap_scale": float(scale.item()),
                "response_norm": self.response_norm(),
            }
        return residual * scale.to(
            device=residual.device, dtype=residual.dtype
        )

    def last_details(self) -> Dict[str, object]:
        return dict(self._last_details)


class GraphSpectralPropagationGIN(GraphSpectralReadoutGIN):
    """Shared GIN with client-private propagation-stage adapters."""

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
        psa_placement: str = "all",
        psa_adapter_kind: str = "spectral",
        psa_order: int = 5,
        psa_rank: int = 2,
        psa_max_residual_ratio: float = 0.25,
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
        self.psa_placement = str(psa_placement).strip().lower()
        self.psa_layer_indices = parse_layer_indices(
            self.psa_placement, num_layers
        )
        self.psa_readout_enabled = placement_uses_readout(
            self.psa_placement
        )
        self.psa_adapter_kind = placement_adapter_kind(
            self.psa_placement, psa_adapter_kind
        )
        self.psa_order = int(psa_order)
        self.psa_rank = int(psa_rank)
        self.psa_max_residual_ratio = float(psa_max_residual_ratio)

        adapters: List[nn.Module] = []
        for layer_index in range(num_layers):
            active = layer_index in self.psa_layer_indices
            if not active:
                adapters.append(nn.Identity())
            elif self.psa_adapter_kind == "spectral":
                adapters.append(
                    PrivateLowRankNodeSpectralAdapter(
                        hidden_dim=hid_dim,
                        order_count=psa_order,
                        rank=psa_rank,
                        max_residual_ratio=psa_max_residual_ratio,
                    )
                )
            else:
                adapters.append(
                    PrivateLowRankNodeMLPAdapter(
                        hidden_dim=hid_dim,
                        rank=psa_rank,
                        max_residual_ratio=psa_max_residual_ratio,
                    )
                )
        self.spectral_adapters = nn.ModuleList(adapters)

    def _adapter_active(self, layer_index: int) -> bool:
        return layer_index in self.psa_layer_indices

    def active_private_parameter_names(self) -> Tuple[str, ...]:
        names: List[str] = []
        for name, _ in self.named_parameters():
            if self.psa_readout_enabled and name.startswith(
                "spectral_readout."
            ):
                names.append(name)
            if name.startswith("spectral_adapters."):
                layer_index = int(name.split(".")[1])
                if layer_index in self.psa_layer_indices:
                    names.append(name)
        return tuple(names)

    def spectral_parameter_count(self) -> int:
        active = set(self.active_private_parameter_names())
        return int(
            sum(
                parameter.numel()
                for name, parameter in self.named_parameters()
                if name in active
            )
        )

    def spectral_parameter_norm(self) -> float:
        active = set(self.active_private_parameter_names())
        parts = [
            parameter.detach().float().reshape(-1)
            for name, parameter in self.named_parameters()
            if name in active
        ]
        return (
            float(torch.linalg.vector_norm(torch.cat(parts)).item())
            if parts
            else 0.0
        )

    def spectral_response_norm(self) -> float:
        values: List[torch.Tensor] = []
        if self.psa_readout_enabled:
            values.append(
                self.spectral_readout.response_matrix()
                .detach()
                .float()
                .reshape(-1)
            )
        for layer_index in self.psa_layer_indices:
            adapter = self.spectral_adapters[layer_index]
            if hasattr(adapter, "response_matrix"):
                values.append(
                    adapter.response_matrix().detach().float().reshape(-1)
                )
            elif hasattr(adapter, "down"):
                values.append(
                    (adapter.down @ adapter.up).detach().float().reshape(-1)
                )
        return (
            float(torch.linalg.vector_norm(torch.cat(values)).item())
            if values
            else 0.0
        )

    def spectral_order_response_norms(self) -> torch.Tensor:
        vectors: List[torch.Tensor] = []
        if self.psa_readout_enabled:
            vectors.append(
                self.spectral_readout.order_response_norms()
                .detach()
                .float()
            )
        for layer_index in self.psa_layer_indices:
            adapter = self.spectral_adapters[layer_index]
            vectors.append(
                adapter.order_response_norms().detach().float()
            )
        if not vectors:
            return torch.zeros(1, dtype=torch.float32)
        width = max(int(value.numel()) for value in vectors)
        padded = [
            F.pad(value, (0, width - int(value.numel())))
            if int(value.numel()) < width
            else value
            for value in vectors
        ]
        return torch.stack(padded).mean(dim=0)

    def encode_nodes(self, data) -> torch.Tensor:
        x = self.pre(data.x)
        gate_value = self.spectral_gate()

        # Exact parent path when the private branch is disabled.
        if gate_value <= 0.0 or not self.psa_layer_indices:
            for conv in self.graph_convs:
                x = conv(x, data.edge_index)
                x = F.relu(x)
                x = F.dropout(
                    x, self.dropout, training=self.training
                )
            return x

        gate = self.spectral_readout_gate.to(
            device=x.device, dtype=x.dtype
        )
        for layer_index, conv in enumerate(self.graph_convs):
            layer_input = x
            shared_pre_activation = conv(
                layer_input, data.edge_index
            )
            if self._adapter_active(layer_index):
                residual = self.spectral_adapters[layer_index](
                    layer_input,
                    data.edge_index,
                    shared_pre_activation,
                )
                shared_pre_activation = (
                    shared_pre_activation + gate * residual
                )
            x = F.relu(shared_pre_activation)
            x = F.dropout(
                x, self.dropout, training=self.training
            )
        return x

    def forward(self, data):
        node_embedding = self.encode_nodes(data)
        base_graph_embedding = global_add_pool(
            node_embedding, data.batch
        )
        gate_value = self.spectral_gate()

        if gate_value <= 0.0 or not self.psa_readout_enabled:
            logits = self.classify_graph_embedding(
                base_graph_embedding
            )
            return base_graph_embedding, logits

        graph_basis = self.spectral_basis.graph_basis(
            node_embedding, data.edge_index, data.batch
        )
        residual = self.spectral_readout(
            base_graph_embedding=graph_basis[0],
            higher_order_graph_embeddings=graph_basis[1:],
        )
        gate = self.spectral_readout_gate.to(
            device=base_graph_embedding.device,
            dtype=base_graph_embedding.dtype,
        )
        personalized = base_graph_embedding + gate * residual
        logits = self.classify_graph_embedding(personalized)
        return personalized, logits

    @torch.no_grad()
    def layer_spectral_diagnostics(
        self,
        data,
        gate: float,
    ) -> List[Dict[str, object]]:
        previous_training = bool(self.training)
        previous_gate = float(self.spectral_gate())
        self.eval()
        self.set_spectral_gate(gate)
        try:
            x = self.pre(data.x)
            rows: List[Dict[str, object]] = []
            basis_builder = ChebyshevGraphBasis(
                order_count=self.psa_order
            )
            for layer_index, conv in enumerate(self.graph_convs):
                layer_input = x
                input_energy = normalized_order_energy(
                    basis_builder.node_basis(
                        layer_input, data.edge_index
                    )
                )
                shared_pre = conv(layer_input, data.edge_index)
                shared_output = F.relu(shared_pre)
                shared_energy = normalized_order_energy(
                    basis_builder.node_basis(
                        shared_output, data.edge_index
                    )
                )
                residual = torch.zeros_like(shared_pre)
                active = self._adapter_active(layer_index)
                if active:
                    residual = self.spectral_adapters[layer_index](
                        layer_input,
                        data.edge_index,
                        shared_pre,
                    )
                adapted_output = F.relu(
                    shared_pre + float(gate) * residual
                )
                adapted_energy = normalized_order_energy(
                    basis_builder.node_basis(
                        adapted_output, data.edge_index
                    )
                )
                shared_shift = total_variation_distance(
                    input_energy, shared_energy
                )
                adapted_shift = total_variation_distance(
                    input_energy, adapted_energy
                )
                shared_norm = float(
                    torch.linalg.vector_norm(
                        shared_pre.detach().float()
                    ).item()
                )
                residual_norm = float(
                    torch.linalg.vector_norm(
                        residual.detach().float()
                    ).item()
                )
                rows.append(
                    {
                        "layer": int(layer_index + 1),
                        "active": int(active),
                        "diagnostic_gate": float(gate),
                        "shared_spectral_shift": shared_shift,
                        "adapted_spectral_shift": adapted_shift,
                        "spectral_recovery": (
                            shared_shift - adapted_shift
                        ),
                        "shared_norm": shared_norm,
                        "residual_norm": residual_norm,
                        "residual_ratio": residual_norm
                        / max(1e-12, shared_norm),
                        "input_energy": input_energy.cpu(),
                        "shared_energy": shared_energy.cpu(),
                        "adapted_energy": adapted_energy.cpu(),
                    }
                )
                x = adapted_output
            return rows
        finally:
            self.set_spectral_gate(previous_gate)
            self.train(previous_training)


def upgrade_model_to_psa(
    model: GraphSpectralReadoutGIN,
    *,
    placement: str,
    adapter_kind: str,
    psa_order: int,
    psa_rank: int,
    psa_max_residual_ratio: float,
) -> GraphSpectralPropagationGIN:
    if not isinstance(model, GraphSpectralReadoutGIN):
        raise TypeError(
            "upgrade_model_to_psa expects GraphSpectralReadoutGIN"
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
        devices=cuda_devices, enabled=True
    ):
        upgraded = GraphSpectralPropagationGIN(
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
            psa_placement=placement,
            psa_adapter_kind=adapter_kind,
            psa_order=psa_order,
            psa_rank=psa_rank,
            psa_max_residual_ratio=psa_max_residual_ratio,
        )
    upgraded = upgraded.to(
        device=reference.device, dtype=reference.dtype
    )
    incompatible = upgraded.load_state_dict(
        model.state_dict(), strict=False
    )
    unsupported_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith("spectral_adapters.")
    ]
    if unsupported_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "PSA model upgrade state mismatch: "
            f"missing={unsupported_missing}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    upgraded.train(model.training)
    return upgraded


__all__ = [
    "GraphSpectralPropagationGIN",
    "PrivateLowRankNodeSpectralAdapter",
    "PrivateLowRankNodeMLPAdapter",
    "upgrade_model_to_psa",
]
