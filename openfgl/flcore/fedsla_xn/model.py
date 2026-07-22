from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn.conv.gcn_conv import gcn_norm


class ChebyshevNodeBasis(nn.Module):
    """Parameter-free Chebyshev basis on the scaled normalized Laplacian.

    With lambda_max=2, the scaled Laplacian is L-I=-D^{-1/2}AD^{-1/2}.
    This matches the convention used by the graph-classification FedSLA code.
    """

    def __init__(self, order_count: int) -> None:
        super().__init__()
        if order_count < 2:
            raise ValueError("order_count must be at least 2")
        self.order_count = int(order_count)

    @staticmethod
    def multiply(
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
        sparse_index = torch.stack([target, source], dim=0)
        normalized_adjacency = torch.sparse_coo_tensor(
            indices=sparse_index,
            values=edge_weight,
            size=(num_nodes, num_nodes),
            device=x.device,
            dtype=x.dtype,
        ).coalesce()
        return -torch.sparse.mm(normalized_adjacency, x)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> List[torch.Tensor]:
        basis: List[torch.Tensor] = [x]
        first = self.multiply(x, edge_index)
        basis.append(first)
        for _ in range(2, self.order_count):
            current = 2.0 * self.multiply(
                basis[-1], edge_index
            ) - basis[-2]
            basis.append(current)
        return basis


class LowRankSignedSpectralAdapter(nn.Module):
    """Signed order-by-channel spectral residual C=AB.

    The first dimension indexes Chebyshev orders and the second indexes hidden
    channels. The prefix of the rank dimension provides nested effective-rank
    candidates without retraining a separate model for every audit candidate.
    """

    def __init__(
        self,
        order_count: int,
        hidden_dim: int,
        max_rank: int,
    ) -> None:
        super().__init__()
        if max_rank <= 0:
            raise ValueError("max_rank must be positive")
        if max_rank > min(order_count, hidden_dim):
            raise ValueError(
                "max_rank must not exceed min(order_count, hidden_dim)"
            )
        self.order_count = int(order_count)
        self.hidden_dim = int(hidden_dim)
        self.max_rank = int(max_rank)

        order_index = torch.arange(
            self.order_count, dtype=torch.float32
        ).unsqueeze(1)
        rank_index = torch.arange(
            self.max_rank, dtype=torch.float32
        ).unsqueeze(0)
        template = torch.cos(
            math.pi
            * (order_index + 0.5)
            * rank_index
            / float(self.order_count)
        )
        template[:, 0] *= math.sqrt(1.0 / self.order_count)
        if self.max_rank > 1:
            template[:, 1:] *= math.sqrt(2.0 / self.order_count)

        self.order_factors = nn.Parameter(template)
        self.channel_factors = nn.Parameter(
            torch.zeros(
                self.max_rank,
                self.hidden_dim,
                dtype=torch.float32,
            )
        )

    def response(self, effective_rank: Optional[int]) -> torch.Tensor:
        if effective_rank is None:
            resolved_rank = self.max_rank
        else:
            resolved_rank = max(
                0, min(int(effective_rank), self.max_rank)
            )
        if resolved_rank == 0:
            return torch.zeros(
                self.order_count,
                self.hidden_dim,
                device=self.order_factors.device,
                dtype=self.order_factors.dtype,
            )
        return (
            self.order_factors[:, :resolved_rank]
            @ self.channel_factors[:resolved_rank, :]
        )

    def effective_parameter_count(self, rank: int) -> int:
        resolved_rank = max(0, min(int(rank), self.max_rank))
        return int(
            resolved_rank * self.order_count
            + resolved_rank * self.hidden_dim
        )


class FullSignedSpectralAdapter(nn.Module):
    """Unconstrained order-by-channel spectral residual used as headroom oracle."""

    def __init__(self, order_count: int, hidden_dim: int) -> None:
        super().__init__()
        self.order_count = int(order_count)
        self.hidden_dim = int(hidden_dim)
        self.matrix = nn.Parameter(
            torch.zeros(
                self.order_count,
                self.hidden_dim,
                dtype=torch.float32,
            )
        )

    def response(self, effective_rank: Optional[int]) -> torch.Tensor:
        del effective_rank
        return self.matrix

    def effective_parameter_count(self, rank: int) -> int:
        del rank
        return int(self.matrix.numel())


class SharedSpectralPropagation(nn.Module):
    """Shared polynomial propagation plus an optional private signed residual."""

    def __init__(
        self,
        hidden_dim: int,
        order_count: int,
        adapter_mode: str,
        adapter_rank: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.order_count = int(order_count)
        self.basis = ChebyshevNodeBasis(self.order_count)

        theta = torch.zeros(self.order_count, dtype=torch.float32)
        theta[0] = 0.5
        theta[1] = -0.5  # 0.5(I + A_norm), a stable low-pass start.
        self.shared_theta = nn.Parameter(theta)
        self.shared_weight = nn.Parameter(
            torch.empty(self.hidden_dim, self.hidden_dim)
        )
        self.shared_bias = nn.Parameter(
            torch.zeros(self.hidden_dim)
        )
        nn.init.xavier_uniform_(self.shared_weight)

        resolved_mode = str(adapter_mode).strip().lower()
        if resolved_mode == "none":
            self.private_adapter: Optional[nn.Module] = None
        elif resolved_mode == "lowrank":
            self.private_adapter = LowRankSignedSpectralAdapter(
                order_count=self.order_count,
                hidden_dim=self.hidden_dim,
                max_rank=int(adapter_rank),
            )
        elif resolved_mode == "full":
            self.private_adapter = FullSignedSpectralAdapter(
                order_count=self.order_count,
                hidden_dim=self.hidden_dim,
            )
        else:
            raise ValueError(
                "adapter_mode must be none, lowrank, or full"
            )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        gamma: float,
        effective_rank: Optional[int],
    ) -> torch.Tensor:
        basis = self.basis(x, edge_index)
        shared_mix = torch.zeros_like(x)
        for order, value in enumerate(basis):
            shared_mix = shared_mix + self.shared_theta[order] * value

        if self.private_adapter is not None and float(gamma) > 0.0:
            response = self.private_adapter.response(effective_rank).to(
                device=x.device,
                dtype=x.dtype,
            )
            private_mix = torch.zeros_like(x)
            for order, value in enumerate(basis):
                private_mix = private_mix + response[order] * value
            shared_mix = shared_mix + float(gamma) * private_mix

        return shared_mix @ self.shared_weight + self.shared_bias


class CrossNetworkSpectralGNN(nn.Module):
    """Private semantic shell + shared propagation core + private adapter."""

    SHARED_PREFIX = "shared_layers."
    ADAPTER_TOKEN = ".private_adapter."

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        order_count: int,
        dropout: float,
        adapter_mode: str,
        adapter_rank: int,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or output_dim <= 0:
            raise ValueError("model dimensions must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")

        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.num_layers = int(num_layers)
        self.order_count = int(order_count)
        self.dropout = float(dropout)
        self.adapter_mode = str(adapter_mode).strip().lower()
        self.adapter_rank = int(adapter_rank)

        self.private_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.shared_layers = nn.ModuleList(
            [
                SharedSpectralPropagation(
                    hidden_dim=hidden_dim,
                    order_count=order_count,
                    adapter_mode=self.adapter_mode,
                    adapter_rank=adapter_rank,
                )
                for _ in range(num_layers)
            ]
        )
        self.private_head = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        data,
        *,
        gamma: float = 0.0,
        effective_rank: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.private_encoder(data.x)
        for layer_index, layer in enumerate(self.shared_layers):
            update = layer(
                hidden,
                data.edge_index,
                gamma=gamma,
                effective_rank=effective_rank,
            )
            hidden = hidden + update
            if layer_index + 1 < self.num_layers:
                hidden = F.relu(hidden)
                hidden = F.dropout(
                    hidden,
                    p=self.dropout,
                    training=self.training,
                )
        logits = self.private_head(hidden)
        return hidden, logits

    def shared_state(self) -> Dict[str, torch.Tensor]:
        return {
            name: value.detach().cpu().clone()
            for name, value in self.state_dict().items()
            if name.startswith(self.SHARED_PREFIX)
            and self.ADAPTER_TOKEN not in name
        }

    def load_shared_state(
        self,
        state: Dict[str, torch.Tensor],
    ) -> None:
        own = self.state_dict()
        expected = {
            name
            for name in own
            if name.startswith(self.SHARED_PREFIX)
            and self.ADAPTER_TOKEN not in name
        }
        if set(state) != expected:
            missing = sorted(expected - set(state))
            extra = sorted(set(state) - expected)
            raise RuntimeError(
                f"shared-state mismatch missing={missing} extra={extra}"
            )
        with torch.no_grad():
            for name, value in state.items():
                own[name].copy_(
                    value.to(
                        device=own[name].device,
                        dtype=own[name].dtype,
                    )
                )

    def adapter_parameter_names(self) -> List[str]:
        return [
            name
            for name, _ in self.named_parameters()
            if self.ADAPTER_TOKEN in name
        ]

    def effective_adapter_parameter_count(self, rank: int) -> int:
        total = 0
        for layer in self.shared_layers:
            if layer.private_adapter is not None:
                total += layer.private_adapter.effective_parameter_count(rank)
        return int(total)

    def set_train_scope(self, scope: str) -> None:
        resolved = str(scope).strip().lower()
        for name, parameter in self.named_parameters():
            is_adapter = self.ADAPTER_TOKEN in name
            if resolved == "base":
                parameter.requires_grad_(not is_adapter)
            elif resolved == "adapter":
                parameter.requires_grad_(is_adapter)
            elif resolved == "all":
                parameter.requires_grad_(True)
            else:
                raise ValueError("scope must be base, adapter, or all")

    def adapter_state(self) -> Dict[str, torch.Tensor]:
        return {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.named_parameters()
            if self.ADAPTER_TOKEN in name
        }

    def load_adapter_state(
        self,
        state: Dict[str, torch.Tensor],
    ) -> None:
        parameters = dict(self.named_parameters())
        with torch.no_grad():
            for name, value in state.items():
                parameters[name].copy_(
                    value.to(
                        device=parameters[name].device,
                        dtype=parameters[name].dtype,
                    )
                )
