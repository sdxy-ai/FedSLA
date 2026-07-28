from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import add_self_loops, softmax


class SineEncoding(nn.Module):
    """FedSSP-style eigenvalue sine/cosine encoder."""

    def __init__(self, hidden_dim: int, constant: float = 100.0) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be even for sine encoding")
        self.hidden_dim = int(hidden_dim)
        self.constant = float(constant)
        self.eig_w = nn.Linear(hidden_dim + 1, hidden_dim)

    def forward(self, eigenvalues: torch.Tensor) -> torch.Tensor:
        values = eigenvalues.reshape(-1, 1) * self.constant
        div = torch.exp(
            torch.arange(
                0,
                self.hidden_dim,
                2,
                device=values.device,
                dtype=values.dtype,
            )
            * (-math.log(10000.0) / self.hidden_dim)
        )
        phase = values * div.reshape(1, -1)
        encoded = torch.cat(
            [eigenvalues.reshape(-1, 1), torch.sin(phase), torch.cos(phase)],
            dim=1,
        )
        return self.eig_w(encoded)


class FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(hidden_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.gelu(self.layer1(x)))


class PersonalizedSpectralConv(nn.Module):
    """Node-classification adaptation of FedSSP's personalized propagation.

    The shared filter encoder maps identity plus multi-head spectral edge bases
    to channel-wise edge gates. The message transform and residual FFN remain
    client-private, matching the official parameter-sharing rule.
    """

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.pre_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.pre_dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        eigenvectors: torch.Tensor,
        spectral_gains: torch.Tensor,
        shared_filter_encoder: nn.Module,
        edge_chunk_size: int,
    ) -> torch.Tensor:
        num_nodes = int(x.size(0))
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        source, target = edge_index[0], edge_index[1]
        raw_chunks = []
        chunk = max(1, int(edge_chunk_size))
        for start in range(0, source.numel(), chunk):
            stop = min(start + chunk, source.numel())
            src = source[start:stop]
            dst = target[start:stop]
            pair_basis = eigenvectors[src] * eigenvectors[dst]
            # [edge, q] @ [q, heads] -> [edge, heads]
            filtered = pair_basis @ spectral_gains
            identity = (src == dst).to(filtered.dtype).reshape(-1, 1)
            raw_chunks.append(
                shared_filter_encoder(torch.cat([identity, filtered], dim=1))
            )
        raw_gate = torch.cat(raw_chunks, dim=0)
        gate = softmax(raw_gate, target, num_nodes=num_nodes)

        transformed = self.pre_ffn(x)
        messages = transformed[source] * gate
        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, target, messages)
        hidden = x + self.pre_dropout(aggregated)
        hidden = hidden + self.ffn_dropout(self.ffn(hidden))
        return hidden


class FedSSPXNModel(nn.Module):
    """FedSSP adapted to cross-network full-graph node classification.

    Shared (GSKS): eigenvalue encoder + filter encoder.
    Private: input encoder, spectral attention/decoder, propagation blocks,
    classifier, and the PGPA local preference vector.
    """

    SHARED_PREFIXES = (
        "shared_eig_encoder.",
        "shared_filter_encoder.",
    )

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        heads: int,
        dropout: float,
        edge_chunk_size: int = 65536,
        gain_activation: str = "none",
    ) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.num_layers = int(num_layers)
        self.heads = int(heads)
        self.edge_chunk_size = int(edge_chunk_size)
        if gain_activation not in {"none", "tanh"}:
            raise ValueError("gain_activation must be none or tanh")
        self.gain_activation = str(gain_activation)

        self.private_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # These two modules are the officially shared GSKS components.
        self.shared_eig_encoder = SineEncoding(hidden_dim)
        self.shared_filter_encoder = nn.Sequential(
            nn.Linear(heads + 1, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

        # Personalized spectral preference components remain local.
        self.private_mha_norm = nn.LayerNorm(hidden_dim)
        self.private_ffn_norm = nn.LayerNorm(hidden_dim)
        self.private_mha = nn.MultiheadAttention(
            hidden_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.private_eig_ffn = FeedForwardNetwork(hidden_dim)
        self.private_mha_dropout = nn.Dropout(dropout)
        self.private_ffn_dropout = nn.Dropout(dropout)
        self.private_decoder = nn.Linear(hidden_dim, heads)

        self.private_convs = nn.ModuleList(
            [PersonalizedSpectralConv(hidden_dim, dropout) for _ in range(num_layers)]
        )
        self.private_head = nn.Linear(hidden_dim, output_dim)
        self.local_preference = nn.Parameter(torch.zeros(hidden_dim))

    def spectral_gains(self, eigenvalues: torch.Tensor) -> torch.Tensor:
        eig = self.shared_eig_encoder(eigenvalues).unsqueeze(0)
        normalized = self.private_mha_norm(eig)
        attended, _ = self.private_mha(normalized, normalized, normalized)
        eig = eig + self.private_mha_dropout(attended)
        eig = eig + self.private_ffn_dropout(
            self.private_eig_ffn(self.private_ffn_norm(eig))
        )
        gains = self.private_decoder(eig).squeeze(0)
        if self.gain_activation == "tanh":
            gains = torch.tanh(gains)
        return gains

    def forward(
        self,
        data,
        *,
        eigenvalues: torch.Tensor,
        eigenvectors: torch.Tensor,
        apply_preference: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.private_encoder(data.x)
        gains = self.spectral_gains(eigenvalues)
        for layer in self.private_convs:
            hidden = layer(
                hidden,
                data.edge_index,
                eigenvectors,
                gains,
                self.shared_filter_encoder,
                self.edge_chunk_size,
            )
        classifier_input = (
            hidden + self.local_preference.reshape(1, -1)
            if apply_preference
            else hidden
        )
        logits = self.private_head(classifier_input)
        return hidden, logits

    def shared_state(self) -> Dict[str, torch.Tensor]:
        return {
            name: value.detach().cpu().clone()
            for name, value in self.state_dict().items()
            if name.startswith(self.SHARED_PREFIXES)
        }

    def load_shared_state(self, state: Dict[str, torch.Tensor]) -> None:
        own = self.state_dict()
        expected = {
            name for name in own if name.startswith(self.SHARED_PREFIXES)
        }
        if set(state) != expected:
            raise RuntimeError(
                f"FedSSP-XN shared-state mismatch missing={sorted(expected-set(state))} "
                f"extra={sorted(set(state)-expected)}"
            )
        with torch.no_grad():
            for name, value in state.items():
                own[name].copy_(value.to(own[name].device, own[name].dtype))

    def parameter_counts(self) -> Dict[str, int]:
        shared_names = set(self.shared_state())
        shared = 0
        mandatory_private_shell = 0
        method_private = 0
        for name, parameter in self.named_parameters():
            count = parameter.numel()
            if name in shared_names:
                shared += count
            elif name.startswith(("private_encoder.", "private_head.")):
                mandatory_private_shell += count
            else:
                method_private += count
        private_total = mandatory_private_shell + method_private
        return {
            "shared": int(shared),
            "mandatory_private_shell": int(mandatory_private_shell),
            "method_private": int(method_private),
            "private": int(private_total),
            "total": int(shared + private_total),
        }
