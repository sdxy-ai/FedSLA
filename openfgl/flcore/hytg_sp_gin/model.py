from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import (
    GINConv,
    global_add_pool,
)


class ProbeGIN(nn.Module):
    """GCFL+-compatible GIN with node-representation access."""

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

        self.pre = nn.Sequential(
            nn.Linear(input_dim, hid_dim)
        )

        self.graph_convs = nn.ModuleList()
        for _ in range(self.num_layers):
            mlp = nn.Sequential(
                nn.Linear(hid_dim, hid_dim),
                nn.ReLU(),
                nn.Linear(hid_dim, hid_dim),
            )
            self.graph_convs.append(
                GINConv(mlp)
            )

        self.post = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(hid_dim, output_dim)
        )

    def encode_nodes(
        self,
        data,
    ) -> torch.Tensor:
        x = self.pre(data.x)

        for conv in self.graph_convs:
            x = conv(
                x,
                data.edge_index,
            )
            x = F.relu(x)
            x = F.dropout(
                x,
                p=self.dropout,
                training=self.training,
            )

        return x

    def forward(
        self,
        data,
    ):
        node_embedding = self.encode_nodes(
            data
        )
        graph_embedding = global_add_pool(
            node_embedding,
            data.batch,
        )

        logits = self.post(
            graph_embedding
        )
        logits = F.dropout(
            logits,
            p=self.dropout,
            training=self.training,
        )
        logits = self.readout(logits)

        return graph_embedding, logits
