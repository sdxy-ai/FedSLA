import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool


def gcn_norm(edge_index, num_nodes, edge_weight=None, dtype=None):
    """
    Pure PyTorch version of GCN normalization.

    Compute:
        D^{-1/2} A D^{-1/2}

    This version does not depend on torch_scatter.
    """
    if edge_weight is None:
        edge_weight = torch.ones(
            edge_index.size(1),
            dtype=dtype,
            device=edge_index.device,
        )

    row, col = edge_index[0], edge_index[1]

    deg = torch.zeros(
        num_nodes,
        dtype=edge_weight.dtype,
        device=edge_weight.device,
    )

    deg.index_add_(0, row, edge_weight)

    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0

    norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

    return edge_index, norm


def spmm(edge_index, edge_weight, x, num_nodes):
    """
    Sparse message passing using pure PyTorch index_add_.

    Computes:
        out_i = sum_j edge_weight_ij * x_j
    """
    row, col = edge_index[0], edge_index[1]

    out = x.new_zeros((num_nodes, x.size(-1)))
    out.index_add_(0, row, edge_weight.view(-1, 1) * x[col])

    return out


class GlobalChebConv(nn.Module):
    """
    Global Chebyshev spectral convolution without local low-rank Adapter.

    H' = sum_{k=0}^{K-1} T_k(L_tilde) H Theta_g[k]

    This module is used as the no-adapter baseline of FedSLA.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        K=5,
        bias=True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K

        self.Theta_g = nn.Parameter(
            torch.empty(K, in_channels, out_channels)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Theta_g)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def personalized_theta(self):
        """
        Kept for compatibility with spectral analysis utilities.

        For Global-Cheb, the personalized theta is exactly the global theta.
        """
        return self.Theta_g

    def adapter_regularization(self):
        """
        Global-Cheb has no Adapter, so the regularization term is zero.
        """
        return self.Theta_g.new_tensor(0.0)

    def forward(self, x, edge_index, edge_weight=None):
        """
        Forward propagation with Chebyshev recurrence on scaled normalized Laplacian.

        Normalized Laplacian:
            L = I - D^{-1/2} A D^{-1/2}

        With lambda_max ≈ 2:
            L_tilde = 2L / lambda_max - I
                    ≈ L - I
                    = -D^{-1/2} A D^{-1/2}

        Therefore:
            T_0(L_tilde)X = X
            T_1(L_tilde)X = -A_norm X
            T_k(L_tilde)X = 2 L_tilde T_{k-1}(L_tilde)X - T_{k-2}(L_tilde)X
        """
        num_nodes = x.size(0)

        edge_index, norm = gcn_norm(
            edge_index=edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
            dtype=x.dtype,
        )

        theta = self.Theta_g

        Tx_0 = x
        out = Tx_0 @ theta[0]

        if self.K > 1:
            Tx_1 = -spmm(edge_index, norm, x, num_nodes)
            out = out + Tx_1 @ theta[1]

            Tx_prev_prev = Tx_0
            Tx_prev = Tx_1

            for k in range(2, self.K):
                L_tilde_Tx_prev = -spmm(edge_index, norm, Tx_prev, num_nodes)
                Tx_k = 2.0 * L_tilde_Tx_prev - Tx_prev_prev

                out = out + Tx_k @ theta[k]

                Tx_prev_prev, Tx_prev = Tx_prev, Tx_k

        if self.bias is not None:
            out = out + self.bias

        return out

    def global_parameter_names(self, prefix=""):
        names = [f"{prefix}Theta_g"]
        if self.bias is not None:
            names.append(f"{prefix}bias")
        return names


class GlobalChebGNN(nn.Module):
    """
    Global-Cheb graph classification model.

    Difference from FedSLA:
        1. no A/B low-rank Adapter;
        2. no personalized spectral correction;
        3. conv1 can be kept local through global_state_dict filtering;
        4. conv2 and fc are shared/aggregated.

    This model is mainly used as:
        FedSLA without spectral Adapter.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_classes,
        K=5,
        dropout=0.5,
        local_head=False,
    ):
        super().__init__()

        self.conv1 = GlobalChebConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            K=K,
        )

        self.conv2 = GlobalChebConv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            K=K,
        )

        self.fc = nn.Linear(hidden_channels, num_classes)

        self.dropout = dropout
        self.local_head = local_head

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index

        if hasattr(data, "batch") and data.batch is not None:
            batch = data.batch
        else:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        embedding = global_mean_pool(x, batch)
        logits = self.fc(embedding)

        return embedding, logits

    def adapter_regularization(self):
        """
        Compatibility with FedSLAClient.

        Global-Cheb has no local Adapter, so this term is always zero.
        """
        device = next(self.parameters()).device
        return torch.tensor(0.0, device=device)

    def global_state_dict(self):
        """
        Return parameters uploaded to the server.

        Design:
            1. conv1 is treated as local input spectral projection layer;
            2. conv2 is globally shared;
            3. fc is globally shared unless local_head=True.

        This matches the FedSLA paper setting:
            conv1 local, high-level spectral filters shared.
        """
        state = {}

        for k, v in self.state_dict().items():
            if k.startswith("conv1."):
                continue

            if self.local_head and k.startswith("fc."):
                continue

            state[k] = v.detach().clone()

        return state

    def load_global_state_dict(self, state_dict):
        """
        Load global parameters from the server.

        conv1 is kept local and will not be overwritten.
        """
        if state_dict is None:
            return

        filtered = {}

        for k, v in state_dict.items():
            if k.startswith("conv1."):
                continue

            if self.local_head and k.startswith("fc."):
                continue

            filtered[k] = v

        self.load_state_dict(filtered, strict=False)

    def local_parameter_names(self):
        """
        Parameters treated as local/private parameters.

        For Global-Cheb:
            conv1 is local input spectral projection.
            fc can also be local if local_head=True.
        """
        names = []

        for name, _ in self.named_parameters():
            if name.startswith("conv1."):
                names.append(name)

            if self.local_head and name.startswith("fc."):
                names.append(name)

        return names


# Backward-compatible aliases.
GlobalCheb = GlobalChebGNN
GlobalChebNet = GlobalChebGNN