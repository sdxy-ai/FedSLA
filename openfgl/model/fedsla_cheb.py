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


class FedSLAChebConv(nn.Module):
    """
    Matrix-valued FedSLA Chebyshev convolution.

    H' = sum_k T_k(L) H Theta_i[k]

    Theta_i[k] = Theta_g[k] + gamma_i * alpha * A_i[k] @ B_i[k]

    where:
        Theta_g: [K, in_channels, out_channels]
        A_i:     [K, in_channels, r]
        B_i:     [K, r, out_channels]
        gamma_i: adapter_scale in [0, 1]
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        K=5,
        r=4,
        alpha=1.0,
        adapter_scale=1.0,
        bias=True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K
        self.r = r
        self.alpha = float(alpha)
        self.adapter_scale = float(adapter_scale)

        self.Theta_g = nn.Parameter(
            torch.empty(K, in_channels, out_channels)
        )
        self.A = nn.Parameter(
            torch.empty(K, in_channels, r)
        )
        self.B = nn.Parameter(
            torch.empty(K, r, out_channels)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Theta_g)

        # Safe initialization:
        # A is non-zero, B is zero, so A @ B = 0 at initialization.
        # This makes the initial model exactly degenerate to the global Cheb branch.
        nn.init.xavier_uniform_(self.A)
        nn.init.zeros_(self.B)

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def set_adapter_scale(self, scale: float):
        self.adapter_scale = float(scale)

    def adapter_delta(self):
        return torch.matmul(self.A, self.B)

    def personalized_theta(self):
        delta = self.adapter_delta()
        return self.Theta_g + self.adapter_scale * self.alpha * delta

    def adapter_regularization(self):
        delta = self.adapter_delta()
        return torch.sum(delta ** 2)

    def forward(self, x, edge_index, edge_weight=None):
        """
        Forward propagation with Chebyshev recurrence on scaled normalized Laplacian.

        We use normalized Laplacian:
            L = I - D^{-1/2} A D^{-1/2}

        With lambda_max ≈ 2:
            L_tilde = 2L / lambda_max - I = L - I = -D^{-1/2} A D^{-1/2}

        Therefore:
            T_0(L_tilde) X = X
            T_1(L_tilde) X = -A_norm X
            T_k(L_tilde) X = 2 L_tilde T_{k-1}(L_tilde)X - T_{k-2}(L_tilde)X
        """
        num_nodes = x.size(0)

        edge_index, norm = gcn_norm(
            edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
            dtype=x.dtype,
        )

        theta = self.personalized_theta()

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


class FedSLAGNN(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_classes,
        K=5,
        r=4,
        alpha=1.0,
        dropout=0.5,
        local_head=False,
    ):
        super().__init__()

        self.conv1 = FedSLAChebConv(
            in_channels,
            hidden_channels,
            K=K,
            r=r,
            alpha=alpha,
        )
        self.conv2 = FedSLAChebConv(
            hidden_channels,
            hidden_channels,
            K=K,
            r=r,
            alpha=alpha,
        )

        self.fc = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout
        self.local_head = local_head

    def set_adapter_scale(self, scale: float):
        for module in self.modules():
            if isinstance(module, FedSLAChebConv):
                module.set_adapter_scale(scale)

    def get_adapter_scale(self):
        for module in self.modules():
            if isinstance(module, FedSLAChebConv):
                return float(module.adapter_scale)
        return 0.0

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        embedding = global_mean_pool(x, batch)
        logits = self.fc(embedding)

        return embedding, logits

    def adapter_regularization(self):
        reg = 0.0
        for module in self.modules():
            if isinstance(module, FedSLAChebConv):
                reg = reg + module.adapter_regularization()
        return reg

    def global_state_dict(self):
        """
        Uploadable global state.

        Default policy:
        1. Do not upload A/B adapters.
        2. Do not upload conv1 in cross-domain settings, because input feature dimensions may differ.
        3. If local_head=True, do not upload fc.
        """
        state = {}

        for k, v in self.state_dict().items():
            if k.endswith(".A") or k.endswith(".B"):
                continue

            # Keep input layer private for cross-domain graph classification.
            if k.startswith("conv1."):
                continue

            if self.local_head and k.startswith("fc."):
                continue

            state[k] = v

        return state

    def load_global_state_dict(self, state_dict):
        filtered = {}

        for k, v in state_dict.items():
            if k.endswith(".A") or k.endswith(".B"):
                continue

            if k.startswith("conv1."):
                continue

            if self.local_head and k.startswith("fc."):
                continue

            filtered[k] = v

        self.load_state_dict(filtered, strict=False)

    def local_parameter_names(self):
        names = []

        for name, _ in self.named_parameters():
            if name.endswith(".A") or name.endswith(".B"):
                names.append(name)

            if self.local_head and name.startswith("fc."):
                names.append(name)

        return names