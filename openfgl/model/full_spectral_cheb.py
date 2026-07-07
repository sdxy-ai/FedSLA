import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool


class FullSpectralChebConv(nn.Module):
    """
    Full spectral personalization baseline.

    FedSLA:
        Theta_i = Theta_g + alpha * A_i B_i

    Full-Spectral:
        Theta_i = Theta_g + alpha * Delta_i

    其中 Delta_i 是完整矩阵，不做低秩分解。
    为了兼容 FedSLAClient 的本地参数识别，这里把 Delta_i 命名为 A。
    """

    def __init__(self, in_channels, out_channels, K=5, alpha=1.0, bias=True):
        super().__init__()
        self.K = K
        self.alpha = alpha
        self.out_channels = out_channels

        self.lins = nn.ModuleList([
            nn.Linear(in_channels, out_channels, bias=False)
            for _ in range(K)
        ])

        # 全局共享谱系数
        self.Theta_g = nn.Parameter(torch.ones(K, out_channels))

        # 本地完整谱修正。命名为 A，方便 FedSLAClient 识别为本地参数。
        self.A = nn.Parameter(torch.zeros(K, out_channels))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

    def _normalized_adj_mul(self, x, edge_index, edge_weight=None):
        num_nodes = x.size(0)
        row, col = edge_index[0], edge_index[1]

        if edge_weight is None:
            edge_weight = torch.ones(row.size(0), device=x.device, dtype=x.dtype)
        else:
            edge_weight = edge_weight.to(device=x.device, dtype=x.dtype)

        deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        deg.index_add_(0, row, edge_weight)

        deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
        norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]

        out = torch.zeros_like(x)
        out.index_add_(0, col, x[row] * norm.view(-1, 1))

        return out

    def _scaled_laplacian_mul(self, x, edge_index, edge_weight=None):
        return -self._normalized_adj_mul(x, edge_index, edge_weight)

    def _chebyshev_basis(self, x, edge_index, edge_weight=None):
        Tx = [x]

        if self.K == 1:
            return Tx

        Tx.append(self._scaled_laplacian_mul(x, edge_index, edge_weight))

        for _ in range(2, self.K):
            Tx_k = 2.0 * self._scaled_laplacian_mul(Tx[-1], edge_index, edge_weight) - Tx[-2]
            Tx.append(Tx_k)

        return Tx

    def personalized_theta(self):
        return self.Theta_g + self.alpha * self.A

    def forward(self, x, edge_index, edge_weight=None):
        Tx = self._chebyshev_basis(x, edge_index, edge_weight)
        theta_i = self.personalized_theta()

        out = 0.0
        for k in range(self.K):
            h_k = self.lins[k](Tx[k])
            out = out + h_k * theta_i[k].view(1, -1)

        if self.bias is not None:
            out = out + self.bias

        return out


class FullSpectralGNN(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_classes,
        K=5,
        alpha=1.0,
        dropout=0.5,
        num_layers=2,
        private_input_layer=False,
    ):
        super().__init__()

        self.K = K
        self.alpha = alpha
        self.dropout = dropout
        self.num_layers = num_layers
        self.private_input_layer = private_input_layer

        self.convs = nn.ModuleList()

        self.convs.append(
            FullSpectralChebConv(
                in_channels=in_channels,
                out_channels=hidden_channels,
                K=K,
                alpha=alpha,
            )
        )

        for _ in range(num_layers - 1):
            self.convs.append(
                FullSpectralChebConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    K=K,
                    alpha=alpha,
                )
            )

        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch
        edge_weight = getattr(data, "edge_weight", None)

        for layer_id, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight)
            x = F.relu(x)

            if layer_id != len(self.convs) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)

        embedding = global_mean_pool(x, batch)
        logits = self.fc(embedding)

        return embedding, logits

    def _is_private_key(self, key):
        # 完整谱修正 A 是本地私有参数
        if key.endswith(".A"):
            return True

        if self.private_input_layer and key.startswith("convs.0."):
            return True

        return False

    def global_state_dict(self):
        return {
            k: v.detach().clone()
            for k, v in self.state_dict().items()
            if not self._is_private_key(k)
        }

    def load_global_state_dict(self, state_dict):
        own_state = self.state_dict()

        for k, v in state_dict.items():
            if self._is_private_key(k):
                continue

            if k not in own_state:
                continue

            if own_state[k].shape != v.shape:
                continue

            own_state[k].copy_(v.to(own_state[k].device))

    def spectral_regularization(self):
        reg = 0.0

        for module in self.modules():
            if isinstance(module, FullSpectralChebConv):
                reg = reg + module.A.pow(2).mean()

        return reg