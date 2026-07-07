import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool


class LoRALinear(nn.Module):
    """
    Linear layer with local LoRA adapter.

    Base:
        y = x W^T + b

    LoRA:
        y = x W^T + alpha * x (B A)^T + b

    Shapes:
        W: [out_features, in_features]
        A: [r, in_features]
        B: [out_features, r]
        B @ A: [out_features, in_features]
    """

    def __init__(
        self,
        in_features,
        out_features,
        r=4,
        alpha=1.0,
        bias=True,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha

        self.weight = nn.Parameter(torch.empty(out_features, in_features))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # Local LoRA adapter parameters.
        # These parameters are private and should not be uploaded.
        self.A = nn.Parameter(torch.empty(r, in_features))
        self.B = nn.Parameter(torch.empty(out_features, r))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)

        if self.bias is not None:
            nn.init.zeros_(self.bias)

        nn.init.normal_(self.A, std=0.01)
        nn.init.zeros_(self.B)

    def delta_weight(self):
        return self.B @ self.A

    def adapter_regularization(self):
        delta = self.delta_weight()
        return torch.sum(delta ** 2)

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)

        delta = F.linear(
            x,
            self.delta_weight(),
            None,
        )

        return base + self.alpha * delta


class SpatialLoRAGIN(nn.Module):
    """
    Spatial-LoRA baseline for graph classification.

    Difference from FedSLA:
        FedSLA:
            Adapter acts on Chebyshev spectral filter coefficients.

        Spatial-LoRA:
            Adapter acts on ordinary spatial feature transformation matrices
            inside GIN MLPs.

    This model is used to verify that FedSLA's improvement does not come only
    from low-rank adaptation, but from spectral-coefficient-level adaptation.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_classes,
        r=4,
        alpha=1.0,
        dropout=0.5,
        num_layers=2,
        private_input_layer=False,
        local_head=False,
    ):
        super().__init__()

        self.r = r
        self.alpha = alpha
        self.dropout = dropout
        self.num_layers = num_layers
        self.private_input_layer = private_input_layer
        self.local_head = local_head

        self.convs = nn.ModuleList()

        for layer_id in range(num_layers):
            if layer_id == 0:
                input_dim = in_channels
            else:
                input_dim = hidden_channels

            mlp = nn.Sequential(
                LoRALinear(
                    input_dim,
                    hidden_channels,
                    r=r,
                    alpha=alpha,
                ),
                nn.ReLU(),
                LoRALinear(
                    hidden_channels,
                    hidden_channels,
                    r=r,
                    alpha=alpha,
                ),
            )

            self.convs.append(GINConv(mlp))

        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index

        if hasattr(data, "batch") and data.batch is not None:
            batch = data.batch
        else:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        for layer_id, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = F.relu(x)

            if layer_id != len(self.convs) - 1:
                x = F.dropout(
                    x,
                    p=self.dropout,
                    training=self.training,
                )

        embedding = global_mean_pool(x, batch)
        logits = self.fc(embedding)

        return embedding, logits

    def _is_adapter_key(self, key):
        """
        LoRA Adapter parameters are local.
        """
        return key.endswith(".A") or key.endswith(".B")

    def _is_private_input_key(self, key):
        """
        First GIN layer can be kept local for cross-domain settings where
        input feature dimensions or feature semantics may be inconsistent.
        """
        return self.private_input_layer and key.startswith("convs.0.")

    def _is_local_head_key(self, key):
        """
        Classification head can be local if local_head=True.
        """
        return self.local_head and key.startswith("fc.")

    def _is_private_key(self, key):
        if self._is_adapter_key(key):
            return True

        if self._is_private_input_key(key):
            return True

        if self._is_local_head_key(key):
            return True

        return False

    def global_state_dict(self):
        """
        Return parameters uploaded to the server.

        Private parameters:
            1. LoRA A/B adapters;
            2. optional first input layer;
            3. optional local classification head.
        """
        state = {}

        for k, v in self.state_dict().items():
            if self._is_private_key(k):
                continue

            state[k] = v.detach().clone()

        return state

    def load_global_state_dict(self, state_dict):
        """
        Load global parameters from server.

        Private parameters are not overwritten.
        Shape-mismatched parameters are skipped for cross-domain robustness.
        """
        if state_dict is None:
            return

        own_state = self.state_dict()

        with torch.no_grad():
            for k, v in state_dict.items():
                if self._is_private_key(k):
                    continue

                if k not in own_state:
                    continue

                if own_state[k].shape != v.shape:
                    continue

                own_state[k].copy_(v.to(own_state[k].device))

    def adapter_regularization(self):
        """
        LoRA adapter regularization.

        This method name is used for compatibility with FedSLAClient.
        """
        reg = None

        for module in self.modules():
            if isinstance(module, LoRALinear):
                cur = module.adapter_regularization()

                if reg is None:
                    reg = cur
                else:
                    reg = reg + cur

        if reg is None:
            device = next(self.parameters()).device
            reg = torch.tensor(0.0, device=device)

        return reg

    def spectral_regularization(self):
        """
        Backward-compatible alias.

        For Spatial-LoRA, this is not a spectral regularizer. It is only kept
        for compatibility with earlier code that may call spectral_regularization().
        """
        return self.adapter_regularization()

    def local_parameter_names(self):
        """
        Return names of local/private parameters.

        This is used by client training code if it separates global and local
        parameter groups.
        """
        names = []

        for name, _ in self.named_parameters():
            if self._is_private_key(name):
                names.append(name)

        return names


# Backward-compatible aliases.
SpatialLoRA = SpatialLoRAGIN
SpatialLoRANet = SpatialLoRAGIN