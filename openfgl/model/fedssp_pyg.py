import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, softmax


def _get_data_list(data):
    if hasattr(data, "to_data_list"):
        return data.to_data_list()
    return [data]


def _edge_cache_key(edge_index, num_nodes):
    """
    Build a stable key for caching eigenvectors/eigenvalues.
    """
    edge_cpu = edge_index.detach().cpu().contiguous()
    h = hashlib.sha1()
    h.update(str(num_nodes).encode("utf-8"))
    h.update(edge_cpu.numpy().tobytes())
    return h.hexdigest()


def compute_laplacian_eigh(edge_index, num_nodes, device):
    """
    Compute eigendecomposition of unnormalized graph Laplacian.

    This follows the official FedSSP preprocessing idea:
        L = D - A

    Eigenvectors/eigenvalues are treated as graph structural inputs and are
    not optimized by gradient descent.
    """
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)

    row, col = edge_index[0], edge_index[1]

    adj = torch.zeros(
        (num_nodes, num_nodes),
        dtype=torch.float32,
        device=device,
    )
    adj[row, col] = 1.0

    # Make it symmetric for stable eigendecomposition.
    adj = ((adj + adj.t()) > 0).float()

    deg = torch.diag(adj.sum(dim=1))
    lap = deg - adj

    eigvals, eigvecs = torch.linalg.eigh(lap)

    return eigvals.detach(), eigvecs.detach(), edge_index


class SineEncoding(nn.Module):
    """
    FedSSP-style eigenvalue encoder.

    The official FedSSP maps eigenvalues from scalars to richer vectors using
    sine/cosine encodings before feeding them to attention.
    """

    def __init__(self, hidden_dim=64, constant=100.0):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.constant = constant
        self.eig_w = nn.Linear(hidden_dim + 1, hidden_dim)

    def forward(self, eigvals):
        """
        eigvals: [N] or [B, N]
        return:  [B, N, hidden_dim]
        """
        if eigvals.dim() == 1:
            eigvals = eigvals.unsqueeze(0)

        e = eigvals * self.constant

        div = torch.exp(
            torch.arange(0, self.hidden_dim, 2, device=eigvals.device)
            * (-math.log(10000.0) / self.hidden_dim)
        )

        pe = e.unsqueeze(-1) * div

        enc = torch.cat(
            [
                eigvals.unsqueeze(-1),
                torch.sin(pe),
                torch.cos(pe),
            ],
            dim=-1,
        )

        # If hidden_dim is odd, sin/cos concatenation may exceed hidden_dim + 1.
        enc = enc[..., : self.hidden_dim + 1]

        return self.eig_w(enc)


class FeedForwardNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()

        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(self.gelu(self.layer1(x)))


class FedSSPMessageConv(nn.Module):
    """
    PyG implementation of FedSSP-style message passing.

    Official FedSSP constructs edge-wise bases through spectral filters and
    uses them to modulate node messages. Here we implement it with PyG tensors:

        msg_{u->v} = pre_ffn(x_u) * alpha_{u,v}
        x'_v = x_v + sum_u msg_{u->v}
    """

    def __init__(self, hidden_size, dropout_rate):
        super().__init__()

        self.pre_ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )

        self.preffn_dropout = nn.Dropout(dropout_rate)
        self.ffn_dropout = nn.Dropout(dropout_rate)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
        )

    def forward(self, x, edge_index, edge_filter):
        """
        x:           [N, H]
        edge_index:  [2, E], source -> target
        edge_filter: [E, H]
        """
        src, dst = edge_index[0], edge_index[1]

        # Normalize edge filters over incoming edges of each destination node.
        alpha = softmax(edge_filter, dst, num_nodes=x.size(0))

        msg = self.pre_ffn(x[src]) * alpha

        aggr = x.new_zeros(x.size())
        aggr.index_add_(0, dst, msg)

        aggr = self.preffn_dropout(aggr)

        h = x + aggr

        y = self.ffn(h)
        y = self.ffn_dropout(y)

        return h + y


class FedSSPPyGGNN(nn.Module):
    """
    OpenFGL-compatible FedSSP migration.

    This model keeps FedSSP's core design:
        1. spectral eigenvalue encoder;
        2. attention-based eigenvalue filtering;
        3. filter encoder for spectral graph convolution bases;
        4. local preference module.

    Upload / aggregation policy:
        - uploaded/shared: eig_encoder, filter_encoder
        - local/private: atom_encoder, attention, decoder, convs, fc, preference

    Therefore it follows FedSSP's idea of sharing generic spectral knowledge
    while retaining non-generic local components.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_classes,
        nheads=4,
        num_layers=3,
        dropout=0.5,
        pref_alpha=1.0,
        pgpa_tau=0.0,
        share_mode="official",
        use_cache=True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_classes = num_classes
        self.nheads = nheads
        self.num_layers = num_layers
        self.dropout = dropout
        self.pref_alpha = pref_alpha
        self.pgpa_tau = pgpa_tau
        self.share_mode = share_mode
        self.use_cache = use_cache

        self.atom_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
        )

        self.eig_encoder = SineEncoding(hidden_channels)

        self.mha_norm = nn.LayerNorm(hidden_channels)
        self.ffn_norm = nn.LayerNorm(hidden_channels)

        self.mha_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)

        self.mha = nn.MultiheadAttention(
            hidden_channels,
            nheads,
            dropout=dropout,
            batch_first=True,
        )

        self.eig_ffn = FeedForwardNetwork(
            hidden_channels,
            hidden_channels,
            hidden_channels,
        )

        self.decoder = nn.Linear(hidden_channels, nheads)

        self.filter_encoder = nn.Sequential(
            nn.Linear(nheads + 1, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
        )

        self.convs = nn.ModuleList(
            [
                FedSSPMessageConv(hidden_channels, dropout)
                for _ in range(num_layers)
            ]
        )

        # Local PGPA-style preference vector.
        self.preference = nn.Parameter(torch.zeros(hidden_channels))

        self.fc = nn.Linear(hidden_channels, num_classes)

        self.register_buffer(
            "global_consensus",
            torch.zeros(hidden_channels),
            persistent=False,
        )

        self.last_raw_embedding = None
        self.last_adjusted_embedding = None
        self.has_global_consensus = False

        self._eig_cache = {}

    def _get_eigh(self, graph):
        device = graph.x.device
        edge_index = graph.edge_index.to(device)
        num_nodes = graph.num_nodes

        if self.use_cache:
            key = _edge_cache_key(edge_index, num_nodes)
            if key in self._eig_cache:
                eigvals, eigvecs, edge_index_loop = self._eig_cache[key]
                return (
                    eigvals.to(device),
                    eigvecs.to(device),
                    edge_index_loop.to(device),
                )

        with torch.no_grad():
            eigvals, eigvecs, edge_index_loop = compute_laplacian_eigh(
                edge_index=edge_index,
                num_nodes=num_nodes,
                device=device,
            )

        if self.use_cache:
            self._eig_cache[key] = (
                eigvals.detach().cpu(),
                eigvecs.detach().cpu(),
                edge_index_loop.detach().cpu(),
            )

        return eigvals, eigvecs, edge_index_loop

    def _build_edge_filter(self, eigvals, eigvecs, edge_index):
        """
        Build FedSSP-style edge filters.

        eigvals:    [N]
        eigvecs:    [N, N]
        edge_index: [2, E]
        return:     [E, hidden_channels]
        """
        device = eigvals.device
        num_nodes = eigvals.size(0)

        eig = self.eig_encoder(eigvals)  # [1, N, H]

        h = self.mha_norm(eig)
        h_attn, _ = self.mha(h, h, h)
        eig = eig + self.mha_dropout(h_attn)

        h_ffn = self.ffn_norm(eig)
        h_ffn = self.eig_ffn(h_ffn)
        eig = eig + self.ffn_dropout(h_ffn)

        # [1, N, nheads] -> [nheads, N]
        filtered_eig = self.decoder(eig).squeeze(0).transpose(0, 1)

        row, col = edge_index[0], edge_index[1]

        identity_values = (row == col).float().unsqueeze(-1)

        basis_values = [identity_values]

        # U diag(lambda_m) U^T for each head.
        for head_id in range(self.nheads):
            lam = filtered_eig[head_id]

            # Differentiable w.r.t. lam and spectral encoders.
            basis_mat = (eigvecs * lam.unsqueeze(0)) @ eigvecs.t()

            basis_values.append(basis_mat[row, col].unsqueeze(-1))

        # [E, nheads + 1]
        basis_values = torch.cat(basis_values, dim=-1).to(device)

        edge_filter = self.filter_encoder(basis_values)

        return edge_filter

    def _forward_one_graph(self, graph):
        x = graph.x.float()

        eigvals, eigvecs, edge_index_loop = self._get_eigh(graph)

        x = self.atom_encoder(x)

        edge_filter = self._build_edge_filter(
            eigvals=eigvals,
            eigvecs=eigvecs,
            edge_index=edge_index_loop,
        )

        for conv in self.convs:
            x = conv(x, edge_index_loop, edge_filter)

        graph_embedding = x.mean(dim=0)

        return graph_embedding

    def forward(self, data):
        data_list = _get_data_list(data)

        graph_embeddings = []

        for graph in data_list:
            graph = graph.to(next(self.parameters()).device)
            emb = self._forward_one_graph(graph)
            graph_embeddings.append(emb)

        raw_embedding = torch.stack(graph_embeddings, dim=0)

        adjusted_embedding = raw_embedding + self.pref_alpha * self.preference.unsqueeze(0)

        logits = self.fc(adjusted_embedding)

        self.last_raw_embedding = raw_embedding
        self.last_adjusted_embedding = adjusted_embedding

        return adjusted_embedding, logits

    def set_global_consensus(self, global_consensus, enabled=True):
        """
        Receive global graph modeling consensus from server.

        PGPA should be enabled only after the server has aggregated at least
        one valid global consensus from clients.
        """
        if global_consensus is None:
            self.has_global_consensus = False
            return

        if not isinstance(global_consensus, torch.Tensor):
            global_consensus = torch.tensor(
                global_consensus,
                dtype=self.global_consensus.dtype,
                device=self.global_consensus.device,
            )

        self.global_consensus = global_consensus.to(
            device=self.global_consensus.device,
            dtype=self.global_consensus.dtype,
        ).detach()

        self.has_global_consensus = bool(enabled)


    def get_local_graph_mean(self):
        """
        Return current batch graph feature mean before preference adjustment.
        """
        if self.last_raw_embedding is None:
            return None

        return self.last_raw_embedding.detach().mean(dim=0)


    def adapter_regularization(self):
        """
        FedSSP-style PGPA regularization.

        Important:
        - preference L2 is always available;
        - MSE(local_mean, global_consensus) is used only after a valid
          global consensus has been aggregated by the server.
        """
        reg = torch.sum(self.preference ** 2)

        if (
            self.pgpa_tau > 0
            and self.has_global_consensus
            and self.last_raw_embedding is not None
        ):
            local_mean = self.last_raw_embedding.mean(dim=0)
            reg = reg + self.pgpa_tau * F.mse_loss(
                local_mean,
                self.global_consensus.detach(),
            )

        return reg

    def spectral_regularization(self):
        return self.adapter_regularization()

    def _is_shared_key(self, key):
        """
        Official FedSSP shares generic spectral knowledge.

        In the official code, spectral encoder-related parameters are shared,
        while atom encoder and other non-generic parts are retained locally.
        """
        if self.share_mode == "official":
            return key.startswith("eig_encoder.") or key.startswith("filter_encoder.")

        if self.share_mode == "all_spectral":
            return (
                key.startswith("eig_encoder.")
                or key.startswith("filter_encoder.")
                or key.startswith("mha.")
                or key.startswith("mha_norm.")
                or key.startswith("ffn_norm.")
                or key.startswith("eig_ffn.")
                or key.startswith("decoder.")
            )

        raise ValueError(f"Unsupported share_mode: {self.share_mode}")

    def global_state_dict(self):
        state = {}

        for k, v in self.state_dict().items():
            if self._is_shared_key(k):
                state[k] = v.detach().clone()

        return state

    def load_global_state_dict(self, state_dict):
        if state_dict is None:
            return

        own_state = self.state_dict()

        with torch.no_grad():
            for k, v in state_dict.items():
                if not self._is_shared_key(k):
                    continue

                if k not in own_state:
                    continue

                if own_state[k].shape != v.shape:
                    continue

                own_state[k].copy_(v.to(own_state[k].device))

    def local_parameter_names(self):
        """
        Return all non-shared parameters.

        FedSSP keeps non-generic modules locally, including atom encoder,
        attention/decoder, graph convolution layers, classifier, and the
        preference vector.
        """
        names = []

        for name, _ in self.named_parameters():
            if not self._is_shared_key(name):
                names.append(name)

        return names

    def preference_parameter_names(self):
        """
        Return explicit PGPA-style preference parameters.
        """
        return ["preference"]

    def adapter_num_parameters(self):
        """
        Number of lightweight personalized preference parameters.

        For FedSSP-PyG, we count only the explicit PGPA-style preference vector
        as lightweight personalized parameters. Other non-shared modules are
        treated as local non-generic components, but are not counted as
        adapter parameters in the main comparison table.
        """
        return int(self.preference.numel())

    def local_num_parameters(self):
        """
        Number of all local non-shared parameters.

        This can be used for an additional analysis table if you want to report
        the total number of local non-generic parameters.
        """
        total = 0

        for name, param in self.named_parameters():
            if not self._is_shared_key(name):
                total += param.numel()

        return int(total)


FedSSP = FedSSPPyGGNN
FedSSPPyG = FedSSPPyGGNN