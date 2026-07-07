from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch


def _iter_graphs(dataset: Any, max_graphs: Optional[int] = None):
    """
    Safely iterate graph dataset.

    Supports:
    - list / tuple of PyG Data
    - PyG Dataset / InMemoryDataset
    - sliced PyG dataset
    """
    if dataset is None:
        return

    n = len(dataset)

    if max_graphs is not None:
        n = min(n, int(max_graphs))

    for idx in range(n):
        yield dataset[idx]


def normalized_laplacian_eigvals(data: Any) -> torch.Tensor:
    """
    Compute eigenvalues of normalized Laplacian for one PyG graph.

    L = I - D^{-1/2} A D^{-1/2}

    This dense implementation is intended for small graph classification
    datasets such as TUDataset. For large graphs, replace it with Lanczos
    or stochastic spectral density estimation.
    """
    if not hasattr(data, "edge_index"):
        return torch.empty(0)

    edge_index = data.edge_index.detach().cpu()

    if hasattr(data, "num_nodes") and data.num_nodes is not None:
        num_nodes = int(data.num_nodes)
    elif hasattr(data, "x") and data.x is not None:
        num_nodes = int(data.x.size(0))
    else:
        if edge_index.numel() == 0:
            return torch.empty(0)
        num_nodes = int(edge_index.max().item()) + 1

    if num_nodes <= 0:
        return torch.empty(0)

    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float)

    if edge_index.numel() > 0:
        row, col = edge_index[0], edge_index[1]
        valid = (
            (row >= 0)
            & (row < num_nodes)
            & (col >= 0)
            & (col < num_nodes)
        )
        row = row[valid]
        col = col[valid]

        adj[row, col] = 1.0

    # Treat graph as undirected for spectral density.
    adj = ((adj + adj.t()) > 0).float()

    # Remove self-loops before constructing normalized Laplacian.
    adj.fill_diagonal_(0.0)

    deg = adj.sum(dim=1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0

    norm_adj = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)
    lap = torch.eye(num_nodes, dtype=torch.float) - norm_adj

    eigvals = torch.linalg.eigvalsh(lap)
    eigvals = eigvals.clamp(min=0.0, max=2.0)

    return eigvals


def client_spectral_histogram(
    dataset: Any,
    bins: int = 20,
    max_graphs: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Estimate empirical spectral density by frequency histogram.

    Args:
        dataset: local graph dataset.
        bins: number of frequency bins in [0, 2].
        max_graphs: optional maximum number of graphs for speed.

    Returns:
        centers: [bins]
        density: [bins], sum to 1 if valid
        num_graphs_used: int
    """
    bins = int(bins)

    if bins <= 0:
        raise ValueError("bins must be positive.")

    hist = torch.zeros(bins, dtype=torch.float)
    num_graphs_used = 0

    for data in _iter_graphs(dataset, max_graphs=max_graphs):
        eigvals = normalized_laplacian_eigvals(data)

        if eigvals.numel() == 0:
            continue

        h = torch.histc(eigvals, bins=bins, min=0.0, max=2.0)
        hist += h
        num_graphs_used += 1

    total = hist.sum()

    if total > 0:
        density = hist / total
    else:
        density = hist

    edges = torch.linspace(0.0, 2.0, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    return centers, density, num_graphs_used


def chebyshev_basis(lambdas: torch.Tensor, K: int) -> torch.Tensor:
    """
    Compute Chebyshev basis T_k(lambda_scaled).

    Normalized Laplacian eigenvalues are in [0, 2].
    Chebyshev polynomials are defined on [-1, 1].
    We use lambda_scaled = lambda - 1.
    """
    K = int(K)

    if K <= 0:
        raise ValueError("K must be positive.")

    lambdas = lambdas.float()
    lambdas_scaled = lambdas - 1.0

    basis = []

    T0 = torch.ones_like(lambdas_scaled)
    basis.append(T0)

    if K > 1:
        T1 = lambdas_scaled
        basis.append(T1)

    for _ in range(2, K):
        Tk = 2.0 * lambdas_scaled * basis[-1] - basis[-2]
        basis.append(Tk)

    return torch.stack(basis, dim=0)


def _batched_adapter_delta(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute A @ B for both 2D and 3D adapter formats.

    Supported:
    - A: [K, r], B: [r, out] -> [K, out]
    - A: [K, in, r], B: [K, r, out] -> [K, in, out]
    """
    if A.dim() == 2 and B.dim() == 2:
        return A @ B

    if A.dim() == 3 and B.dim() == 3:
        return torch.matmul(A, B)

    raise ValueError(
        f"Unsupported adapter shapes: A={tuple(A.shape)}, B={tuple(B.shape)}"
    )


def get_global_theta(layer: Any) -> Optional[torch.Tensor]:
    """
    Get global spectral coefficients from a FedSLA layer.
    """
    if not hasattr(layer, "Theta_g"):
        return None

    return layer.Theta_g.detach()


def get_personalized_theta(layer: Any) -> Optional[torch.Tensor]:
    """
    Get personalized spectral coefficients.

    Priority:
    1. layer.personalized_theta()
    2. Theta_g + alpha * A @ B
    3. Theta_g
    """
    theta_g = get_global_theta(layer)

    if theta_g is None:
        return None

    if hasattr(layer, "personalized_theta") and callable(layer.personalized_theta):
        theta_i = layer.personalized_theta()
        return theta_i.detach()

    if hasattr(layer, "A") and hasattr(layer, "B"):
        alpha = float(getattr(layer, "alpha", 1.0))
        delta = _batched_adapter_delta(layer.A, layer.B)
        return (theta_g + alpha * delta.detach()).detach()

    return theta_g.detach()


def theta_to_coefficients(theta: torch.Tensor, reduce: str = "mean") -> torch.Tensor:
    """
    Convert matrix-valued Chebyshev coefficients to scalar coefficients.

    Args:
        theta:
            - [K]
            - [K, out]
            - [K, in, out]
        reduce:
            - "mean": signed channel mean, preserves sign.
            - "abs_mean": mean absolute value.
            - "fro": Frobenius norm.

    Returns:
        coeff: [K]
    """
    theta = theta.detach().float().cpu()

    if theta.dim() == 1:
        return theta

    if theta.dim() == 2:
        if reduce == "mean":
            return theta.mean(dim=1)
        if reduce == "abs_mean":
            return theta.abs().mean(dim=1)
        if reduce in ["fro", "fro_norm", "norm"]:
            return torch.linalg.norm(theta, dim=1)

    if theta.dim() == 3:
        if reduce == "mean":
            return theta.mean(dim=(1, 2))
        if reduce == "abs_mean":
            return theta.abs().mean(dim=(1, 2))
        if reduce in ["fro", "fro_norm", "norm"]:
            return torch.linalg.norm(theta, dim=(1, 2))

    raise ValueError(
        f"Unsupported theta shape {tuple(theta.shape)} or reduce={reduce}"
    )


def response_from_theta(
    theta: torch.Tensor,
    lambdas: torch.Tensor,
    reduce: str = "mean",
) -> torch.Tensor:
    """
    Compute scalar frequency response h(lambda).

    h(lambda) = sum_k coeff_k T_k(lambda)
    """
    coeff = theta_to_coefficients(theta, reduce=reduce)
    K = coeff.numel()

    basis = chebyshev_basis(lambdas.cpu(), K=K)
    response = torch.sum(coeff.view(K, 1) * basis, dim=0)

    return response.detach().cpu()


def spectral_mismatch_for_layer(
    layer: Any,
    lambdas: torch.Tensor,
    density: torch.Tensor,
    reduce: str = "mean",
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """
    Compute spectral response mismatch for one FedSLA layer.

    Delta_i^2 = sum_b mu_i(lambda_b) |h_i(lambda_b) - h_g(lambda_b)|^2
    """
    theta_g = get_global_theta(layer)
    theta_i = get_personalized_theta(layer)

    if theta_g is None or theta_i is None:
        raise ValueError("Layer does not contain FedSLA spectral parameters.")

    h_g = response_from_theta(theta_g, lambdas, reduce=reduce)
    h_i = response_from_theta(theta_i, lambdas, reduce=reduce)

    density = density.detach().float().cpu()

    delta = torch.sum(density * (h_i - h_g) ** 2).item()

    return float(delta), h_g, h_i


def find_spectral_layers(
    model: torch.nn.Module,
    layer_names: Optional[Any] = None,
) -> List[Tuple[str, Any]]:
    """
    Find layers containing Theta_g.

    Args:
        model: torch model.
        layer_names:
            None: use all layers with Theta_g.
            str: comma-separated layer names, e.g. "conv2,conv3".
            list/tuple/set: selected names.
    """
    selected = None

    if layer_names is not None:
        if isinstance(layer_names, str):
            selected = set([x.strip() for x in layer_names.split(",") if x.strip()])
        elif isinstance(layer_names, (list, tuple, set)):
            selected = set(layer_names)
        else:
            raise ValueError(f"Unsupported layer_names type: {type(layer_names)}")

    layers = []

    for name, module in model.named_modules():
        if not hasattr(module, "Theta_g"):
            continue

        if selected is not None and name not in selected:
            continue

        layers.append((name, module))

    return layers


def _get_client_dataset(client: Any):
    """
    Get local dataset from OpenFGL client.
    """
    if hasattr(client.task, "splitted_data"):
        splitted_data = client.task.splitted_data
        if isinstance(splitted_data, dict) and "data" in splitted_data:
            return splitted_data["data"]

    if hasattr(client.task, "data"):
        return client.task.data

    return None


def compute_client_spectral_report(
    client: Any,
    client_id: int,
    round_id: int,
    bins: int = 20,
    max_graphs: Optional[int] = None,
    layer_names: Optional[Any] = None,
    reduce: str = "mean",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Compute spectral mismatch rows and response rows for one client.

    Returns:
        summary_rows:
            one row for each spectral layer.
        response_rows:
            one row for each client-layer-frequency bin.
    """
    dataset = _get_client_dataset(client)

    if dataset is None:
        return [], []

    lambdas, density, num_graphs_used = client_spectral_histogram(
        dataset,
        bins=bins,
        max_graphs=max_graphs,
    )

    if density.sum() <= 0:
        return [], []

    model = client.task.model
    layers = find_spectral_layers(model, layer_names=layer_names)

    summary_rows = []
    response_rows = []

    for layer_name, layer in layers:
        try:
            delta, h_g, h_i = spectral_mismatch_for_layer(
                layer=layer,
                lambdas=lambdas,
                density=density,
                reduce=reduce,
            )
        except Exception as exc:
            summary_rows.append(
                {
                    "round": round_id,
                    "client_id": client_id,
                    "layer": layer_name,
                    "spectral_delta": None,
                    "num_graphs_used": num_graphs_used,
                    "bins": bins,
                    "error": str(exc),
                }
            )
            continue

        summary_rows.append(
            {
                "round": round_id,
                "client_id": client_id,
                "layer": layer_name,
                "spectral_delta": delta,
                "num_graphs_used": num_graphs_used,
                "bins": bins,
                "reduce": reduce,
            }
        )

        for b in range(lambdas.numel()):
            response_rows.append(
                {
                    "round": round_id,
                    "client_id": client_id,
                    "layer": layer_name,
                    "bin": int(b),
                    "lambda": float(lambdas[b].item()),
                    "density": float(density[b].item()),
                    "h_global": float(h_g[b].item()),
                    "h_personal": float(h_i[b].item()),
                    "diff": float((h_i[b] - h_g[b]).item()),
                    "squared_diff": float((h_i[b] - h_g[b]).pow(2).item()),
                }
            )

    return summary_rows, response_rows


def compute_clients_spectral_report(
    clients: Iterable[Any],
    round_id: int,
    bins: int = 20,
    max_graphs: Optional[int] = None,
    layer_names: Optional[Any] = None,
    reduce: str = "mean",
) -> Tuple[Dict[str, float], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Compute spectral report for all clients.

    Returns:
        summary:
            aggregate statistics.
        summary_rows:
            layer-level rows.
        response_rows:
            frequency response rows.
    """
    all_summary_rows: List[Dict[str, Any]] = []
    all_response_rows: List[Dict[str, Any]] = []

    for client_id, client in enumerate(clients):
        summary_rows, response_rows = compute_client_spectral_report(
            client=client,
            client_id=client_id,
            round_id=round_id,
            bins=bins,
            max_graphs=max_graphs,
            layer_names=layer_names,
            reduce=reduce,
        )

        all_summary_rows.extend(summary_rows)
        all_response_rows.extend(response_rows)

    valid_deltas = [
        row["spectral_delta"]
        for row in all_summary_rows
        if row.get("spectral_delta") is not None
    ]

    if len(valid_deltas) == 0:
        summary = {
            "spectral_delta_mean": 0.0,
            "spectral_delta_max": 0.0,
            "spectral_delta_min": 0.0,
            "spectral_delta_std": 0.0,
        }
    else:
        deltas = torch.tensor(valid_deltas, dtype=torch.float)
        summary = {
            "spectral_delta_mean": float(deltas.mean().item()),
            "spectral_delta_max": float(deltas.max().item()),
            "spectral_delta_min": float(deltas.min().item()),
            "spectral_delta_std": float(deltas.std(unbiased=False).item()),
        }

    return summary, all_summary_rows, all_response_rows