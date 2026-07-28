from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


def _graph_hash(edge_index: torch.Tensor, num_nodes: int) -> str:
    edge = edge_index.detach().cpu().to(torch.int64).contiguous()
    digest = hashlib.sha256()
    digest.update(str(int(num_nodes)).encode("utf-8"))
    digest.update(edge.numpy().tobytes())
    return digest.hexdigest()[:20]


def _normalized_laplacian(edge_index: torch.Tensor, num_nodes: int):
    try:
        import scipy.sparse as sp
    except ImportError as exc:
        raise RuntimeError("FedSSP-XN spectral cache requires scipy") from exc

    edge = edge_index.detach().cpu().numpy()
    if edge.size == 0:
        adjacency = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float64)
    else:
        row, col = edge[0], edge[1]
        data = np.ones(row.shape[0], dtype=np.float64)
        adjacency = sp.coo_matrix(
            (data, (row, col)), shape=(num_nodes, num_nodes)
        ).tocsr()
        adjacency = adjacency.maximum(adjacency.transpose())
        adjacency.setdiag(0.0)
        adjacency.eliminate_zeros()

    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    inv_sqrt = np.zeros_like(degree, dtype=np.float64)
    nonzero = degree > 0
    inv_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])
    d_inv = sp.diags(inv_sqrt)
    identity = sp.eye(num_nodes, dtype=np.float64, format="csr")
    return identity - d_inv @ adjacency @ d_inv


def _select_dense(values, vectors, rank: int, spectrum_mode: str):
    if spectrum_mode == "low":
        indices = np.arange(min(rank, values.shape[0]))
    elif spectrum_mode == "balanced":
        low = (rank + 1) // 2
        high = rank // 2
        low_idx = np.arange(min(low, values.shape[0]))
        high_start = max(0, values.shape[0] - high)
        high_idx = np.arange(high_start, values.shape[0])
        indices = np.unique(np.concatenate([low_idx, high_idx]))
    else:
        raise ValueError(f"unknown spectrum_mode={spectrum_mode}")
    indices = indices[:rank]
    return values[indices], vectors[:, indices]


def _compute_eigenpairs(
    edge_index: torch.Tensor,
    num_nodes: int,
    rank: int,
    spectrum_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    try:
        import scipy.sparse.linalg as spla
    except ImportError as exc:
        raise RuntimeError("FedSSP-XN spectral cache requires scipy") from exc

    if num_nodes <= 1:
        return (
            torch.zeros((1,), dtype=torch.float32),
            torch.ones((num_nodes, 1), dtype=torch.float32),
        )

    resolved_rank = max(1, min(int(rank), num_nodes - 1))
    laplacian = _normalized_laplacian(edge_index, num_nodes)

    if num_nodes <= max(512, 2 * resolved_rank + 2):
        values_np, vectors_np = np.linalg.eigh(laplacian.toarray())
        values_np, vectors_np = _select_dense(
            values_np, vectors_np, resolved_rank, spectrum_mode
        )
    elif spectrum_mode == "low":
        values_np, vectors_np = spla.eigsh(
            laplacian,
            k=resolved_rank,
            which="SM",
            tol=1e-5,
            maxiter=max(5000, num_nodes * 3),
        )
    elif spectrum_mode == "balanced":
        low_rank = (resolved_rank + 1) // 2
        high_rank = resolved_rank // 2
        low_values, low_vectors = spla.eigsh(
            laplacian,
            k=low_rank,
            which="SM",
            tol=1e-5,
            maxiter=max(5000, num_nodes * 3),
        )
        if high_rank > 0:
            high_values, high_vectors = spla.eigsh(
                laplacian,
                k=high_rank,
                which="LA",
                tol=1e-5,
                maxiter=max(5000, num_nodes * 3),
            )
            values_np = np.concatenate([low_values, high_values])
            vectors_np = np.concatenate([low_vectors, high_vectors], axis=1)
        else:
            values_np, vectors_np = low_values, low_vectors
    else:
        raise ValueError(f"unknown spectrum_mode={spectrum_mode}")

    order = np.argsort(values_np)
    values_np = np.asarray(values_np[order], dtype=np.float32)
    vectors_np = np.asarray(vectors_np[:, order], dtype=np.float32)
    return torch.from_numpy(values_np), torch.from_numpy(vectors_np)


def load_or_build_eigenpairs(
    *,
    edge_index: torch.Tensor,
    num_nodes: int,
    dataset_name: str,
    rank: int,
    cache_root: str | Path,
    force: bool = False,
    spectrum_mode: str = "balanced",
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    graph_hash = _graph_hash(edge_index, num_nodes)
    safe_name = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(dataset_name)
    )
    path = root / (
        f"{safe_name}_n{num_nodes}_q{int(rank)}_{spectrum_mode}_{graph_hash}.pt"
    )

    if path.is_file() and not force:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        values = payload["eigenvalues"].to(torch.float32)
        vectors = payload["eigenvectors"].to(torch.float32)
        metadata = dict(payload.get("metadata", {}))
        metadata.update({"cache_path": str(path), "cache_hit": True})
        return values, vectors, metadata

    values, vectors = _compute_eigenpairs(
        edge_index, num_nodes, rank, spectrum_mode
    )
    metadata: Dict[str, object] = {
        "dataset": str(dataset_name),
        "num_nodes": int(num_nodes),
        "requested_rank": int(rank),
        "computed_rank": int(values.numel()),
        "graph_hash": graph_hash,
        "laplacian": "symmetric_normalized",
        "spectrum_mode": str(spectrum_mode),
        "cache_path": str(path),
        "cache_hit": False,
    }
    torch.save(
        {
            "eigenvalues": values,
            "eigenvectors": vectors,
            "metadata": metadata,
        },
        path,
    )
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return values, vectors, metadata
