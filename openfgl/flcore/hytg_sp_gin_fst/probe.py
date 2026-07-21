from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch_geometric.utils import get_laplacian


@dataclass(frozen=True)
class ProbeResult:
    normalized_energy: torch.Tensor
    raw_energy: torch.Tensor
    graph_count: int
    entropy: float


def _prepare_batch(
    batch,
    device: torch.device,
    task=None,
):
    prepare = getattr(
        task,
        "_prepare_batch",
        None,
    )
    if callable(prepare):
        return prepare(batch)

    if hasattr(batch, "to"):
        return batch.to(
            device,
            non_blocking=True,
        )

    return batch


def _graph_frobenius_normalize(
    x: torch.Tensor,
    batch_index: torch.Tensor,
    graph_count: int,
    eps: float,
) -> torch.Tensor:
    node_energy = torch.sum(
        x * x,
        dim=1,
    )
    graph_energy = torch.zeros(
        graph_count,
        device=x.device,
        dtype=x.dtype,
    )
    graph_energy.index_add_(
        0,
        batch_index,
        node_energy,
    )
    scale = torch.sqrt(
        graph_energy + eps
    )
    return x / scale[
        batch_index
    ].unsqueeze(1)


def normalize_probe_features(
    x: torch.Tensor,
    batch_index: torch.Tensor,
    graph_count: int,
    mode: str,
    eps: float,
) -> torch.Tensor:
    resolved = str(mode).strip().lower()

    if resolved == "none":
        return x

    if resolved == "row_l2":
        return F.normalize(
            x,
            p=2,
            dim=1,
            eps=eps,
        )

    if resolved == "graph_fro":
        return _graph_frobenius_normalize(
            x,
            batch_index,
            graph_count,
            eps,
        )

    raise ValueError(
        "sp_feature_norm must be one of "
        "{'none','row_l2','graph_fro'}"
    )


def scaled_laplacian_matmul(
    edge_index: torch.Tensor,
    x: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Compute (L_sym-I)X using the fixed upper bound lambda_max=2."""
    lap_edge_index, lap_weight = (
        get_laplacian(
            edge_index,
            normalization="sym",
            num_nodes=num_nodes,
            dtype=x.dtype,
        )
    )

    row = lap_edge_index[0]
    col = lap_edge_index[1]

    lap_x = torch.zeros_like(x)
    lap_x.index_add_(
        0,
        row,
        lap_weight.unsqueeze(1)
        * x[col],
    )

    return lap_x - x


def graph_energy(
    x: torch.Tensor,
    batch_index: torch.Tensor,
    graph_count: int,
) -> torch.Tensor:
    node_energy = torch.sum(
        x * x,
        dim=1,
    )
    output = torch.zeros(
        graph_count,
        device=x.device,
        dtype=x.dtype,
    )
    output.index_add_(
        0,
        batch_index,
        node_energy,
    )
    return output


@torch.no_grad()
def compute_spectral_energy(
    model,
    loader: Iterable,
    device: torch.device,
    order_count: int,
    feature_norm: str = "graph_fro",
    eps: float = 1e-8,
    max_batches: int = 0,
    task=None,
) -> ProbeResult:
    """Measure graph-averaged Chebyshev energy on local training graphs."""
    if order_count < 2:
        raise ValueError(
            "sp_k must be at least 2"
        )
    if eps <= 0.0:
        raise ValueError(
            "sp_eps must be positive"
        )
    if max_batches < 0:
        raise ValueError(
            "sp_max_batches must be non-negative"
        )
    if not hasattr(model, "encode_nodes"):
        raise RuntimeError(
            "Spectral probe requires "
            "model.encode_nodes(data)"
        )

    was_training = bool(model.training)
    model.eval()

    energy_sum = torch.zeros(
        order_count,
        dtype=torch.float64,
    )
    graph_total = 0

    for batch_id, raw_batch in enumerate(
        loader
    ):
        if (
            max_batches > 0
            and batch_id >= max_batches
        ):
            break

        batch = _prepare_batch(
            raw_batch,
            device,
            task=task,
        )
        node_embedding = (
            model.encode_nodes(batch)
        )

        batch_index = batch.batch.long()
        graph_count = int(
            getattr(
                batch,
                "num_graphs",
                int(
                    batch_index.max().item()
                )
                + 1,
            )
        )
        if graph_count <= 0:
            continue

        node_embedding = (
            normalize_probe_features(
                node_embedding,
                batch_index,
                graph_count,
                mode=feature_norm,
                eps=eps,
            )
        )

        z_previous = node_embedding
        energy_sum[0] += (
            graph_energy(
                z_previous,
                batch_index,
                graph_count,
            )
            .double()
            .sum()
            .cpu()
        )

        z_current = (
            scaled_laplacian_matmul(
                batch.edge_index,
                z_previous,
                num_nodes=int(
                    node_embedding.size(0)
                ),
            )
        )
        energy_sum[1] += (
            graph_energy(
                z_current,
                batch_index,
                graph_count,
            )
            .double()
            .sum()
            .cpu()
        )

        for order in range(
            2,
            order_count,
        ):
            z_next = (
                2.0
                * scaled_laplacian_matmul(
                    batch.edge_index,
                    z_current,
                    num_nodes=int(
                        node_embedding.size(0)
                    ),
                )
                - z_previous
            )
            energy_sum[order] += (
                graph_energy(
                    z_next,
                    batch_index,
                    graph_count,
                )
                .double()
                .sum()
                .cpu()
            )
            z_previous = z_current
            z_current = z_next

        graph_total += graph_count

    if was_training:
        model.train()

    if graph_total <= 0:
        raise RuntimeError(
            "Spectral probe observed no graphs"
        )

    raw_energy = (
        energy_sum
        / float(graph_total)
    ).float()
    if not torch.isfinite(
        raw_energy
    ).all():
        raise RuntimeError(
            "Non-finite raw spectral energy"
        )

    normalized = raw_energy / (
        raw_energy.sum() + eps
    )
    entropy = float(
        -torch.sum(
            normalized
            * torch.log(
                normalized + eps
            )
        ).item()
    )

    return ProbeResult(
        normalized_energy=(
            normalized.detach().cpu()
        ),
        raw_energy=(
            raw_energy.detach().cpu()
        ),
        graph_count=int(graph_total),
        entropy=entropy,
    )


def spectral_update_fingerprint(
    before: ProbeResult,
    after: ProbeResult,
    eps: float = 1e-8,
    mode: str = "log_delta",
) -> torch.Tensor:
    if (
        before.normalized_energy.shape
        != after.normalized_energy.shape
    ):
        raise ValueError(
            "Probe energy dimensions differ"
        )

    resolved = str(mode).strip().lower()
    energy_before = (
        before.normalized_energy.float()
    )
    energy_after = (
        after.normalized_energy.float()
    )

    if resolved == "log_delta":
        fingerprint = (
            torch.log(
                energy_after + eps
            )
            - torch.log(
                energy_before + eps
            )
        )
    elif resolved == "delta":
        fingerprint = (
            energy_after - energy_before
        )
    elif resolved == "after":
        fingerprint = energy_after
    else:
        raise ValueError(
            "sp_signature_mode must be one of "
            "{'log_delta','delta','after'}"
        )

    if not torch.isfinite(
        fingerprint
    ).all():
        raise RuntimeError(
            "Non-finite spectral fingerprint"
        )

    return fingerprint.detach().cpu()
