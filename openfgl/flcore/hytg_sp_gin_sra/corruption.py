from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from typing import Dict, List, Tuple

import torch
from torch_geometric.utils import to_undirected

from .dataset import GraphListDataset


@dataclass(frozen=True)
class SRAClientConfig:
    requested_pattern: str
    resolved_pattern: str
    corruption_rate: float
    restore_fraction: float
    base_seed: int
    seed_offset: int
    low_degree_power: float
    min_remaining_edges: int


def _parse_csv(raw: str) -> List[str]:
    return [
        token.strip()
        for token in str(raw).split(",")
        if token.strip()
    ]


def _client_value(
    raw: str,
    client_id: int,
    default: str,
) -> str:
    values = _parse_csv(raw)
    if not values:
        return str(default)
    if len(values) == 1:
        return values[0]
    if client_id >= len(values):
        raise ValueError(
            "Client-specific SRA setting has fewer values "
            f"than clients: client_id={client_id}, values={values}"
        )
    return values[int(client_id)]


def resolve_client_config(
    args,
    client_id: int,
) -> SRAClientConfig:
    requested = _client_value(
        os.environ.get(
            "SRA_CLIENT_PATTERNS",
            os.environ.get("SRA_PATTERN", "uniform"),
        ),
        client_id,
        "uniform",
    ).strip().lower()

    if requested == "mixed":
        resolved = (
            "uniform"
            if int(client_id) % 2 == 0
            else "low_degree"
        )
    elif requested in {"clean", "none"}:
        resolved = "clean"
    else:
        resolved = requested

    if resolved not in {
        "clean",
        "uniform",
        "low_degree",
    }:
        raise ValueError(
            "SRA_PATTERN must be one of "
            "{clean,uniform,low_degree,mixed}"
        )

    corruption_rate = float(
        _client_value(
            os.environ.get(
                "SRA_CLIENT_CORRUPTION_RATES",
                os.environ.get("SRA_CORRUPTION_RATE", "0"),
            ),
            client_id,
            "0",
        )
    )
    restore_fraction = float(
        _client_value(
            os.environ.get(
                "SRA_CLIENT_RESTORE_FRACTIONS",
                os.environ.get("SRA_RESTORE_FRACTION", "0"),
            ),
            client_id,
            "0",
        )
    )

    if resolved == "clean":
        corruption_rate = 0.0
        restore_fraction = 0.0

    if not 0.0 <= corruption_rate <= 1.0:
        raise ValueError("SRA corruption rate must be in [0,1]")
    if not 0.0 <= restore_fraction <= 1.0:
        raise ValueError("SRA restore fraction must be in [0,1]")

    return SRAClientConfig(
        requested_pattern=requested,
        resolved_pattern=resolved,
        corruption_rate=float(corruption_rate),
        restore_fraction=float(restore_fraction),
        base_seed=int(getattr(args, "seed", 0)),
        seed_offset=int(
            os.environ.get("SRA_SEED_OFFSET", "730001")
        ),
        low_degree_power=float(
            os.environ.get("SRA_LOW_DEGREE_POWER", "1.0")
        ),
        min_remaining_edges=int(
            os.environ.get("SRA_MIN_REMAINING_EDGES", "1")
        ),
    )


def _stable_seed(
    config: SRAClientConfig,
    client_id: int,
    graph_id: int,
) -> int:
    payload = (
        f"seed={config.base_seed};"
        f"offset={config.seed_offset};"
        f"client={int(client_id)};"
        f"graph={int(graph_id)};"
        f"pattern={config.resolved_pattern};"
        f"rate={config.corruption_rate:.12f}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    ) % ((1 << 63) - 1)


def canonical_undirected_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    edge_index = edge_index.detach().cpu().long()
    source = edge_index[0]
    target = edge_index[1]
    non_loop = source != target
    source = source[non_loop]
    target = target[non_loop]

    if source.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    low = torch.minimum(source, target)
    high = torch.maximum(source, target)
    keys = low * int(num_nodes) + high
    unique_keys = torch.unique(keys, sorted=True)

    return torch.stack(
        [
            torch.div(
                unique_keys,
                int(num_nodes),
                rounding_mode="floor",
            ),
            unique_keys % int(num_nodes),
        ],
        dim=0,
    ).long()


def _normalized_adjacency_entries(
    undirected_edges: torch.Tensor,
    num_nodes: int,
) -> Dict[int, float]:
    if undirected_edges.numel() == 0:
        return {}

    degree = torch.zeros(
        int(num_nodes),
        dtype=torch.float64,
    )
    u = undirected_edges[0].long()
    v = undirected_edges[1].long()
    one = torch.ones(u.numel(), dtype=torch.float64)
    degree.index_add_(0, u, one)
    degree.index_add_(0, v, one)

    entries: Dict[int, float] = {}
    for left, right in zip(u.tolist(), v.tolist()):
        denom = math.sqrt(
            max(float(degree[left].item()), 1.0)
            * max(float(degree[right].item()), 1.0)
        )
        key = int(left) * int(num_nodes) + int(right)
        entries[key] = 1.0 / denom
    return entries


def normalized_operator_gap(
    clean_edges: torch.Tensor,
    other_edges: torch.Tensor,
    num_nodes: int,
    eps: float = 1e-12,
) -> float:
    """Relative Frobenius perturbation of normalized adjacency.

    Since ``L_sym = I - D^{-1/2} A D^{-1/2}``, this is also the
    perturbation of the non-identity part of the normalized Laplacian.
    """

    clean_entries = _normalized_adjacency_entries(
        clean_edges,
        num_nodes,
    )
    other_entries = _normalized_adjacency_entries(
        other_edges,
        num_nodes,
    )
    keys = set(clean_entries) | set(other_entries)

    diff_sq = 0.0
    clean_sq = 0.0
    for key in keys:
        clean_value = float(clean_entries.get(key, 0.0))
        other_value = float(other_entries.get(key, 0.0))
        # Each canonical undirected edge represents two directed entries.
        diff_sq += 2.0 * (clean_value - other_value) ** 2
        clean_sq += 2.0 * clean_value ** 2

    return float(
        math.sqrt(diff_sq)
        / (math.sqrt(clean_sq) + float(eps))
    )


def _removal_order(
    clean_edges: torch.Tensor,
    num_nodes: int,
    remove_count: int,
    pattern: str,
    generator: torch.Generator,
    low_degree_power: float,
) -> torch.Tensor:
    edge_count = int(clean_edges.size(1))
    if remove_count <= 0:
        return torch.empty(0, dtype=torch.long)

    if pattern == "uniform":
        return torch.randperm(
            edge_count,
            generator=generator,
        )[:remove_count]

    if pattern == "low_degree":
        u = clean_edges[0].long()
        v = clean_edges[1].long()
        degree = torch.zeros(
            int(num_nodes),
            dtype=torch.float64,
        )
        one = torch.ones(edge_count, dtype=torch.float64)
        degree.index_add_(0, u, one)
        degree.index_add_(0, v, one)

        degree_sum = degree[u] + degree[v]
        weights = torch.pow(
            degree_sum.clamp_min(1.0),
            -float(low_degree_power),
        )
        return torch.multinomial(
            weights,
            num_samples=int(remove_count),
            replacement=False,
            generator=generator,
        ).long()

    raise ValueError(f"Unsupported SRA pattern: {pattern}")


def _strip_unused_edge_attributes(graph):
    """Remove edge fields unused by the SRA GIN backbone.

    Topology corruption changes edge_index. Keeping the original edge-level
    attributes would either make their lengths inconsistent with edge_index or
    make PyG batches contain different schemas across graphs.
    """
    for key in (
        "edge_attr",
        "edge_weight",
        "edge_type",
    ):
        if key in graph:
            del graph[key]
    return graph


def transform_graph(
    graph,
    config: SRAClientConfig,
    client_id: int,
    graph_id: int,
) -> Tuple[object, Dict[str, float]]:
    transformed = _strip_unused_edge_attributes(
        graph.clone()
    )
    num_nodes = int(transformed.num_nodes)

    clean_edges = canonical_undirected_edges(
        transformed.edge_index,
        num_nodes,
    )
    clean_count = int(clean_edges.size(1))

    if (
        config.corruption_rate <= 0.0
        or clean_count <= config.min_remaining_edges
    ):
        return transformed, {
            "clean_edge_count": float(clean_count),
            "removed_edge_count": 0.0,
            "restored_edge_count": 0.0,
            "final_edge_count": float(clean_count),
            "actual_corruption_rate": 0.0,
            "corruption_operator_gap": 0.0,
            "final_operator_gap": 0.0,
            "operator_gap_recovered_fraction": 0.0,
        }

    max_remove = max(
        0,
        clean_count - int(config.min_remaining_edges),
    )
    remove_count = int(
        round(clean_count * config.corruption_rate)
    )
    if config.corruption_rate > 0.0 and max_remove > 0:
        remove_count = max(1, remove_count)
    remove_count = min(max_remove, remove_count)

    generator = torch.Generator()
    generator.manual_seed(
        _stable_seed(config, client_id, graph_id)
    )
    removed_indices = _removal_order(
        clean_edges=clean_edges,
        num_nodes=num_nodes,
        remove_count=remove_count,
        pattern=config.resolved_pattern,
        generator=generator,
        low_degree_power=config.low_degree_power,
    )

    retained_mask = torch.ones(
        clean_count,
        dtype=torch.bool,
    )
    retained_mask[removed_indices] = False
    retained_edges = clean_edges[:, retained_mask]
    removed_edges = clean_edges[:, removed_indices]

    restore_count = int(
        round(remove_count * config.restore_fraction)
    )
    restore_count = max(
        0,
        min(remove_count, restore_count),
    )
    restored_edges = removed_edges[:, :restore_count]

    corrupted_edges = retained_edges
    final_canonical = torch.cat(
        [retained_edges, restored_edges],
        dim=1,
    )
    final_canonical = canonical_undirected_edges(
        final_canonical,
        num_nodes,
    )

    if final_canonical.numel() == 0:
        final_edge_index = torch.empty(
            (2, 0),
            dtype=torch.long,
        )
    else:
        final_edge_index = to_undirected(
            final_canonical,
            num_nodes=num_nodes,
        ).long()

    transformed.edge_index = final_edge_index

    corruption_gap = normalized_operator_gap(
        clean_edges,
        corrupted_edges,
        num_nodes,
    )
    final_gap = normalized_operator_gap(
        clean_edges,
        final_canonical,
        num_nodes,
    )
    recovered = (
        0.0
        if corruption_gap <= 1e-12
        else max(
            0.0,
            min(
                1.0,
                1.0 - final_gap / corruption_gap,
            ),
        )
    )

    return transformed, {
        "clean_edge_count": float(clean_count),
        "removed_edge_count": float(remove_count),
        "restored_edge_count": float(restore_count),
        "final_edge_count": float(
            final_canonical.size(1)
        ),
        "actual_corruption_rate": float(
            remove_count / max(clean_count, 1)
        ),
        "corruption_operator_gap": float(
            corruption_gap
        ),
        "final_operator_gap": float(final_gap),
        "operator_gap_recovered_fraction": float(
            recovered
        ),
    }


def transform_dataset(
    dataset,
    config: SRAClientConfig,
    client_id: int,
) -> Tuple[GraphListDataset, Dict[str, float]]:
    graphs = []
    graph_stats: List[Dict[str, float]] = []

    for graph_id in range(len(dataset)):
        transformed, stats = transform_graph(
            graph=dataset[graph_id],
            config=config,
            client_id=client_id,
            graph_id=graph_id,
        )
        graphs.append(transformed)
        graph_stats.append(stats)

    clean_total = sum(
        row["clean_edge_count"] for row in graph_stats
    )
    removed_total = sum(
        row["removed_edge_count"] for row in graph_stats
    )
    restored_total = sum(
        row["restored_edge_count"] for row in graph_stats
    )
    final_total = sum(
        row["final_edge_count"] for row in graph_stats
    )

    def mean(name: str) -> float:
        return (
            float(
                sum(row[name] for row in graph_stats)
                / len(graph_stats)
            )
            if graph_stats
            else 0.0
        )

    aggregate = {
        "graph_count": int(len(graphs)),
        "clean_edge_count": int(clean_total),
        "removed_edge_count": int(removed_total),
        "restored_edge_count": int(restored_total),
        "final_edge_count": int(final_total),
        "actual_corruption_rate": float(
            removed_total / max(clean_total, 1.0)
        ),
        "actual_restore_fraction": float(
            restored_total / max(removed_total, 1.0)
            if removed_total > 0
            else 0.0
        ),
        "corruption_operator_gap_mean": mean(
            "corruption_operator_gap"
        ),
        "final_operator_gap_mean": mean(
            "final_operator_gap"
        ),
        "operator_gap_recovered_fraction_mean": mean(
            "operator_gap_recovered_fraction"
        ),
    }

    return (
        GraphListDataset(
            graphs,
            source_dataset=dataset,
        ),
        aggregate,
    )
