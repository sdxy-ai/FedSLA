from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch

from openfgl.flcore.hytg_sp_gin.model import ChebyshevGraphBasis
from openfgl.flcore.hytg_sp_gin_csa.utils import stable_entropy


@dataclass(frozen=True)
class DatasetSpectralDescriptor:
    vector: torch.Tensor
    normalized_energy: torch.Tensor
    graph_count: int
    mean_nodes: float
    mean_edges: float
    mean_degree: float
    degree_cv: float
    mean_density: float
    entropy: float

    def as_dict(self):
        return {
            "vector": self.vector.detach().cpu().clone(),
            "normalized_energy": self.normalized_energy.detach().cpu().clone(),
            "graph_count": int(self.graph_count),
            "mean_nodes": float(self.mean_nodes),
            "mean_edges": float(self.mean_edges),
            "mean_degree": float(self.mean_degree),
            "degree_cv": float(self.degree_cv),
            "mean_density": float(self.mean_density),
            "entropy": float(self.entropy),
        }


def _graphs_from_loader(loader) -> Sequence:
    dataset = getattr(loader, "dataset", None)
    if dataset is not None:
        return dataset

    graphs: List[object] = []
    if isinstance(loader, (list, tuple)):
        for item in loader:
            if hasattr(item, "to_data_list"):
                graphs.extend(item.to_data_list())
            elif isinstance(item, (list, tuple)):
                graphs.extend(item)
            else:
                graphs.append(item)
    if not graphs:
        raise RuntimeError("Could not recover graphs from loader")
    return graphs


def _feature_matrix(graph) -> torch.Tensor:
    x = getattr(graph, "x", None)
    nodes = int(getattr(graph, "num_nodes", 0))
    if nodes <= 0 and x is not None:
        nodes = int(x.shape[0])
    if nodes <= 0:
        raise RuntimeError("Graph contains no nodes")
    if x is None:
        return torch.ones(nodes, 1, dtype=torch.float32)
    x = torch.as_tensor(x, dtype=torch.float32).cpu()
    if x.ndim == 1:
        x = x.unsqueeze(1)
    if x.ndim != 2 or x.shape[0] != nodes:
        raise RuntimeError("Unexpected node feature shape")
    return x


@torch.no_grad()
def compute_dataset_descriptor(
    loader,
    order_count: int = 7,
    max_graphs: int = 0,
    eps: float = 1e-8,
) -> DatasetSpectralDescriptor:
    if order_count < 2:
        raise ValueError("order_count must be at least two")
    if max_graphs < 0:
        raise ValueError("max_graphs must be non-negative")

    graphs = _graphs_from_loader(loader)
    basis_builder = ChebyshevGraphBasis(order_count=order_count)

    energy_sum = torch.zeros(order_count, dtype=torch.float64)
    nodes_all: List[float] = []
    edges_all: List[float] = []
    degrees_all: List[float] = []
    degree_cv_all: List[float] = []
    density_all: List[float] = []

    used = 0
    for graph_index in range(len(graphs)):
        if max_graphs > 0 and used >= max_graphs:
            break
        graph = graphs[graph_index]
        if isinstance(graph, tuple):
            graph = graph[0]
        x = _feature_matrix(graph)
        edge_index = torch.as_tensor(
            getattr(graph, "edge_index"),
            dtype=torch.long,
        ).cpu()

        nodes = int(x.shape[0])
        directed_edges = int(edge_index.shape[1])
        undirected_edges = directed_edges / 2.0
        mean_degree = directed_edges / max(1.0, float(nodes))

        if directed_edges > 0:
            degree = torch.bincount(
                edge_index[0],
                minlength=nodes,
            ).float()
        else:
            degree = torch.zeros(nodes, dtype=torch.float32)
        degree_mean = float(degree.mean().item())
        degree_std = float(degree.std(unbiased=False).item())
        degree_cv = degree_std / max(float(eps), degree_mean)
        density = (
            directed_edges / max(1.0, float(nodes * max(1, nodes - 1)))
        )

        x = x / torch.linalg.vector_norm(x).clamp_min(float(eps))
        basis = basis_builder.node_basis(x, edge_index)
        graph_energy = torch.stack(
            [
                torch.sum(value.double() * value.double())
                for value in basis
            ]
        )
        graph_energy = graph_energy / graph_energy.sum().clamp_min(float(eps))
        energy_sum += graph_energy

        nodes_all.append(float(nodes))
        edges_all.append(float(undirected_edges))
        degrees_all.append(float(mean_degree))
        degree_cv_all.append(float(degree_cv))
        density_all.append(float(density))
        used += 1

    if used <= 0:
        raise RuntimeError("Descriptor observed no graphs")

    normalized_energy = (energy_sum / float(used)).float()
    normalized_energy = normalized_energy / normalized_energy.sum().clamp_min(float(eps))
    mean_nodes = float(sum(nodes_all) / used)
    mean_edges = float(sum(edges_all) / used)
    mean_degree = float(sum(degrees_all) / used)
    degree_cv = float(sum(degree_cv_all) / used)
    mean_density = float(sum(density_all) / used)
    entropy = stable_entropy(normalized_energy, eps=eps)

    structural = torch.tensor(
        [
            torch.log1p(torch.tensor(mean_nodes)).item(),
            torch.log1p(torch.tensor(mean_edges)).item(),
            mean_degree,
            degree_cv,
            mean_density,
            entropy,
        ],
        dtype=torch.float32,
    )
    vector = torch.cat([normalized_energy, structural], dim=0)
    return DatasetSpectralDescriptor(
        vector=vector,
        normalized_energy=normalized_energy,
        graph_count=int(used),
        mean_nodes=mean_nodes,
        mean_edges=mean_edges,
        mean_degree=mean_degree,
        degree_cv=degree_cv,
        mean_density=mean_density,
        entropy=entropy,
    )
