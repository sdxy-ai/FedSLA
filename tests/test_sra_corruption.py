from __future__ import annotations

import torch
from torch_geometric.data import Data

from openfgl.flcore.hytg_sp_gin_sra.corruption import (
    SRAClientConfig,
    canonical_undirected_edges,
    transform_graph,
)


def make_graph():
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 0, 0, 2],
            [1, 0, 2, 1, 3, 2, 0, 3, 2, 0],
        ],
        dtype=torch.long,
    )
    return Data(
        x=torch.ones(4, 3),
        edge_index=edge_index,
        y=torch.tensor([0]),
    )


def config(restore):
    return SRAClientConfig(
        requested_pattern="uniform",
        resolved_pattern="uniform",
        corruption_rate=0.5,
        restore_fraction=restore,
        base_seed=7,
        seed_offset=11,
        low_degree_power=1.0,
        min_remaining_edges=1,
    )


graph = make_graph()
clean = canonical_undirected_edges(
    graph.edge_index,
    graph.num_nodes,
)

g0, s0 = transform_graph(
    graph, config(0.0), client_id=1, graph_id=2
)
g5, s5 = transform_graph(
    graph, config(0.5), client_id=1, graph_id=2
)
g1, s1 = transform_graph(
    graph, config(1.0), client_id=1, graph_id=2
)

e0 = canonical_undirected_edges(
    g0.edge_index, g0.num_nodes
)
e5 = canonical_undirected_edges(
    g5.edge_index, g5.num_nodes
)
e1 = canonical_undirected_edges(
    g1.edge_index, g1.num_nodes
)

assert e0.size(1) <= e5.size(1) <= e1.size(1)
assert e1.size(1) == clean.size(1)
assert s0["removed_edge_count"] == s1["removed_edge_count"]
assert s0["restored_edge_count"] == 0
assert s1["restored_edge_count"] == s1["removed_edge_count"]
assert s1["final_operator_gap"] < 1e-12

g0_repeat, _ = transform_graph(
    graph, config(0.0), client_id=1, graph_id=2
)
assert torch.equal(g0.edge_index, g0_repeat.edge_index)

print("PASS: SRA corruption determinism and nested restoration")
