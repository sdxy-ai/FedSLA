#!/usr/bin/env python3

from openfgl.flcore.fedsla_xn.data import (
    load_cross_network_dataset,
)


expected = {
    "Cora": (2708, 1433, 7),
    "CiteSeer": (3312, 3703, 6),
    "PubMed": (19717, 500, 3),
}

for name, target in expected.items():
    data = load_cross_network_dataset(
        name=name,
        root="./data/fedsla_xn",
    )

    actual = (
        int(data.num_nodes),
        int(data.num_node_features),
        int(data.y.max().item()) + 1,
    )

    if actual != target:
        raise RuntimeError(
            f"{name}: actual={actual}, "
            f"expected={target}"
        )

    print(
        f"[OK] {name:10s} "
        f"nodes={data.num_nodes:6d} "
        f"edges={data.num_edges:7d} "
        f"features="
        f"{data.num_node_features:5d} "
        f"classes="
        f"{int(data.y.max().item()) + 1}"
    )

print("PASS: LINQS offline loading")
