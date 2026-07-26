
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )

from openfgl.flcore.hytg_sp_gin.client import (
    HyTGSPGINClient,
)


def graph(label: int, value: float) -> Data:
    return Data(
        x=torch.tensor(
            [
                [value, 0.0],
                [0.0, value],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(
            [
                [0, 1],
                [1, 0],
            ],
            dtype=torch.long,
        ),
        y=torch.tensor(
            [label],
            dtype=torch.long,
        ),
    )


def make_client(seed: int, client_id: int):
    client = HyTGSPGINClient.__new__(
        HyTGSPGINClient
    )
    client.args = SimpleNamespace(
        seed=seed,
        batch_size=4,
    )
    client.client_id = client_id
    client.calibration_ratio = 0.2
    client.calibration_seed_offset = (
        410003
    )
    client.calibration_min_graphs = 2
    client._calibration_split_seed = (
        seed
        + client.calibration_seed_offset
        + client_id * 1009
    )
    client._spectral_train_loader_cache = (
        None
    )
    client._spectral_calibration_loader_cache = (
        None
    )
    client._spectral_train_indices = []
    client._calibration_indices = []
    client._calibration_split_digest = ""
    client._spectral_train_graph_count = 0
    client._calibration_graph_count = 0
    client._spectral_train_label_hist = {}
    client._calibration_label_hist = {}
    client._spectral_eval_split = "none"
    client.gate_eval_source = "calibration"
    return client


def main() -> None:
    dataset = [
        graph(
            label=index % 2,
            value=float(index + 1),
        )
        for index in range(20)
    ]
    loader = DataLoader(
        dataset,
        batch_size=5,
        shuffle=False,
    )

    torch.manual_seed(123)
    rng_before = (
        torch.get_rng_state().clone()
    )

    first = make_client(
        seed=2,
        client_id=3,
    )
    train_loader, calibration_loader = (
        first._build_calibration_loaders(
            loader
        )
    )

    rng_after = (
        torch.get_rng_state().clone()
    )
    torch.testing.assert_close(
        rng_after,
        rng_before,
        rtol=0.0,
        atol=0.0,
    )

    train_indices = set(
        first._spectral_train_indices
    )
    calibration_indices = set(
        first._calibration_indices
    )

    assert train_indices
    assert calibration_indices
    assert train_indices.isdisjoint(
        calibration_indices
    )
    assert (
        train_indices
        | calibration_indices
    ) == set(range(len(dataset)))
    assert (
        first._spectral_train_graph_count
        + first._calibration_graph_count
        == len(dataset)
    )
    assert (
        first._spectral_eval_split
        == "train_calibration"
    )
    assert (
        first._spectral_train_label_hist
        == {"0": 8, "1": 8}
    )
    assert (
        first._calibration_label_hist
        == {"0": 2, "1": 2}
    )

    train_seen = sum(
        int(batch.y.numel())
        for batch in train_loader
    )
    calibration_seen = sum(
        int(batch.y.numel())
        for batch in calibration_loader
    )
    assert train_seen == 16
    assert calibration_seen == 4

    second = make_client(
        seed=2,
        client_id=3,
    )
    second._build_calibration_loaders(
        loader
    )

    assert (
        second._spectral_train_indices
        == first._spectral_train_indices
    )
    assert (
        second._calibration_indices
        == first._calibration_indices
    )
    assert (
        second._calibration_split_digest
        == first._calibration_split_digest
    )

    different_seed = make_client(
        seed=1,
        client_id=3,
    )
    different_seed._build_calibration_loaders(
        loader
    )

    assert (
        different_seed
        ._calibration_split_digest
        != first._calibration_split_digest
    )

    def forbidden_val_loader():
        raise AssertionError(
            "Official validation loader was accessed "
            "in calibration mode"
        )

    first._val_loader = (
        forbidden_val_loader
    )
    protocol_train, protocol_gate = (
        first._spectral_protocol_loaders(
            loader,
            probe_loader=None,
        )
    )
    assert (
        protocol_train
        is first._spectral_train_loader_cache
    )
    assert (
        protocol_gate
        is first._spectral_calibration_loader_cache
    )

    print(
        "PASS: v2.1 calibration split is deterministic, "
        "stratified, disjoint, complete, preserves global RNG, "
        "and does not access the official validation loader"
    )


if __name__ == "__main__":
    main()
