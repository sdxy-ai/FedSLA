#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import torch


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO_ROOT = Path.cwd()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate canonical local train/validation/test JSON splits "
            "for OpenFGL graph_fl_topology_skew."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="./data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./results/canonical_splits"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )
    parser.add_argument(
        "--split",
        type=str,
        default="0.6-0.2-0.2",
    )
    parser.add_argument(
        "--partition-seed",
        type=int,
        default=0,
        help=(
            "Seed used only when OpenFGL must create the topology client "
            "partition for the first time. All train/val/test seeds reuse "
            "the same client partition."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_split(text: str) -> tuple[float, float, float]:
    normalized = (
        str(text)
        .replace(",", "-")
        .replace(":", "-")
        .replace("/", "-")
    )
    values = [
        float(value)
        for value in normalized.split("-")
        if value.strip()
    ]

    if len(values) != 3:
        raise ValueError(
            f"Expected three split ratios, got {values}"
        )

    train_ratio, val_ratio, test_ratio = values
    total = train_ratio + val_ratio + test_ratio

    if not np.isclose(total, 1.0, atol=1e-8):
        raise ValueError(
            f"Split ratios must sum to one, got {total}"
        )

    if min(values) < 0.0:
        raise ValueError(
            "Split ratios must be non-negative"
        )

    return train_ratio, val_ratio, test_ratio


def build_openfgl_args(
    *,
    data_root: str,
    dataset: str,
    clients: int,
    split: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        root=data_root,
        scenario="graph_fl",
        task="graph_cls",
        dataset=[dataset],
        simulation_mode="graph_fl_topology_skew",
        num_clients=int(clients),
        skew_alpha=0.5,
        dirichlet_alpha=0.5,
        louvain_resolution=1.0,
        metis_num_coms=int(clients),
        train_val_test=split,
        split=split,
    )


def local_labels(local_dataset) -> np.ndarray:
    labels = getattr(
        local_dataset,
        "y",
        None,
    )

    if labels is not None:
        return (
            torch.as_tensor(labels)
            .detach()
            .cpu()
            .reshape(-1)
            .numpy()
            .astype(np.int64)
        )

    values = []

    for index in range(len(local_dataset)):
        graph = local_dataset[index]
        label = torch.as_tensor(
            graph.y
        ).detach().cpu().reshape(-1)

        if label.numel() != 1:
            raise ValueError(
                f"Graph {index} has non-scalar label shape "
                f"{tuple(label.shape)}"
            )

        values.append(int(label.item()))

    return np.asarray(
        values,
        dtype=np.int64,
    )


def class_count(
    local_dataset,
    labels: np.ndarray,
) -> int:
    stored = getattr(
        local_dataset,
        "num_global_classes",
        None,
    )

    if stored is not None:
        return int(stored)

    if labels.size == 0:
        raise ValueError(
            "Cannot infer class count from empty labels"
        )

    return int(labels.max()) + 1


def histogram(
    labels: np.ndarray,
    indices: Iterable[int],
) -> dict[str, int]:
    index_array = np.asarray(
        list(indices),
        dtype=np.int64,
    )

    if index_array.size == 0:
        return {}

    selected = labels[index_array]
    unique, counts = np.unique(
        selected,
        return_counts=True,
    )

    return {
        str(int(label)): int(count)
        for label, count in zip(
            unique,
            counts,
        )
    }


def split_one_dataset(
    *,
    dataset: str,
    clients: int,
    seeds: list[int],
    data_root: str,
    output_dir: Path,
    split_text: str,
    partition_seed: int,
    force: bool,
):
    from openfgl.data.distributed_dataset_loader import (
        FGLDataset,
    )

    train_ratio, val_ratio, test_ratio = (
        parse_split(split_text)
    )

    # Build or load exactly one client topology partition. Different split
    # seeds change only local train/validation/test membership.
    set_seed(partition_seed)

    fgl_args = build_openfgl_args(
        data_root=data_root,
        dataset=dataset,
        clients=clients,
        split=split_text,
    )
    fgl_dataset = FGLDataset(fgl_args)

    if len(fgl_dataset.local_data) != clients:
        raise RuntimeError(
            f"{dataset}: OpenFGL produced "
            f"{len(fgl_dataset.local_data)} clients, expected {clients}"
        )

    labels_by_client: dict[int, np.ndarray] = {}
    classes_by_client: dict[int, int] = {}

    for client_id in range(clients):
        local_dataset = (
            fgl_dataset.local_data[client_id]
        )
        labels = local_labels(local_dataset)

        if len(labels) != len(local_dataset):
            raise RuntimeError(
                f"{dataset} client {client_id}: "
                f"labels={len(labels)} graphs={len(local_dataset)}"
            )

        labels_by_client[client_id] = labels
        classes_by_client[client_id] = (
            class_count(
                local_dataset,
                labels,
            )
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    created_paths: list[Path] = []

    for seed in seeds:
        output_path = (
            output_dir
            / f"topo_{dataset}{clients}_seed{seed}.json"
        )

        if output_path.exists() and not force:
            print(
                f"[SKIP EXISTS] {output_path}"
            )
            created_paths.append(output_path)
            continue

        # This matches GraphClsTask.local_graph_train_val_test_split():
        # one global NumPy stream, clients processed in order, classes in order.
        set_seed(seed)

        client_records = []

        for client_id in range(clients):
            labels = labels_by_client[client_id]
            num_graphs = int(labels.size)
            num_classes = classes_by_client[
                client_id
            ]

            train_idx: list[int] = []
            val_idx: list[int] = []
            test_idx: list[int] = []

            for class_id in range(num_classes):
                class_indices = np.flatnonzero(
                    labels == class_id
                ).astype(np.int64).tolist()

                np.random.shuffle(
                    class_indices
                )

                class_size = len(
                    class_indices
                )
                train_end = int(
                    train_ratio * class_size
                )
                val_end = int(
                    (
                        train_ratio
                        + val_ratio
                    )
                    * class_size
                )
                test_end = min(
                    class_size,
                    int(
                        (
                            train_ratio
                            + val_ratio
                            + test_ratio
                        )
                        * class_size
                    ),
                )

                train_idx.extend(
                    class_indices[:train_end]
                )
                val_idx.extend(
                    class_indices[
                        train_end:val_end
                    ]
                )
                test_idx.extend(
                    class_indices[
                        val_end:test_end
                    ]
                )

            # GraphClsTask first builds masks and then converts masks to
            # indices. That conversion returns ascending local indices.
            train_idx = sorted(
                int(value)
                for value in train_idx
            )
            val_idx = sorted(
                int(value)
                for value in val_idx
            )
            test_idx = sorted(
                int(value)
                for value in test_idx
            )

            combined = (
                train_idx
                + val_idx
                + test_idx
            )

            if len(combined) != num_graphs:
                raise RuntimeError(
                    f"{dataset} seed {seed} client {client_id}: "
                    f"split covers {len(combined)} of {num_graphs} graphs"
                )

            if len(set(combined)) != num_graphs:
                raise RuntimeError(
                    f"{dataset} seed {seed} client {client_id}: "
                    "duplicate or missing local graph indices"
                )

            if combined and (
                min(combined) < 0
                or max(combined) >= num_graphs
            ):
                raise RuntimeError(
                    f"{dataset} seed {seed} client {client_id}: "
                    "index outside local dataset range"
                )

            if not train_idx:
                raise RuntimeError(
                    f"{dataset} seed {seed} client {client_id}: "
                    "empty training split"
                )

            record = {
                "client_id": int(client_id),
                "dataset": str(dataset),
                "num_graphs": int(
                    num_graphs
                ),
                "train_idx": train_idx,
                "val_idx": val_idx,
                "test_idx": test_idx,
                "label_hist": histogram(
                    labels,
                    range(num_graphs),
                ),
                "train_label_hist": histogram(
                    labels,
                    train_idx,
                ),
                "val_label_hist": histogram(
                    labels,
                    val_idx,
                ),
                "test_label_hist": histogram(
                    labels,
                    test_idx,
                ),
            }
            client_records.append(record)

            print(
                f"[split] dataset={dataset} "
                f"seed={seed} client={client_id} "
                f"graphs={num_graphs} "
                f"train/val/test="
                f"{len(train_idx)}/"
                f"{len(val_idx)}/"
                f"{len(test_idx)} "
                f"labels={record['label_hist']}"
            )

        payload = {
            "name": (
                f"topology-skew-{dataset}-"
                f"{clients}-seed{seed}"
            ),
            "dataset": str(dataset),
            "seed": int(seed),
            "partition_seed": int(
                partition_seed
            ),
            "scenario": "graph_fl",
            "task": "graph_cls",
            "simulation": (
                "graph_fl_topology_skew"
            ),
            "num_clients": int(clients),
            "split": str(split_text),
            "split_ratios": {
                "train": float(
                    train_ratio
                ),
                "val": float(
                    val_ratio
                ),
                "test": float(
                    test_ratio
                ),
            },
            "index_scope": (
                "client_local"
            ),
            "clients": client_records,
        }

        temporary = output_path.with_suffix(
            output_path.suffix + ".tmp"
        )
        temporary.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(output_path)

        print(
            f"[SAVED] {output_path}"
        )
        created_paths.append(output_path)

    return created_paths


def main() -> None:
    args = parse_args()

    repo_root = args.repo_root.resolve()

    if not (
        repo_root
        / "openfgl"
    ).is_dir():
        raise FileNotFoundError(
            f"Not an OpenFGL repository: "
            f"{repo_root}"
        )

    if str(repo_root) not in sys.path:
        sys.path.insert(
            0,
            str(repo_root),
        )

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else repo_root / args.output_dir
    )

    all_paths: list[Path] = []

    for dataset in args.datasets:
        all_paths.extend(
            split_one_dataset(
                dataset=str(dataset),
                clients=int(args.clients),
                seeds=[
                    int(seed)
                    for seed in args.seeds
                ],
                data_root=str(
                    args.data_root
                ),
                output_dir=output_dir,
                split_text=str(args.split),
                partition_seed=int(
                    args.partition_seed
                ),
                force=bool(args.force),
            )
        )

    print("\nGenerated canonical splits:")

    for path in all_paths:
        print(path)


if __name__ == "__main__":
    main()