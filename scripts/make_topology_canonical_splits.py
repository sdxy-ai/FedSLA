#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate canonical local train/val/test split files for graph_fl_topology_skew.

The split indices are local indices inside each client's local_data[client_id],
which matches GraphClsTask fixed split logic.

Outputs:
  results/canonical_splits/topo_PROTEINS5_seed0.json
  results/canonical_splits/topo_PROTEINS5_seed1.json
  results/canonical_splits/topo_PROTEINS5_seed2.json
  results/canonical_splits/topo_NCI15_seed0.json
  ...
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from openfgl.data.distributed_dataset_loader import FGLDataset


def stratified_split_indices(y, seed, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2):
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    n = len(y)

    train_idx, val_idx, test_idx = [], [], []

    for c in sorted(np.unique(y).tolist()):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)

        n_c = len(idx)
        n_train = int(train_ratio * n_c)
        n_val = int(val_ratio * n_c)

        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train:n_train + n_val].tolist())
        test_idx.extend(idx[n_train + n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    all_idx = train_idx + val_idx + test_idx
    assert len(all_idx) == len(set(all_idx))
    assert min(all_idx) >= 0
    assert max(all_idx) < n

    return train_idx, val_idx, test_idx


def build_args(root, dataset, clients):
    return SimpleNamespace(
        root=root,
        scenario="graph_fl",
        task="graph_cls",
        dataset=[dataset],
        simulation_mode="graph_fl_topology_skew",
        num_clients=clients,
        skew_alpha=0.5,
        dirichlet_alpha=0.5,
        louvain_resolution=1.0,
        metis_num_coms=clients,
        train_val_test="0.6-0.2-0.2",
        split="0.6-0.2-0.2",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results/canonical_splits")
    parser.add_argument("--datasets", type=str, default="PROTEINS,NCI1")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--train_ratio", type=float, default=0.6)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    for dataset in datasets:
      ds_args = build_args(args.root, dataset, args.clients)
      fgl_dataset = FGLDataset(ds_args)

      for seed in seeds:
        split_obj = {
            "name": f"topo_{dataset}{args.clients}",
            "seed": seed,
            "dataset": dataset,
            "clients": [],
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
        }

        for client_id in range(args.clients):
            local_data = fgl_dataset.local_data[client_id]
            y = local_data.y.cpu().numpy() if hasattr(local_data.y, "cpu") else np.asarray(local_data.y)

            train_idx, val_idx, test_idx = stratified_split_indices(
                y=y,
                seed=seed + client_id * 1009,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
            )

            split_obj["clients"].append({
                "client_id": client_id,
                "dataset": dataset,
                "num_graphs": len(local_data),
                "train_idx": train_idx,
                "val_idx": val_idx,
                "test_idx": test_idx,
            })

            print(
                f"dataset={dataset} seed={seed} client={client_id} "
                f"n={len(local_data)} train/val/test="
                f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)}"
            )

        out_path = out_dir / f"topo_{dataset}{args.clients}_seed{seed}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(split_obj, f, indent=2, ensure_ascii=False)

        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()