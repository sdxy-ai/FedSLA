#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create canonical train/val/test split files for BPN cross-domain experiments.

Each dataset is one client:
  client 0: BZR
  client 1: PROTEINS
  client 2: NCI1

Output:
  results/canonical_splits/bpn_seed0.json
  results/canonical_splits/bpn_seed1.json
  results/canonical_splits/bpn_seed2.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from torch_geometric.datasets import TUDataset


def split_indices(n, seed, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-8

    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = idx[:n_train].tolist()
    val_idx = idx[n_train:n_train + n_val].tolist()
    test_idx = idx[n_train + n_val:].tolist()

    return train_idx, val_idx, test_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results/canonical_splits")
    parser.add_argument("--datasets", type=str, default="BZR,PROTEINS,NCI1")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--train_ratio", type=float, default=0.6)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    root = Path(args.datapath) / "TUDataset"

    for seed in seeds:
        split_obj = {
            "name": "BPN",
            "seed": seed,
            "datasets": datasets,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "clients": [],
        }

        for client_id, dataset_name in enumerate(datasets):
            dataset = TUDataset(str(root), dataset_name)
            n = len(dataset)

            train_idx, val_idx, test_idx = split_indices(
                n=n,
                seed=seed,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
            )

            split_obj["clients"].append(
                {
                    "client_id": client_id,
                    "dataset": dataset_name,
                    "num_graphs": n,
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                    "test_idx": test_idx,
                }
            )

            print(
                f"seed={seed} client={client_id} dataset={dataset_name} "
                f"n={n} train/val/test={len(train_idx)}/{len(val_idx)}/{len(test_idx)}"
            )

        out_path = out_dir / f"bpn_seed{seed}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(split_obj, f, indent=2, ensure_ascii=False)

        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()