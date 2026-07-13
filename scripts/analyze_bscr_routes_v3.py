#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np


KEYS = [
    "raw_agreement",
    "agreement",
    "agreement_gate",
    "band_lambdas",
    "peer_confidence",
    "stability",
    "self_retention",
    "effective_neighbors",
    "peer_top1",
    "peer_top2",
    "peer_gap",
]


def summarize(path):
    data = np.load(path, allow_pickle=False)
    result = {"round": float(np.asarray(data["round"]).item())}
    for key in KEYS:
        if key in data:
            result[key] = float(np.asarray(data[key], dtype=float).mean())

    if "neighbor_mask" in data:
        mask = np.asarray(data["neighbor_mask"], dtype=float)
        result["neighbor_count"] = float(mask.sum(axis=-1).mean())

    if "peer_routes" in data:
        peer = np.asarray(data["peer_routes"], dtype=float)
        entropy = -(peer * np.log(peer + 1e-12)).sum(axis=-1)
        count = (peer > 0).sum(axis=-1)
        result["peer_normalized_entropy"] = float(
            np.where(
                count > 1,
                entropy / (np.log(np.maximum(count, 1)) + 1e-12),
                0.0,
            ).mean()
        )

    if "band_lambdas" in data and "self_retention" in data:
        lambdas = np.asarray(data["band_lambdas"], dtype=float)
        retention = np.asarray(data["self_retention"], dtype=float)
        result["effective_peer_strength"] = float(
            (lambdas * (1.0 - retention)).mean()
        )
        result["effective_self_strength"] = float(
            (lambdas * retention).mean()
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glob", dest="pattern", required=True)
    parser.add_argument("--last", type=int, default=0)
    args = parser.parse_args()

    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files matched: {args.pattern}")

    groups = {}
    for path in files:
        groups.setdefault(str(Path(path).parent.parent), []).append(path)

    all_rows = []
    for experiment, paths in sorted(groups.items()):
        paths = sorted(paths)
        if args.last > 0:
            paths = paths[-args.last:]
        rows = [summarize(path) for path in paths]
        all_rows.extend(rows)
        print(f"\n[{experiment}] snapshots={len(rows)}")
        keys = sorted({k for row in rows for k in row if k != "round"})
        for key in keys:
            values = [row[key] for row in rows if key in row]
            print(f"  {key:30s}: {float(np.mean(values)):.6f}")

    print("\n[ALL]")
    keys = sorted({k for row in all_rows for k in row if k != "round"})
    for key in keys:
        values = [row[key] for row in all_rows if key in row]
        print(f"  {key:30s}: {float(np.mean(values)):.6f}")


if __name__ == "__main__":
    main()