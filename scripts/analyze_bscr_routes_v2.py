#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize FedSLA-BSCR routing diagnostics."
    )
    parser.add_argument("--glob", dest="pattern", required=True)
    parser.add_argument("--last", type=int, default=0)
    return parser.parse_args()


def summarize_file(path: str) -> Dict[str, float]:
    data = np.load(path, allow_pickle=False)
    result: Dict[str, float] = {
        "round": float(np.asarray(data["round"]).item())
    }
    for key in [
        "peer_entropy",
        "peer_confidence",
        "stability",
        "agreement",
        "self_retention",
        "effective_neighbors",
        "peer_top1",
        "peer_top2",
        "peer_gap",
        "band_lambdas",
    ]:
        if key in data:
            result[key] = float(
                np.asarray(data[key], dtype=np.float64).mean()
            )

    if "neighbor_mask" in data:
        mask = np.asarray(data["neighbor_mask"], dtype=np.float64)
        result["neighbor_count"] = float(mask.sum(axis=-1).mean())

    if "peer_routes" in data:
        peer = np.asarray(data["peer_routes"], dtype=np.float64)
        entropy = -(peer * np.log(peer + 1e-12)).sum(axis=-1)
        count = (peer > 0).sum(axis=-1)
        denom = np.log(np.maximum(count, 1))
        normalized = np.where(
            count > 1,
            entropy / (denom + 1e-12),
            0.0,
        )
        result["peer_normalized_entropy"] = float(normalized.mean())

    if "neighbor_mask" in data:
        mask = np.asarray(data["neighbor_mask"], dtype=bool)
        overlaps = []
        for first in range(mask.shape[0]):
            for second in range(first + 1, mask.shape[0]):
                for row in range(mask.shape[1]):
                    a = set(np.flatnonzero(mask[first, row]))
                    b = set(np.flatnonzero(mask[second, row]))
                    union = a | b
                    overlaps.append(
                        1.0 if not union else len(a & b) / len(union)
                    )
        result["cross_band_neighbor_jaccard"] = (
            float(np.mean(overlaps)) if overlaps else float("nan")
        )
    return result


def mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def main() -> None:
    args = parse_args()
    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files matched: {args.pattern}")

    grouped: Dict[str, List[str]] = {}
    for path in files:
        experiment = str(Path(path).parent.parent)
        grouped.setdefault(experiment, []).append(path)

    all_rows: List[Dict[str, float]] = []
    for experiment, paths in sorted(grouped.items()):
        paths = sorted(paths)
        if args.last > 0:
            paths = paths[-args.last:]
        rows = [summarize_file(path) for path in paths]
        all_rows.extend(rows)
        print(f"\n[{experiment}] snapshots={len(rows)}")
        keys = sorted(
            {key for row in rows for key in row if key != "round"}
        )
        for key in keys:
            print(
                f"  {key:30s}: "
                f"{mean([row[key] for row in rows if key in row]):.6f}"
            )

    print("\n[ALL]")
    keys = sorted(
        {key for row in all_rows for key in row if key != "round"}
    )
    for key in keys:
        print(
            f"  {key:30s}: "
            f"{mean([row[key] for row in all_rows if key in row]):.6f}"
        )


if __name__ == "__main__":
    main()