#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np


KEYS = [
    "agreement",
    "raw_agreement",
    "peer_confidence",
    "peer_conf_gate",
    "band_lambdas",
    "lambda_self",
    "lambda_peer",
    "stability",
    "self_retention",
    "effective_neighbors",
    "peer_gap",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--glob", dest="pattern", required=True)
    parser.add_argument("--last", type=int, default=0)
    args = parser.parse_args()

    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files matched: {args.pattern}")
    if args.last > 0:
        files = files[-args.last:]

    rows = []
    for path in files:
        data = np.load(path, allow_pickle=False)
        row = {}
        for key in KEYS:
            if key in data:
                row[key] = float(
                    np.asarray(
                        data[key],
                        dtype=float,
                    ).mean()
                )
        if "neighbor_mask" in data:
            row["neighbor_count"] = float(
                np.asarray(
                    data["neighbor_mask"],
                    dtype=float,
                ).sum(axis=-1).mean()
            )
        rows.append(row)

    print(
        f"[{Path(files[0]).parent.parent}] "
        f"snapshots={len(files)}"
    )
    for key in sorted(
        {key for row in rows for key in row}
    ):
        values = [
            row[key]
            for row in rows
            if key in row
        ]
        print(
            f"  {key:30s}: "
            f"{float(np.mean(values)):.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())