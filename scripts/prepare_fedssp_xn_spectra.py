#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openfgl.flcore.fedsla_xn import build_scenario_clients
from openfgl.flcore.fedssp_xn import load_or_build_eigenpairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="mix6,mix10")
    parser.add_argument("--data-root", default="./data/fedsla_xn")
    parser.add_argument(
        "--cache-root", default="./data/fedsla_xn/fedssp_xn_spectra"
    )
    parser.add_argument("--eigen-rank", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", type=int, default=0)
    args = parser.parse_args()

    records = []
    seen = set()
    for scenario in [token.strip() for token in args.scenarios.split(",") if token.strip()]:
        graphs = build_scenario_clients(
            scenario,
            data_root=args.data_root,
            seed=args.seed,
            train_ratio=0.30,
            calibration_ratio=0.10,
            val_ratio=0.20,
            test_ratio=0.40,
        )
        for graph in graphs:
            key = (graph.dataset_name, int(graph.data.num_nodes))
            if key in seen:
                continue
            seen.add(key)
            values, vectors, metadata = load_or_build_eigenpairs(
                edge_index=graph.data.edge_index,
                num_nodes=int(graph.data.num_nodes),
                dataset_name=graph.dataset_name,
                rank=args.eigen_rank,
                cache_root=args.cache_root,
                force=bool(args.force),
            )
            metadata = dict(metadata)
            metadata.update(
                {
                    "scenario_seen": scenario,
                    "eigenvalue_min": float(values.min()),
                    "eigenvalue_max": float(values.max()),
                    "eigenvector_shape": list(vectors.shape),
                }
            )
            records.append(metadata)
            print(
                f"dataset={graph.dataset_name} n={graph.data.num_nodes} "
                f"q={values.numel()} hit={metadata['cache_hit']}"
            )

    output = Path(args.cache_root) / "spectral_cache_manifest.json"
    output.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[FEDSSP-XN SPECTRA READY] {output}")


if __name__ == "__main__":
    main()
