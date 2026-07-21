from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict


MANIFEST_FIELDS = [
    "scenario_tag",
    "dataset",
    "client_id",
    "seed",
    "rounds",
    "pattern_requested",
    "pattern_resolved",
    "nominal_corruption_rate",
    "nominal_restore_fraction",
    "graph_count",
    "clean_edge_count",
    "removed_edge_count",
    "restored_edge_count",
    "final_edge_count",
    "actual_corruption_rate",
    "actual_restore_fraction",
    "corruption_operator_gap_mean",
    "final_operator_gap_mean",
    "operator_gap_recovered_fraction_mean",
]


def result_dir_from_args(args) -> Path:
    root = Path(
        getattr(args, "result_root", "./results")
    )
    name = str(
        getattr(args, "exp_name", "hytg_sp_gin_sra")
    )
    seed = getattr(args, "seed", None)
    if seed is not None:
        suffix = f"_seed_{int(seed)}"
        if not name.endswith(suffix):
            name = f"{name}{suffix}"
    return root / name


def append_manifest_row(
    path: Path,
    row: Dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()

    normalized = {
        field: row.get(field, "")
        for field in MANIFEST_FIELDS
    }

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=MANIFEST_FIELDS,
        )
        if not exists:
            writer.writeheader()
        writer.writerow(normalized)
