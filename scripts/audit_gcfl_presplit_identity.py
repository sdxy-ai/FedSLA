#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


COMPARE_COLUMNS = [
    "current_train_accuracy",
    "current_val_accuracy",
    "current_test_accuracy",
    "current_train_macro_f1",
    "current_val_macro_f1",
    "current_test_macro_f1",
    "current_worst_test_accuracy",
    "current_worst_test_macro_f1",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["PROTEINS", "NCI1", "DD"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--full-prefix",
        default="decisionv1",
    )
    parser.add_argument(
        "--nosplit-prefix",
        default="decisionv1nosplit",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-10,
    )
    return parser.parse_args()


def resolve_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
) -> str:
    for name in candidates:
        if name in frame.columns:
            return name
    raise KeyError(
        f"Missing one of {list(candidates)}; "
        f"available={frame.columns.tolist()}"
    )


def first_split_round(path: Path) -> int | None:
    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    previous_count = 1

    for index, record in enumerate(records):
        round_id = int(
            record.get(
                "round",
                record.get("current_round", index),
            )
        )
        clusters = record.get(
            "cluster_indices",
            record.get("clusters", []),
        )
        count = len(clusters) if clusters else 1
        events = record.get("split_events", [])

        if events or bool(record.get("split_happened", False)):
            return round_id
        if count > previous_count:
            return round_id

        previous_count = count

    return None


def load_frame(path: Path) -> tuple[pd.DataFrame, str]:
    frame = pd.read_csv(path)
    round_col = resolve_column(
        frame,
        ["current_round", "curr_round", "round"],
    )
    frame = frame.copy()
    frame[round_col] = pd.to_numeric(
        frame[round_col],
        errors="raise",
    ).astype(int)
    frame = (
        frame.sort_values(round_col)
        .drop_duplicates(round_col, keep="last")
        .reset_index(drop=True)
    )
    return frame, round_col


def main() -> None:
    args = parse_args()
    output_dir = (
        args.result_root
        / "analysis_gcfl_nosplit_presplit_identity"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset_name in args.datasets:
        dataset = dataset_name.lower()

        for seed in args.seeds:
            full_dir = args.result_root / (
                f"topo10_{args.full_prefix}_{dataset}_"
                f"gcfl_plus_{args.rounds}r_seed_{seed}"
            )
            nosplit_dir = args.result_root / (
                f"topo10_{args.nosplit_prefix}_{dataset}_"
                f"gcfl_plus_{args.rounds}r_seed_{seed}"
            )

            split_round = first_split_round(
                full_dir / "gcfl_clusters.jsonl"
            )
            full, full_round_col = load_frame(
                full_dir / "metrics.csv"
            )
            nosplit, nosplit_round_col = load_frame(
                nosplit_dir / "metrics.csv"
            )

            full = full.rename(
                columns={full_round_col: "_round"}
            )
            nosplit = nosplit.rename(
                columns={nosplit_round_col: "_round"}
            )

            common_columns = [
                name
                for name in COMPARE_COLUMNS
                if name in full.columns
                and name in nosplit.columns
            ]

            merged = full[
                ["_round", *common_columns]
            ].merge(
                nosplit[
                    ["_round", *common_columns]
                ],
                on="_round",
                suffixes=("_full", "_nosplit"),
                how="inner",
                validate="one_to_one",
            )

            if split_round is None:
                audit = merged.copy()
                audit_end = int(merged["_round"].max())
            else:
                # A split recorded at round r may affect metrics from r onward.
                audit = merged[
                    merged["_round"] < split_round
                ].copy()
                audit_end = split_round - 1

            max_abs = 0.0
            per_column = {}

            for column in common_columns:
                difference = np.abs(
                    audit[f"{column}_full"].to_numpy(dtype=float)
                    - audit[f"{column}_nosplit"].to_numpy(dtype=float)
                )
                value = float(
                    difference.max()
                    if len(difference)
                    else 0.0
                )
                per_column[column] = value
                max_abs = max(max_abs, value)

            status = (
                "PASS_EXACT"
                if max_abs <= args.tolerance
                else "PASS_NUMERIC"
                if max_abs <= 1e-6
                else "FAIL_DIVERGED_BEFORE_SPLIT"
            )

            row = {
                "dataset": dataset_name,
                "seed": seed,
                "first_split_round": (
                    split_round
                    if split_round is not None
                    else -1
                ),
                "audit_round_end": audit_end,
                "audited_round_count": int(len(audit)),
                "max_abs_difference": max_abs,
                "status": status,
            }
            for column, value in per_column.items():
                row[f"max_abs_{column}"] = value
            rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv(
        output_dir / "presplit_identity_audit.csv",
        index=False,
    )

    report = [
        "=" * 140,
        "GCFL+ FULL VS NO-SPLIT PRE-SPLIT IDENTITY AUDIT",
        "=" * 140,
        result.to_string(
            index=False,
            float_format=lambda value: f"{value:.12g}",
        ),
        "",
        "Interpretation:",
        "- PASS_EXACT: trajectories are identical before the first split.",
        "- PASS_NUMERIC: only negligible floating-point differences exist.",
        "- FAIL_DIVERGED_BEFORE_SPLIT: No-Split is not a valid isolated split control.",
        "",
    ]
    text = "\n".join(report)
    print(text)
    (output_dir / "summary.txt").write_text(
        text,
        encoding="utf-8",
    )

    bundle = (
        args.result_root
        / "gcfl_nosplit_presplit_identity_bundle.zip"
    )
    with zipfile.ZipFile(
        bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(output_dir.parent),
                )

    if (
        result["status"]
        == "FAIL_DIVERGED_BEFORE_SPLIT"
    ).any():
        raise SystemExit(2)

    print("Saved:", bundle)


if __name__ == "__main__":
    main()
