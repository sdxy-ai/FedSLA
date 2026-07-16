#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


COLUMNS = [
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
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--full-prefix", default="pairv2full")
    parser.add_argument("--nosplit-prefix", default="pairv2nosplit")
    parser.add_argument("--exact-tolerance", type=float, default=1e-12)
    parser.add_argument("--numeric-tolerance", type=float, default=1e-7)
    return parser.parse_args()


def resolve(frame: pd.DataFrame, candidates: Iterable[str]) -> str:
    for name in candidates:
        if name in frame.columns:
            return name
    raise KeyError(
        f"Missing {list(candidates)}; available={frame.columns.tolist()}"
    )


def read_metrics(path: Path) -> tuple[pd.DataFrame, str]:
    frame = pd.read_csv(path)
    round_col = resolve(frame, ["current_round", "curr_round", "round"])
    frame = frame.copy()
    frame[round_col] = pd.to_numeric(
        frame[round_col], errors="raise"
    ).astype(int)
    frame = (
        frame.sort_values(round_col)
        .drop_duplicates(round_col, keep="last")
        .reset_index(drop=True)
    )
    return frame, round_col


def read_split_round(path: Path) -> int | None:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    previous = 1
    for index, record in enumerate(records):
        round_id = int(
            record.get("round", record.get("current_round", index))
        )
        clusters = record.get(
            "cluster_indices", record.get("clusters", [])
        )
        count = len(clusters) if clusters else 1
        if (
            record.get("split_events")
            or bool(record.get("split_happened", False))
            or count > previous
        ):
            return round_id
        previous = count
    return None


def check_nosplit(path: Path, clients: int) -> None:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = list(range(clients))
    for record in records:
        clusters = record.get(
            "cluster_indices", record.get("clusters", [])
        )
        if len(clusters) != 1:
            raise RuntimeError(
                f"No-Split produced {len(clusters)} clusters "
                f"at round {record.get('round')}"
            )
        if sorted(int(value) for value in clusters[0]) != expected:
            raise RuntimeError("No-Split cluster membership is invalid")
        if record.get("split_events") or record.get("split_happened"):
            raise RuntimeError("No-Split logged a split event")


def main() -> None:
    args = parse_args()
    dataset = args.dataset.lower()
    output_dir = (
        args.result_root / "analysis_gcfl_pairv2_identity"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    detail_rows = []

    for seed in args.seeds:
        full_dir = args.result_root / (
            f"topo{args.clients}_{args.full_prefix}_{dataset}_"
            f"gcfl_plus_{args.rounds}r_seed_{seed}"
        )
        nosplit_dir = args.result_root / (
            f"topo{args.clients}_{args.nosplit_prefix}_{dataset}_"
            f"gcfl_plus_{args.rounds}r_seed_{seed}"
        )

        check_nosplit(
            nosplit_dir / "gcfl_clusters.jsonl",
            args.clients,
        )
        split_round = read_split_round(
            full_dir / "gcfl_clusters.jsonl"
        )

        full, full_round_col = read_metrics(full_dir / "metrics.csv")
        nosplit, nosplit_round_col = read_metrics(
            nosplit_dir / "metrics.csv"
        )
        full = full.rename(columns={full_round_col: "_round"})
        nosplit = nosplit.rename(columns={nosplit_round_col: "_round"})

        common = [
            name for name in COLUMNS
            if name in full.columns and name in nosplit.columns
        ]
        merged = full[["_round", *common]].merge(
            nosplit[["_round", *common]],
            on="_round",
            suffixes=("_full", "_nosplit"),
            validate="one_to_one",
        )
        audit = (
            merged
            if split_round is None
            else merged[merged["_round"] < split_round]
        )

        first_difference_round = -1
        first_difference_column = ""
        first_difference_abs = 0.0
        maximum = 0.0

        for _, record in audit.iterrows():
            for column in common:
                difference = abs(
                    float(record[f"{column}_full"])
                    - float(record[f"{column}_nosplit"])
                )
                maximum = max(maximum, difference)
                detail_rows.append({
                    "dataset": args.dataset,
                    "seed": seed,
                    "round": int(record["_round"]),
                    "column": column,
                    "abs_difference": difference,
                })
                if (
                    first_difference_round < 0
                    and difference > args.exact_tolerance
                ):
                    first_difference_round = int(record["_round"])
                    first_difference_column = column
                    first_difference_abs = difference

        if maximum <= args.exact_tolerance:
            status = "PASS_EXACT"
        elif maximum <= args.numeric_tolerance:
            status = "PASS_NUMERIC"
        else:
            status = "FAIL_DIVERGED_BEFORE_SPLIT"

        rows.append({
            "dataset": args.dataset,
            "seed": seed,
            "first_split_round": -1 if split_round is None else split_round,
            "audited_rounds": int(len(audit)),
            "first_difference_round": first_difference_round,
            "first_difference_column": first_difference_column,
            "first_difference_abs": first_difference_abs,
            "max_abs_difference": maximum,
            "status": status,
        })

    summary = pd.DataFrame(rows)
    details = pd.DataFrame(detail_rows)
    summary.to_csv(output_dir / "identity_summary.csv", index=False)
    details.to_csv(output_dir / "per_round_column_differences.csv", index=False)

    text = "\n".join([
        "=" * 150,
        "PAIRED GCFL+ FULL VS NO-SPLIT PRE-SPLIT IDENTITY",
        "=" * 150,
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.12g}",
        ),
        "",
    ])
    print(text)
    (output_dir / "summary.txt").write_text(text, encoding="utf-8")

    bundle = args.result_root / "gcfl_pairv2_identity_bundle.zip"
    with zipfile.ZipFile(
        bundle, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(
                    path, path.relative_to(output_dir.parent)
                )

    if (
        summary["status"] == "FAIL_DIVERGED_BEFORE_SPLIT"
    ).any():
        raise SystemExit(2)

    print("Saved:", bundle)


if __name__ == "__main__":
    main()
