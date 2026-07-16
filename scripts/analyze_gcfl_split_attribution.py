#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=Path(
            "results/analysis_smoothed_val_selection_robustness/"
            "per_seed_smoothed_selection.csv"
        ),
    )
    parser.add_argument(
        "--full-prefix",
        default="decisionv1",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
    )
    return parser.parse_args()


def read_first_split(
    result_root: Path,
    dataset: str,
    seed: int,
    prefix: str,
    rounds: int,
) -> dict:
    path = result_root / (
        f"topo10_{prefix}_{dataset.lower()}_"
        f"gcfl_plus_{rounds}r_seed_{seed}/"
        "gcfl_clusters.jsonl"
    )
    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    previous_count = 1
    first = None
    max_count = 1
    final_count = 1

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
        max_count = max(max_count, count)
        final_count = count
        events = record.get("split_events", [])

        if first is None and (
            events
            or bool(record.get("split_happened", False))
            or count > previous_count
        ):
            first = round_id

        previous_count = count

    return {
        "first_split_round": -1 if first is None else first,
        "ever_split": int(first is not None),
        "max_cluster_count": max_count,
        "final_cluster_count": final_count,
    }


def paired_summary(
    paired: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    components = [
        "gcfl_total_gain",
        "base_implementation_gain",
        "dynamic_split_gain",
        "v20_gain",
        "v20_gap_to_gcfl",
    ]

    for (
        dataset,
        window,
    ), group in paired.groupby(
        ["dataset", "selection_window"],
        sort=True,
    ):
        for metric in ["test_f1", "worst_f1"]:
            for component in components:
                column = f"{component}_{metric}_pp"
                values = group[column].to_numpy(dtype=float)
                rows.append({
                    "dataset": dataset,
                    "selection_window": int(window),
                    "metric": metric,
                    "component": component,
                    "mean_pp": float(values.mean()),
                    "std_pp": float(
                        values.std(ddof=1)
                        if len(values) > 1
                        else 0.0
                    ),
                    "wins": int((values > 1e-10).sum()),
                    "ties": int(
                        np.isclose(
                            values,
                            0.0,
                            atol=1e-10,
                        ).sum()
                    ),
                    "losses": int((values < -1e-10).sum()),
                })
    return pd.DataFrame(rows)


def classify_dataset(
    group: pd.DataFrame,
) -> dict:
    test_base = float(
        group["base_implementation_gain_test_f1_pp"].mean()
    )
    test_split = float(
        group["dynamic_split_gain_test_f1_pp"].mean()
    )
    test_total = float(
        group["gcfl_total_gain_test_f1_pp"].mean()
    )
    test_v20_gap = float(
        group["v20_gap_to_gcfl_test_f1_pp"].mean()
    )
    worst_base = float(
        group["base_implementation_gain_worst_f1_pp"].mean()
    )
    worst_split = float(
        group["dynamic_split_gain_worst_f1_pp"].mean()
    )
    split_positive_seeds = int(
        (
            group["dynamic_split_gain_test_f1_pp"]
            > 1e-10
        ).sum()
    )

    if test_total <= 0.0:
        attribution = "NO_GCFL_ADVANTAGE"
    elif (
        test_split >= 0.50
        and split_positive_seeds >= 2
        and test_split > test_base
    ):
        attribution = "DYNAMIC_CLUSTERING_DOMINANT"
    elif (
        test_base >= 0.50
        and test_base >= test_split
    ):
        attribution = "BASE_IMPLEMENTATION_DOMINANT"
    elif (
        test_base > 0.0
        and test_split > 0.0
    ):
        attribution = "MIXED_BASE_AND_CLUSTERING"
    elif test_split > 0.0:
        attribution = "CLUSTERING_ONLY_WEAK"
    else:
        attribution = "BASE_ONLY_OR_SPLIT_HURTS"

    if (
        attribution
        in {
            "DYNAMIC_CLUSTERING_DOMINANT",
            "MIXED_BASE_AND_CLUSTERING",
        }
        and test_v20_gap <= -0.50
    ):
        next_step = (
            "IMPLEMENT_UPDATE_SEQUENCE_PLUS_SPECTRAL_"
            "SOFT_PERSONALIZED_BACKBONE"
        )
    elif attribution == "BASE_IMPLEMENTATION_DOMINANT":
        next_step = (
            "ALIGN_BASE_MODEL_AND_OPTIMIZER_PROTOCOL_"
            "BEFORE_NEW_ALGORITHM"
        )
    elif test_v20_gap >= -0.50:
        next_step = (
            "CURRENT_V20_IS_CLOSE_KEEP_AS_EFFICIENT_METHOD"
        )
    else:
        next_step = (
            "DO_NOT_TUNE_LOCAL_GATE_DIAGNOSE_BASE_PATH"
        )

    denominator = test_total
    split_share = (
        test_split / denominator
        if abs(denominator) > 1e-12
        else np.nan
    )
    base_share = (
        test_base / denominator
        if abs(denominator) > 1e-12
        else np.nan
    )

    return {
        "gcfl_total_test_gain_pp": test_total,
        "base_implementation_test_gain_pp": test_base,
        "dynamic_split_test_gain_pp": test_split,
        "base_share_of_gcfl_test_gain": base_share,
        "split_share_of_gcfl_test_gain": split_share,
        "v20_minus_gcfl_test_pp": test_v20_gap,
        "base_implementation_worst_gain_pp": worst_base,
        "dynamic_split_worst_gain_pp": worst_split,
        "split_positive_test_seeds": split_positive_seeds,
        "attribution": attribution,
        "next_step": next_step,
    }


def main() -> None:
    args = parse_args()
    selection_path = (
        args.selection_file
        if args.selection_file.is_absolute()
        else Path.cwd() / args.selection_file
    )
    raw = pd.read_csv(selection_path)

    required_methods = {
        "alpha0",
        "v20_graph_spectral",
        "gcfl_plus",
        "gcfl_plus_nosplit",
    }
    actual_methods = set(raw["method"].unique())
    missing = required_methods - actual_methods
    if missing:
        raise RuntimeError(
            f"Missing methods in selection file: {sorted(missing)}"
        )

    pivot = raw.pivot(
        index=[
            "dataset",
            "seed",
            "selection_window",
        ],
        columns="method",
        values=[
            "test_f1",
            "worst_f1",
            "selected_round",
        ],
    )

    rows = []
    for index, values in pivot.iterrows():
        dataset, seed, window = index
        row = {
            "dataset": dataset,
            "seed": int(seed),
            "selection_window": int(window),
        }

        for metric in ["test_f1", "worst_f1"]:
            alpha = float(values[(metric, "alpha0")])
            v20 = float(
                values[(metric, "v20_graph_spectral")]
            )
            full = float(values[(metric, "gcfl_plus")])
            nosplit = float(
                values[(metric, "gcfl_plus_nosplit")]
            )

            row[f"gcfl_total_gain_{metric}_pp"] = (
                full - alpha
            ) * 100.0
            row[
                f"base_implementation_gain_{metric}_pp"
            ] = (nosplit - alpha) * 100.0
            row[f"dynamic_split_gain_{metric}_pp"] = (
                full - nosplit
            ) * 100.0
            row[f"v20_gain_{metric}_pp"] = (
                v20 - alpha
            ) * 100.0
            row[f"v20_gap_to_gcfl_{metric}_pp"] = (
                v20 - full
            ) * 100.0

        row["gcfl_selected_round"] = int(
            values[("selected_round", "gcfl_plus")]
        )
        row["nosplit_selected_round"] = int(
            values[
                ("selected_round", "gcfl_plus_nosplit")
            ]
        )
        split_info = read_first_split(
            args.result_root,
            dataset,
            int(seed),
            args.full_prefix,
            args.rounds,
        )
        row.update(split_info)
        row["gcfl_selection_before_first_split"] = int(
            split_info["first_split_round"] >= 0
            and row["gcfl_selected_round"]
            < split_info["first_split_round"]
        )
        rows.append(row)

    paired = pd.DataFrame(rows)
    component_summary = paired_summary(paired)

    decisions = []
    for (
        dataset,
        window,
    ), group in paired.groupby(
        ["dataset", "selection_window"],
        sort=True,
    ):
        decision = {
            "dataset": dataset,
            "selection_window": int(window),
        }
        decision.update(classify_dataset(group))
        decision["gcfl_selections_before_split"] = int(
            group["gcfl_selection_before_first_split"].sum()
        )
        decision["gcfl_ever_split_seeds"] = int(
            group["ever_split"].sum()
        )
        decisions.append(decision)

    decision_frame = pd.DataFrame(decisions)

    output_dir = (
        args.result_root
        / "analysis_gcfl_split_attribution"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    paired.to_csv(
        output_dir / "per_seed_component_decomposition.csv",
        index=False,
    )
    component_summary.to_csv(
        output_dir / "component_mean_std.csv",
        index=False,
    )
    decision_frame.to_csv(
        output_dir / "attribution_and_next_step.csv",
        index=False,
    )

    report = [
        "=" * 170,
        "GCFL+ ADVANTAGE DECOMPOSITION",
        "GCFL+ - alpha0 = (GCFL+ No-Split - alpha0) + (GCFL+ - GCFL+ No-Split)",
        "=" * 170,
        "",
        "ATTRIBUTION AND NEXT STEP",
        "-" * 170,
        decision_frame.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
        "",
        "PER-SEED COMPONENTS",
        "-" * 170,
        paired.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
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
        / "gcfl_split_attribution_bundle.zip"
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

    print("Saved:", bundle)


if __name__ == "__main__":
    main()
