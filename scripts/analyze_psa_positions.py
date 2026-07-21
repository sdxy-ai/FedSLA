#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


ALIASES = {
    "round": ["current_round", "curr_round", "round"],
    "val_f1": [
        "current_val_macro_f1",
        "curr_val_macro_f1",
        "val_macro_f1",
    ],
    "val_acc": [
        "current_val_acc",
        "curr_val_acc",
        "val_acc",
        "current_val_accuracy",
    ],
    "test_f1": [
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "test_macro_f1",
    ],
    "test_acc": [
        "current_test_acc",
        "curr_test_acc",
        "test_acc",
        "current_test_accuracy",
    ],
    "worst_f1": [
        "current_worst_test_macro_f1",
        "curr_worst_test_macro_f1",
        "worst_test_macro_f1",
    ],
    "worst_acc": [
        "current_worst_test_acc",
        "curr_worst_test_acc",
        "worst_test_acc",
    ],
}

CLIENT_ALIASES = {
    "round": ["current_round", "curr_round", "round"],
    "client": ["client_id", "client", "cid"],
    "test_f1": [
        "test_macro_f1",
        "current_test_macro_f1",
    ],
}


def find_column(
    frame: pd.DataFrame,
    aliases,
) -> Optional[str]:
    lowered = {
        str(value).lower(): value
        for value in frame.columns
    }
    for alias in aliases:
        if alias.lower() in lowered:
            return lowered[alias.lower()]
    return None


def normalized_auc(series: pd.Series) -> float:
    values = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna().to_numpy(float)
    if len(values) == 0:
        return math.nan
    if len(values) == 1:
        return float(values[0])
    if hasattr(np, "trapezoid"):
        area = np.trapezoid(values)
    else:
        area = np.trapz(values)
    return float(area / (len(values) - 1))


def infer(
    path: Path,
) -> Tuple[str, int, str]:
    lower = path.name.lower()
    dataset = next(
        (
            value.upper()
            for value in (
                "proteins",
                "nci1",
                "dd",
                "bzr",
            )
            if f"_{value}_" in f"_{lower}_"
        ),
        "UNKNOWN",
    )
    match = re.search(
        r"_seed_(\d+)$",
        lower,
    )
    seed = (
        int(match.group(1))
        if match
        else -1
    )
    arm = next(
        (
            value
            for value in (
                "all_readout",
                "mlp_all",
                "layer1",
                "layer2",
                "global",
                "readout",
                "all",
            )
            if (
                f"_{value}_" in f"_{lower}_"
                or f"stage0_{value}" in lower
                or f"stage1_{value}" in lower
                or f"stage2_{value}" in lower
            )
        ),
        "unknown",
    )
    return dataset, seed, arm


def selected_client_values(
    path: Path,
    selected_round: int,
) -> Dict[int, float]:
    client_path = path / "client_metrics.csv"
    if not client_path.is_file():
        return {}
    frame = pd.read_csv(client_path)
    columns = {
        key: find_column(
            frame,
            aliases,
        )
        for key, aliases
        in CLIENT_ALIASES.items()
    }
    if any(
        columns[key] is None
        for key in columns
    ):
        return {}
    work = pd.DataFrame(
        {
            key: pd.to_numeric(
                frame[value],
                errors="coerce",
            )
            for key, value
            in columns.items()
        }
    ).dropna()
    work = work[
        work["round"]
        == float(selected_round)
    ]
    return {
        int(row.client): float(
            row.test_f1
        )
        for row in work.itertuples()
    }


def summarize(
    path: Path,
) -> Tuple[
    Dict[str, object],
    Dict[int, float],
]:
    dataset, seed, arm = infer(path)
    frame = pd.read_csv(
        path / "metrics.csv"
    )
    columns = {
        key: find_column(
            frame,
            aliases,
        )
        for key, aliases
        in ALIASES.items()
    }
    if (
        columns["round"] is None
        or columns["val_f1"] is None
    ):
        raise KeyError(
            f"Cannot resolve metrics columns in {path}"
        )

    work = pd.DataFrame(
        {
            key: (
                pd.to_numeric(
                    frame[value],
                    errors="coerce",
                )
                if value is not None
                else np.nan
            )
            for key, value
            in columns.items()
        }
    ).dropna(
        subset=["round", "val_f1"]
    )

    selected = (
        work.sort_values(
            [
                "val_f1",
                "val_acc",
                "round",
            ],
            ascending=[
                False,
                False,
                True,
            ],
            na_position="last",
        )
        .iloc[0]
    )
    selected_round = int(
        selected["round"]
    )
    output: Dict[str, object] = {
        "run_name": path.name,
        "result_dir": str(path),
        "dataset": dataset,
        "seed": seed,
        "arm": arm,
        "selected_round": selected_round,
        "selected_val_macro_f1": float(
            selected["val_f1"]
        ),
        "val_macro_f1_auc": (
            normalized_auc(
                work["val_f1"]
            )
        ),
    }
    for key in (
        "test_f1",
        "test_acc",
        "worst_f1",
        "worst_acc",
    ):
        output[f"selected_{key}"] = (
            float(selected[key])
            if pd.notna(selected[key])
            else math.nan
        )

    diagnostics_path = (
        path
        / "psa_layer_diagnostics.csv"
    )
    if diagnostics_path.is_file():
        diagnostics = pd.read_csv(
            diagnostics_path
        )
        for name in (
            "residual_ratio",
            "shared_spectral_shift",
            "adapted_spectral_shift",
            "spectral_recovery",
        ):
            if name in diagnostics:
                output[f"{name}_mean"] = float(
                    pd.to_numeric(
                        diagnostics[name],
                        errors="coerce",
                    ).mean()
                )
        output[
            "diagnostic_row_count"
        ] = int(len(diagnostics))
    else:
        output[
            "diagnostic_row_count"
        ] = 0

    clients = selected_client_values(
        path,
        selected_round,
    )
    return output, clients


def expand(
    patterns: Sequence[str],
    output_dir: Path,
) -> List[Path]:
    paths = []
    for pattern in patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            if (
                path.resolve()
                != output_dir.resolve()
                and (
                    path / "metrics.csv"
                ).is_file()
            ):
                paths.append(path)
    return sorted(set(paths))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "patterns",
        nargs="+",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/psa_analysis"
        ),
    )
    parser.add_argument(
        "--stage",
        choices=(
            "screen",
            "ablation",
            "final",
        ),
        default="screen",
        help=(
            "Controls the decision label: screen -> ablation, "
            "ablation -> 100 rounds, final -> evidence ready."
        ),
    )
    args = parser.parse_args()
    paths = expand(
        args.patterns,
        args.output_dir,
    )
    if not paths:
        raise SystemExit(
            "No PSA result directories found"
        )

    rows: List[Dict[str, object]] = []
    client_maps: Dict[
        Tuple[str, int, str],
        Dict[int, float],
    ] = {}

    for path in paths:
        row, clients = summarize(path)
        rows.append(row)
        client_maps[
            (
                str(row["dataset"]),
                int(row["seed"]),
                str(row["arm"]),
            )
        ] = clients

    frame = pd.DataFrame(rows)
    metrics = [
        "val_macro_f1_auc",
        "selected_test_f1",
        "selected_test_acc",
        "selected_worst_f1",
        "selected_worst_acc",
        "residual_ratio_mean",
        "shared_spectral_shift_mean",
        "adapted_spectral_shift_mean",
        "spectral_recovery_mean",
    ]
    aggregations = {
        metric: ["mean", "std"]
        for metric in metrics
        if metric in frame
    }
    aggregate = frame.groupby(
        ["dataset", "arm"],
        dropna=False,
    ).agg(aggregations)
    aggregate.columns = [
        "_".join(column)
        for column in aggregate.columns
    ]
    aggregate = (
        aggregate.reset_index()
    )

    paired_rows = []
    for (
        dataset,
        seed,
    ), group in frame.groupby(
        ["dataset", "seed"]
    ):
        baseline = group[
            group["arm"] == "readout"
        ]
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        base_clients = client_maps.get(
            (
                str(dataset),
                int(seed),
                "readout",
            ),
            {},
        )

        for _, current in group[
            group["arm"] != "readout"
        ].iterrows():
            row: Dict[str, object] = {
                "dataset": dataset,
                "seed": int(seed),
                "arm": current["arm"],
            }
            for metric in (
                "val_macro_f1_auc",
                "selected_test_f1",
                "selected_test_acc",
                "selected_worst_f1",
                "selected_worst_acc",
            ):
                row[
                    f"delta_{metric}"
                ] = float(
                    current[metric]
                    - base[metric]
                )

            current_clients = client_maps.get(
                (
                    str(dataset),
                    int(seed),
                    str(current["arm"]),
                ),
                {},
            )
            common = sorted(
                set(base_clients)
                & set(current_clients)
            )
            client_deltas = [
                current_clients[
                    client_id
                ]
                - base_clients[
                    client_id
                ]
                for client_id in common
            ]
            row[
                "paired_client_count"
            ] = len(client_deltas)
            row[
                "positive_client_rate"
            ] = (
                float(
                    np.mean(
                        np.asarray(
                            client_deltas
                        )
                        > 0.0
                    )
                )
                if client_deltas
                else math.nan
            )
            row[
                "client_test_f1_delta_mean"
            ] = (
                float(
                    np.mean(
                        client_deltas
                    )
                )
                if client_deltas
                else math.nan
            )
            paired_rows.append(row)

    paired = pd.DataFrame(
        paired_rows
    )
    propagation = paired[
        paired["arm"].isin(
            [
                "layer1",
                "layer2",
                "all",
                "all_readout",
            ]
        )
    ].copy()

    if propagation.empty:
        decision = (
            "INCONCLUSIVE_"
            "MISSING_PROPAGATION_ARMS"
        )
        best_arm = ""
    else:
        arm_summary = (
            propagation.groupby("arm")
            .agg(
                delta_test_f1=(
                    "delta_selected_test_f1",
                    "mean",
                ),
                delta_val_auc=(
                    "delta_val_macro_f1_auc",
                    "mean",
                ),
                delta_worst_f1=(
                    "delta_selected_worst_f1",
                    "mean",
                ),
                positive_client_rate=(
                    "positive_client_rate",
                    "mean",
                ),
            )
        )
        eligible = arm_summary[
            (
                arm_summary[
                    "delta_val_auc"
                ]
                >= -0.005
            )
            & (
                arm_summary[
                    "delta_worst_f1"
                ]
                >= -0.005
            )
        ]
        if eligible.empty:
            decision = (
                "STOP_OR_REDESIGN_PSA"
            )
            best_arm = ""
        else:
            best_arm = str(
                eligible[
                    "delta_test_f1"
                ].idxmax()
            )
            best = eligible.loc[
                best_arm
            ]
            dataset_means = (
                propagation[
                    propagation["arm"]
                    == best_arm
                ]
                .groupby("dataset")[
                    "delta_selected_test_f1"
                ]
                .mean()
            )
            positive_datasets = int(
                (
                    dataset_means
                    >= 0.005
                ).sum()
            )
            if (
                positive_datasets
                >= 2
                and float(
                    best[
                        "positive_client_rate"
                    ]
                )
                >= 0.40
            ):
                decision = {
                    "screen": (
                        "PROCEED_PSA_TO_ABLATION_30R"
                    ),
                    "ablation": (
                        "PROCEED_PSA_TO_100R"
                    ),
                    "final": (
                        "PSA_FINAL_EVIDENCE_READY"
                    ),
                }[args.stage]
            elif float(
                best["delta_test_f1"]
            ) > 0.0:
                decision = (
                    "EXTEND_PSA_30R_TO_SEED2"
                )
            else:
                decision = (
                    "STOP_OR_REDESIGN_PSA"
                )

    go_no_go = pd.DataFrame(
        [
            {
                "decision": decision,
                "best_arm": best_arm,
            }
        ]
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    frame.to_csv(
        args.output_dir
        / "psa_run_summary.csv",
        index=False,
    )
    aggregate.to_csv(
        args.output_dir
        / "psa_dataset_arm_summary.csv",
        index=False,
    )
    paired.to_csv(
        args.output_dir
        / "psa_paired_vs_readout.csv",
        index=False,
    )
    go_no_go.to_csv(
        args.output_dir
        / "psa_go_nogo.csv",
        index=False,
    )

    print(
        "\n=== PSA PAIRED "
        "VS READOUT ==="
    )
    print(
        paired.to_string(
            index=False
        )
    )
    print(
        "\n=== PSA GO/NO-GO ==="
    )
    print(
        go_no_go.to_string(
            index=False
        )
    )
    print(
        f"\nSaved to: "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()
