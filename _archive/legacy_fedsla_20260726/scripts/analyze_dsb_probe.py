#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


CANDIDATE_TYPES = (
    "noop_repeat",
    "canonical_local",
    "global_U_local_V",
    "source_U_local_V",
    "local_U_source_V",
    "source_U_source_V",
)


def expand_paths(patterns: Sequence[str]) -> List[Path]:
    resolved: List[Path] = []
    seen = set()
    for pattern in patterns:
        matches = [
            Path(value)
            for value in glob.glob(pattern)
        ]
        if not matches and Path(pattern).exists():
            matches = [Path(pattern)]
        for path in matches:
            key = str(path.resolve())
            if key not in seen:
                resolved.append(path)
                seen.add(key)
    return sorted(resolved)


def infer_dataset_seed(run_name: str) -> Tuple[str, int]:
    lower = run_name.lower()
    dataset = "unknown"
    for candidate in (
        "proteins",
        "nci1",
        "dd",
        "enzymes",
        "bzr",
    ):
        if f"_{candidate}_" in f"_{lower}_":
            dataset = candidate.upper()
            break
    match = re.search(r"_seed_(\d+)$", lower)
    seed = int(match.group(1)) if match else -1
    return dataset, seed


def read_probe(result_dirs: Sequence[Path]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for result_dir in result_dirs:
        path = result_dir / "dsb_transfer_probe.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["run_name"] = result_dir.name
        frame["result_dir"] = str(result_dir)
        dataset, seed = infer_dataset_seed(
            result_dir.name
        )
        frame["dataset"] = dataset
        frame["seed"] = seed
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    result = pd.concat(
        frames,
        ignore_index=True,
    )
    numeric = [
        "round",
        "target",
        "source",
        "gamma",
        "basis_similarity",
        "incremental_mean_gain",
        "incremental_lcb_gain",
        "incremental_positive_rate",
        "total_mean_gain",
        "total_lcb_gain",
        "local_spectral_gain_vs_global",
        "candidate_macro_f1_gain_vs_local",
    ]
    for column in numeric:
        if column in result:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )
    return result


def practical_epsilon(
    group: pd.DataFrame,
    floor: float,
    multiplier: float,
) -> Tuple[float, float]:
    control = group[
        group["candidate_type"].isin(
            ["noop_repeat", "canonical_local"]
        )
    ]
    values = pd.to_numeric(
        control.get(
            "incremental_mean_gain",
            pd.Series(dtype=float),
        ),
        errors="coerce",
    ).abs().dropna()
    p95 = (
        float(values.quantile(0.95))
        if len(values)
        else 0.0
    )
    return p95, max(
        float(floor),
        float(multiplier) * p95,
    )


def candidate_statistics(
    group: pd.DataFrame,
    candidate_type: str,
    epsilon: float,
) -> Dict[str, float]:
    candidate = group[
        group["candidate_type"] == candidate_type
    ].copy()
    gain = pd.to_numeric(
        candidate.get(
            "incremental_mean_gain",
            pd.Series(dtype=float),
        ),
        errors="coerce",
    )
    lcb = pd.to_numeric(
        candidate.get(
            "incremental_lcb_gain",
            pd.Series(dtype=float),
        ),
        errors="coerce",
    )
    gain = gain.dropna()
    actionable = gain.abs() > float(epsilon)
    actionable_gain = gain[actionable]
    return {
        f"{candidate_type}_rows": float(len(gain)),
        f"{candidate_type}_median_gain": (
            float(gain.median())
            if len(gain)
            else np.nan
        ),
        f"{candidate_type}_median_lcb": (
            float(lcb.dropna().median())
            if len(lcb.dropna())
            else np.nan
        ),
        f"{candidate_type}_actionable_fraction": (
            float(actionable.mean())
            if len(gain)
            else 0.0
        ),
        f"{candidate_type}_actionable_positive_rate": (
            float((actionable_gain > 0).mean())
            if len(actionable_gain)
            else np.nan
        ),
        f"{candidate_type}_actionable_negative_rate": (
            float((actionable_gain < 0).mean())
            if len(actionable_gain)
            else np.nan
        ),
        f"{candidate_type}_median_actionable_gain": (
            float(actionable_gain.median())
            if len(actionable_gain)
            else np.nan
        ),
    }


def paired_u_v_separation(
    group: pd.DataFrame,
    epsilon: float,
) -> Dict[str, float]:
    pair_keys = [
        "round",
        "target",
        "source",
    ]
    selected = group[
        group["candidate_type"].isin(
            [
                "source_U_local_V",
                "local_U_source_V",
                "source_U_source_V",
            ]
        )
    ]
    if selected.empty:
        return {
            "paired_u_v_rows": 0.0,
            "median_u_minus_v_gain": np.nan,
            "u_beats_v_rate": np.nan,
            "actionable_u_minus_v_fraction": 0.0,
            "median_u_minus_uv_gain": np.nan,
        }
    pivot = selected.pivot_table(
        index=pair_keys,
        columns="candidate_type",
        values="incremental_mean_gain",
        aggfunc="mean",
    )
    required = {
        "source_U_local_V",
        "local_U_source_V",
    }
    if not required.issubset(pivot.columns):
        return {
            "paired_u_v_rows": 0.0,
            "median_u_minus_v_gain": np.nan,
            "u_beats_v_rate": np.nan,
            "actionable_u_minus_v_fraction": 0.0,
            "median_u_minus_uv_gain": np.nan,
        }
    delta = (
        pivot["source_U_local_V"]
        - pivot["local_U_source_V"]
    ).dropna()
    if "source_U_source_V" in pivot:
        delta_uv = (
            pivot["source_U_local_V"]
            - pivot["source_U_source_V"]
        ).dropna()
    else:
        delta_uv = pd.Series(dtype=float)
    return {
        "paired_u_v_rows": float(len(delta)),
        "median_u_minus_v_gain": (
            float(delta.median())
            if len(delta)
            else np.nan
        ),
        "u_beats_v_rate": (
            float((delta > 0).mean())
            if len(delta)
            else np.nan
        ),
        "actionable_u_minus_v_fraction": (
            float((delta.abs() > epsilon).mean())
            if len(delta)
            else 0.0
        ),
        "median_u_minus_uv_gain": (
            float(delta_uv.median())
            if len(delta_uv)
            else np.nan
        ),
    }


def analyze_runs(
    probe: pd.DataFrame,
    *,
    effect_floor: float,
    noise_multiplier: float,
    min_actionable_fraction: float,
    min_positive_rate: float,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for run_name, group in probe.groupby(
        "run_name",
        dropna=False,
    ):
        p95, epsilon = practical_epsilon(
            group,
            effect_floor,
            noise_multiplier,
        )
        dataset = str(group["dataset"].iloc[0])
        seed = int(group["seed"].iloc[0])
        row: Dict[str, object] = {
            "run_name": run_name,
            "dataset": dataset,
            "seed": seed,
            "probe_rows": int(len(group)),
            "target_count": int(
                group["target"].nunique()
            ),
            "source_count": int(
                group["source"].nunique()
            ),
            "probe_round_count": int(
                group["round"].nunique()
            ),
            "noop_or_canonical_abs_gain_p95": p95,
            "practical_effect_epsilon": epsilon,
            "median_local_spectral_gain_vs_global": float(
                pd.to_numeric(
                    group[
                        "local_spectral_gain_vs_global"
                    ],
                    errors="coerce",
                ).median()
            ),
        }
        for candidate_type in CANDIDATE_TYPES:
            row.update(
                candidate_statistics(
                    group,
                    candidate_type,
                    epsilon,
                )
            )
        row.update(
            paired_u_v_separation(
                group,
                epsilon,
            )
        )

        global_actionable = float(
            row[
                "global_U_local_V_actionable_fraction"
            ]
        )
        global_positive = row[
            "global_U_local_V_actionable_positive_rate"
        ]
        global_median_actionable = row[
            "global_U_local_V_median_actionable_gain"
        ]
        source_actionable = float(
            row[
                "source_U_local_V_actionable_fraction"
            ]
        )
        source_positive = row[
            "source_U_local_V_actionable_positive_rate"
        ]
        source_median_actionable = row[
            "source_U_local_V_median_actionable_gain"
        ]
        median_u_minus_v = row[
            "median_u_minus_v_gain"
        ]
        u_beats_v = row["u_beats_v_rate"]

        coverage_pass = bool(
            row["target_count"] >= 8
            and row["probe_round_count"] >= 3
            and row["probe_rows"] >= 100
        )
        global_basis_pass = bool(
            global_actionable
            >= min_actionable_fraction
            and not pd.isna(global_positive)
            and float(global_positive)
            >= min_positive_rate
            and not pd.isna(
                global_median_actionable
            )
            and float(global_median_actionable) > 0.0
        )
        source_basis_pass = bool(
            source_actionable
            >= min_actionable_fraction
            and not pd.isna(source_positive)
            and float(source_positive)
            >= min_positive_rate
            and not pd.isna(
                source_median_actionable
            )
            and float(source_median_actionable) > 0.0
        )
        disentanglement_pass = bool(
            (
                not pd.isna(median_u_minus_v)
                and float(median_u_minus_v)
                > epsilon
            )
            or (
                not pd.isna(u_beats_v)
                and float(u_beats_v) >= 0.60
                and float(
                    row[
                        "actionable_u_minus_v_fraction"
                    ]
                )
                >= min_actionable_fraction
            )
        )

        row["coverage_pass"] = int(
            coverage_pass
        )
        row["global_basis_transfer_pass"] = int(
            global_basis_pass
        )
        row["source_basis_transfer_pass"] = int(
            source_basis_pass
        )
        row["basis_loading_disentanglement_pass"] = int(
            disentanglement_pass
        )

        if (
            coverage_pass
            and global_basis_pass
            and disentanglement_pass
        ):
            decision = (
                "PROCEED_SHARED_BASIS_"
                "CONTROLLED_INTERVENTION"
            )
        elif (
            coverage_pass
            and source_basis_pass
            and disentanglement_pass
        ):
            decision = (
                "PAIR_BASIS_TRANSFER_EXISTS_"
                "GLOBAL_BARYCENTER_WEAK"
            )
        elif not coverage_pass:
            decision = (
                "INSUFFICIENT_PROBE_COVERAGE"
            )
        else:
            decision = (
                "STOP_OR_REDESIGN_SHARED_BASIS"
            )
        row["decision"] = decision
        rows.append(row)

    return pd.DataFrame(rows)


def candidate_summary(
    probe: pd.DataFrame,
) -> pd.DataFrame:
    if probe.empty:
        return pd.DataFrame()
    aggregations = {
        "incremental_mean_gain": [
            "count",
            "mean",
            "median",
            "std",
        ],
        "incremental_lcb_gain": [
            "mean",
            "median",
        ],
        "total_mean_gain": [
            "mean",
            "median",
        ],
        "candidate_macro_f1_gain_vs_local": [
            "mean",
            "median",
        ],
    }
    result = (
        probe.groupby(
            [
                "dataset",
                "seed",
                "candidate_type",
            ],
            dropna=False,
        )
        .agg(aggregations)
        .reset_index()
    )
    result.columns = [
        "_".join(
            str(part)
            for part in column
            if str(part)
        ).strip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in result.columns
    ]
    return result


def dataset_summary(
    decisions: pd.DataFrame,
) -> pd.DataFrame:
    if decisions.empty:
        return pd.DataFrame()
    rows = []
    for dataset, group in decisions.groupby(
        "dataset"
    ):
        proceed = group["decision"].eq(
            "PROCEED_SHARED_BASIS_"
            "CONTROLLED_INTERVENTION"
        )
        rows.append(
            {
                "dataset": dataset,
                "run_count": int(len(group)),
                "proceed_run_count": int(
                    proceed.sum()
                ),
                "proceed_rate": float(
                    proceed.mean()
                ),
                "median_global_basis_gain": float(
                    pd.to_numeric(
                        group[
                            "global_U_local_V_median_gain"
                        ],
                        errors="coerce",
                    ).median()
                ),
                "median_u_minus_v_gain": float(
                    pd.to_numeric(
                        group[
                            "median_u_minus_v_gain"
                        ],
                        errors="coerce",
                    ).median()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "result_dirs",
        nargs="+",
    )
    parser.add_argument(
        "--output-dir",
        default="results/dsb_stage1_analysis",
    )
    parser.add_argument(
        "--effect-floor",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--noise-multiplier",
        type=float,
        default=5.0,
    )
    parser.add_argument(
        "--min-actionable-fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--min-positive-rate",
        type=float,
        default=0.60,
    )
    args = parser.parse_args()

    result_dirs = expand_paths(
        args.result_dirs
    )
    probe = read_probe(result_dirs)
    if probe.empty:
        raise SystemExit(
            "No dsb_transfer_probe.csv found."
        )

    output = Path(args.output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    decisions = analyze_runs(
        probe,
        effect_floor=args.effect_floor,
        noise_multiplier=args.noise_multiplier,
        min_actionable_fraction=(
            args.min_actionable_fraction
        ),
        min_positive_rate=args.min_positive_rate,
    )
    candidates = candidate_summary(probe)
    datasets = dataset_summary(decisions)

    probe.to_csv(
        output / "dsb_probe_all.csv",
        index=False,
    )
    candidates.to_csv(
        output / "dsb_candidate_summary.csv",
        index=False,
    )
    decisions.to_csv(
        output / "dsb_probe_go_nogo.csv",
        index=False,
    )
    datasets.to_csv(
        output / "dsb_dataset_summary.csv",
        index=False,
    )

    print(
        "\n=== DSB TRANSFERABILITY GO/NO-GO ==="
    )
    print(
        decisions.to_string(index=False)
    )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
