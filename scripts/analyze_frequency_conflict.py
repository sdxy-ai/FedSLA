#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import re
from itertools import combinations
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd


DOMAIN_MAP = {
    "MUTAG": "small_molecule",
    "BZR": "small_molecule",
    "COX2": "small_molecule",
    "DHFR": "small_molecule",
    "PTC_MR": "small_molecule",
    "AIDS": "small_molecule",
    "NCI1": "small_molecule",
    "PROTEINS": "bioinformatics",
    "DD": "bioinformatics",
    "ENZYMES": "bioinformatics",
    "IMDB-BINARY": "social",
    "IMDB-MULTI": "social",
    "COLLAB": "social",
}


def vector_columns(frame: pd.DataFrame, prefix: str) -> List[str]:
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    values = []
    for column in frame.columns:
        match = pattern.match(str(column))
        if match:
            values.append((int(match.group(1)), column))
    return [column for _, column in sorted(values)]


def jensen_shannon(left, right) -> float:
    eps = 1e-12
    left = np.clip(np.asarray(left, dtype=float), eps, None)
    right = np.clip(np.asarray(right, dtype=float), eps, None)
    left /= left.sum()
    right /= right.sum()
    middle = 0.5 * (left + right)
    return float(
        0.5 * np.sum(left * np.log(left / middle))
        + 0.5 * np.sum(right * np.log(right / middle))
    )


def cosine(left, right) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator <= 1e-12:
        return math.nan
    return float(np.dot(left, right) / denominator)


def expand(patterns: Sequence[str]) -> List[Path]:
    paths = []
    for pattern in patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            if (
                (path / "fca_data_profiles.csv").is_file()
                and (path / "fca_order_utility.csv").is_file()
                and (path / "fca_order_updates.csv").is_file()
            ):
                paths.append(path)
    return sorted(set(paths))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/fca_analysis"),
    )
    parser.add_argument(
        "--utility-epsilon",
        type=float,
        default=1e-4,
    )
    args = parser.parse_args()
    paths = expand(args.patterns)
    if not paths:
        raise SystemExit("No complete FCA result directories found")

    profiles, utilities, updates = [], [], []
    for path in paths:
        for name, target in (
            ("fca_data_profiles.csv", profiles),
            ("fca_order_utility.csv", utilities),
            ("fca_order_updates.csv", updates),
        ):
            frame = pd.read_csv(path / name)
            frame["run_name"] = path.name
            target.append(frame)
    profiles = pd.concat(profiles, ignore_index=True)
    utilities = pd.concat(utilities, ignore_index=True)
    updates = pd.concat(updates, ignore_index=True)

    raw_columns = vector_columns(profiles, "raw_energy")
    hidden_columns = vector_columns(profiles, "hidden_energy")
    update_columns = vector_columns(updates, "update")
    if not raw_columns or not hidden_columns or not update_columns:
        raise SystemExit("Missing FCA vector columns")

    client_profiles = (
        profiles.groupby(
            ["run_name", "client_id", "dataset"],
            as_index=False,
        )[raw_columns + hidden_columns]
        .mean()
    )
    pair_rows = []
    for run_name, group in client_profiles.groupby("run_name"):
        rows = list(group.to_dict("records"))
        for left, right in combinations(rows, 2):
            left_domain = DOMAIN_MAP.get(
                str(left["dataset"]).upper(), "unknown"
            )
            right_domain = DOMAIN_MAP.get(
                str(right["dataset"]).upper(), "unknown"
            )
            pair_rows.append(
                {
                    "run_name": run_name,
                    "left_dataset": left["dataset"],
                    "right_dataset": right["dataset"],
                    "same_domain": int(
                        left_domain == right_domain
                        and left_domain != "unknown"
                    ),
                    "raw_js": jensen_shannon(
                        [left[column] for column in raw_columns],
                        [right[column] for column in raw_columns],
                    ),
                    "hidden_js": jensen_shannon(
                        [left[column] for column in hidden_columns],
                        [right[column] for column in hidden_columns],
                    ),
                }
            )
    profile_pairs = pd.DataFrame(pair_rows)

    update_pair_rows = []
    for (
        run_name,
        round_id,
        order,
    ), group in updates.groupby(
        ["run_name", "round", "order"]
    ):
        rows = list(group.to_dict("records"))
        cosines = []
        for left, right in combinations(rows, 2):
            value = cosine(
                [left[column] for column in update_columns],
                [right[column] for column in update_columns],
            )
            if math.isfinite(value):
                cosines.append(value)
        update_pair_rows.append(
            {
                "run_name": run_name,
                "round": int(round_id),
                "order": int(order),
                "pair_count": len(cosines),
                "mean_cosine": (
                    float(np.mean(cosines))
                    if cosines
                    else math.nan
                ),
                "negative_pair_rate": (
                    float(np.mean(np.asarray(cosines) < 0.0))
                    if cosines
                    else math.nan
                ),
            }
        )
    update_pairs = pd.DataFrame(update_pair_rows)
    update_order_summary = (
        update_pairs.groupby("order")
        .agg(
            mean_cosine=("mean_cosine", "mean"),
            negative_pair_rate=(
                "negative_pair_rate", "mean"
            ),
        )
        .reset_index()
    )

    order_utility = utilities[utilities["order"] >= 1].copy()
    client_order = (
        order_utility.groupby(
            ["run_name", "client_id", "dataset", "order"],
            as_index=False,
        )
        .agg(
            median_only_loss_gain=(
                "loss_gain_vs_base", "median"
            ),
            median_only_f1_gain=(
                "macro_f1_gain_vs_base", "median"
            ),
            median_drop_loss_penalty=(
                "drop_loss_penalty", "median"
            ),
        )
    )
    utility_summary = (
        client_order.groupby(["run_name", "order"])
        .agg(
            client_count=("client_id", "size"),
            positive_client_rate=(
                "median_only_loss_gain",
                lambda value: float(
                    np.mean(
                        np.asarray(value, dtype=float)
                        > args.utility_epsilon
                    )
                ),
            ),
            negative_client_rate=(
                "median_only_loss_gain",
                lambda value: float(
                    np.mean(
                        np.asarray(value, dtype=float)
                        < -args.utility_epsilon
                    )
                ),
            ),
            median_only_loss_gain=(
                "median_only_loss_gain", "median"
            ),
            median_drop_loss_penalty=(
                "median_drop_loss_penalty", "median"
            ),
        )
        .reset_index()
    )
    utility_summary["sign_conflict"] = np.minimum(
        utility_summary["positive_client_rate"],
        utility_summary["negative_client_rate"],
    )

    full_client = (
        utilities[utilities["order"] == -1]
        .groupby(
            ["run_name", "client_id", "dataset"],
            as_index=False,
        )["loss_gain_vs_base"]
        .median()
    )
    full_positive_rate = float(
        np.mean(
            full_client["loss_gain_vs_base"].to_numpy(float)
            > args.utility_epsilon
        )
    )

    within = profile_pairs[profile_pairs["same_domain"] == 1]
    cross = profile_pairs[profile_pairs["same_domain"] == 0]
    within_hidden = (
        float(within["hidden_js"].median())
        if not within.empty
        else math.nan
    )
    cross_hidden = (
        float(cross["hidden_js"].median())
        if not cross.empty
        else math.nan
    )
    domain_gap = (
        cross_hidden - within_hidden
        if math.isfinite(within_hidden)
        and math.isfinite(cross_hidden)
        else math.nan
    )
    cosine_spread = (
        float(
            update_order_summary["mean_cosine"].max()
            - update_order_summary["mean_cosine"].min()
        )
        if not update_order_summary.empty
        else 0.0
    )
    max_negative = (
        float(
            update_order_summary[
                "negative_pair_rate"
            ].max()
        )
        if not update_order_summary.empty
        else 0.0
    )
    max_sign_conflict = (
        float(utility_summary["sign_conflict"].max())
        if not utility_summary.empty
        else 0.0
    )

    checks = {
        "cross_domain_profile_gap": bool(
            math.isfinite(domain_gap) and domain_gap >= 0.01
        ),
        "order_update_agreement_spread": bool(
            cosine_spread >= 0.10
        ),
        "negative_update_conflict": bool(
            max_negative >= 0.20
        ),
        "task_utility_sign_conflict": bool(
            max_sign_conflict >= 0.20
        ),
        "private_spectral_opportunity": bool(
            full_positive_rate >= 0.30
        ),
    }
    passed = sum(int(value) for value in checks.values())
    decision = (
        "PROCEED_FCR_IMPLEMENTATION"
        if (
            checks["order_update_agreement_spread"]
            and checks["negative_update_conflict"]
            and checks["task_utility_sign_conflict"]
            and passed >= 4
        )
        else "STOP_FCR_PROBLEM_NOT_SUPPORTED"
    )
    go_no_go = pd.DataFrame(
        [
            {
                "decision": decision,
                "passed_check_count": passed,
                "check_count": len(checks),
                "within_domain_hidden_js": within_hidden,
                "cross_domain_hidden_js": cross_hidden,
                "cross_minus_within_hidden_js": domain_gap,
                "order_cosine_spread": cosine_spread,
                "max_negative_pair_rate": max_negative,
                "max_utility_sign_conflict": max_sign_conflict,
                "full_positive_client_rate": full_positive_rate,
                **{
                    f"pass_{key}": int(value)
                    for key, value in checks.items()
                },
            }
        ]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile_pairs.to_csv(
        args.output_dir / "fca_profile_pairs.csv",
        index=False,
    )
    update_pairs.to_csv(
        args.output_dir / "fca_update_pairwise.csv",
        index=False,
    )
    update_order_summary.to_csv(
        args.output_dir / "fca_update_order_summary.csv",
        index=False,
    )
    client_order.to_csv(
        args.output_dir / "fca_client_order_utility.csv",
        index=False,
    )
    utility_summary.to_csv(
        args.output_dir / "fca_order_utility_summary.csv",
        index=False,
    )
    go_no_go.to_csv(
        args.output_dir / "fca_go_nogo.csv",
        index=False,
    )

    print("\n=== FCA ORDER UPDATE SUMMARY ===")
    print(update_order_summary.to_string(index=False))
    print("\n=== FCA ORDER UTILITY SUMMARY ===")
    print(utility_summary.to_string(index=False))
    print("\n=== FCA GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
