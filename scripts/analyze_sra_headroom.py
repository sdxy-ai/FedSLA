#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _first_column(
    frame: pd.DataFrame,
    candidates: Sequence[str],
) -> str:
    for name in candidates:
        if name in frame.columns:
            return name
    raise KeyError(
        f"None of the required columns exist: {candidates}; "
        f"available={list(frame.columns)}"
    )


def _expand_patterns(
    patterns: Sequence[str],
) -> List[Path]:
    discovered: List[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches and Path(pattern).exists():
            matches = [pattern]
        for match in matches:
            path = Path(match)
            if path.is_dir():
                discovered.append(path)
    return sorted(set(discovered))


def _select_run_round(
    run_dir: Path,
) -> Tuple[pd.Series, pd.DataFrame]:
    metrics_path = run_dir / "metrics.csv"
    clients_path = run_dir / "client_metrics.csv"

    if not metrics_path.exists() or not clients_path.exists():
        raise FileNotFoundError(
            f"Missing metrics/client_metrics in {run_dir}"
        )

    metrics = pd.read_csv(metrics_path)
    clients = pd.read_csv(clients_path)

    round_col = _first_column(
        metrics,
        ["current_round", "round"],
    )
    val_col = _first_column(
        metrics,
        [
            "current_val_macro_f1",
            "val_macro_f1",
            "current_val_f1",
        ],
    )

    metrics = metrics.copy()
    metrics[val_col] = pd.to_numeric(
        metrics[val_col], errors="coerce"
    )
    metrics[round_col] = pd.to_numeric(
        metrics[round_col], errors="coerce"
    )
    metrics = metrics.dropna(
        subset=[val_col, round_col]
    )
    if metrics.empty:
        raise RuntimeError(
            f"No valid metric rows in {metrics_path}"
        )

    # Aggregate validation Macro-F1 first; earlier round breaks ties.
    selected = metrics.sort_values(
        [val_col, round_col],
        ascending=[False, True],
    ).iloc[0]

    client_round_col = _first_column(
        clients,
        ["round", "current_round"],
    )
    selected_round = int(selected[round_col])
    selected_clients = clients[
        pd.to_numeric(
            clients[client_round_col],
            errors="coerce",
        )
        == selected_round
    ].copy()

    if selected_clients.empty:
        raise RuntimeError(
            f"No client rows at round {selected_round} "
            f"in {clients_path}"
        )

    return selected, selected_clients


def _weighted_mean(
    values: pd.Series,
    weights: pd.Series,
) -> float:
    values = pd.to_numeric(values, errors="coerce")
    weights = pd.to_numeric(weights, errors="coerce")
    valid = values.notna() & weights.notna() & (weights > 0)
    if not valid.any():
        return float("nan")
    return float(
        np.average(
            values[valid].to_numpy(float),
            weights=weights[valid].to_numpy(float),
        )
    )


def _load_run(
    run_dir: Path,
) -> Optional[Dict]:
    manifest_path = (
        run_dir / "sra_corruption_manifest.csv"
    )
    if not manifest_path.exists():
        return None

    manifest = pd.read_csv(manifest_path)
    if manifest.empty:
        return None

    selected, client_rows = _select_run_round(
        run_dir
    )

    manifest = manifest.drop_duplicates(
        subset=["client_id"],
        keep="last",
    )
    pattern = str(
        manifest["pattern_requested"].iloc[0]
    )
    scenario = str(
        manifest["scenario_tag"].iloc[0]
    )
    seed = int(manifest["seed"].iloc[0])
    rate = float(
        manifest["nominal_corruption_rate"].iloc[0]
    )
    restore = float(
        manifest["nominal_restore_fraction"].iloc[0]
    )

    selected_frame = pd.DataFrame([selected])
    val_col = _first_column(
        selected_frame,
        [
            "current_val_macro_f1",
            "val_macro_f1",
            "current_val_f1",
        ],
    )
    test_col = _first_column(
        selected_frame,
        [
            "current_test_macro_f1",
            "test_macro_f1",
            "current_test_f1",
        ],
    )
    round_col = _first_column(
        selected_frame,
        ["current_round", "round"],
    )

    client_id_col = _first_column(
        client_rows,
        ["client_id"],
    )
    client_val_col = _first_column(
        client_rows,
        ["val_macro_f1", "current_val_macro_f1"],
    )
    client_test_col = _first_column(
        client_rows,
        ["test_macro_f1", "current_test_macro_f1"],
    )
    sample_col = _first_column(
        client_rows,
        ["num_samples", "samples"],
    )

    standardized_clients = pd.DataFrame(
        {
            "client_id": pd.to_numeric(
                client_rows[client_id_col],
                errors="raise",
            ).astype(int),
            "val_macro_f1": pd.to_numeric(
                client_rows[client_val_col],
                errors="coerce",
            ),
            "test_macro_f1": pd.to_numeric(
                client_rows[client_test_col],
                errors="coerce",
            ),
            "num_samples": pd.to_numeric(
                client_rows[sample_col],
                errors="coerce",
            ),
        }
    ).merge(
        manifest[
            [
                "client_id",
                "dataset",
                "pattern_resolved",
                "actual_corruption_rate",
                "actual_restore_fraction",
                "corruption_operator_gap_mean",
                "final_operator_gap_mean",
                "operator_gap_recovered_fraction_mean",
            ]
        ],
        on="client_id",
        how="left",
        validate="one_to_one",
    )

    return {
        "run_dir": str(run_dir),
        "scenario": scenario,
        "pattern": pattern,
        "seed": seed,
        "corruption_rate": rate,
        "restore_fraction": restore,
        "selected_round": int(selected[round_col]),
        "val_macro_f1": float(selected[val_col]),
        "test_macro_f1": float(selected[test_col]),
        "operator_gap_mean": float(
            pd.to_numeric(
                manifest["final_operator_gap_mean"],
                errors="coerce",
            ).mean()
        ),
        "operator_recovered_mean": float(
            pd.to_numeric(
                manifest[
                    "operator_gap_recovered_fraction_mean"
                ],
                errors="coerce",
            ).mean()
        ),
        "clients": standardized_clients,
    }


def _match_single(
    runs: List[Dict],
    *,
    scenario: str,
    seed: int,
    pattern: Optional[str] = None,
    rate: Optional[float] = None,
    restore: Optional[float] = None,
) -> Dict:
    matched = []
    for run in runs:
        if run["scenario"] != scenario:
            continue
        if int(run["seed"]) != int(seed):
            continue
        if pattern is not None and run["pattern"] != pattern:
            continue
        if rate is not None and not math.isclose(
            run["corruption_rate"],
            rate,
            abs_tol=1e-9,
        ):
            continue
        if restore is not None and not math.isclose(
            run["restore_fraction"],
            restore,
            abs_tol=1e-9,
        ):
            continue
        matched.append(run)

    if len(matched) != 1:
        raise RuntimeError(
            "Expected exactly one run but found "
            f"{len(matched)} for scenario={scenario}, "
            f"seed={seed}, pattern={pattern}, "
            f"rate={rate}, restore={restore}"
        )
    return matched[0]


def _client_frame_with_prefix(
    run: Dict,
    prefix: str,
) -> pd.DataFrame:
    frame = run["clients"].copy()
    keep = [
        "client_id",
        "dataset",
        "num_samples",
        "val_macro_f1",
        "test_macro_f1",
    ]
    frame = frame[keep]
    return frame.rename(
        columns={
            "num_samples": f"{prefix}_num_samples",
            "val_macro_f1": f"{prefix}_val_macro_f1",
            "test_macro_f1": f"{prefix}_test_macro_f1",
        }
    )


def build_analysis(
    runs: List[Dict],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    group_keys = sorted(
        {
            (
                run["scenario"],
                run["pattern"],
                float(run["corruption_rate"]),
                int(run["seed"]),
            )
            for run in runs
            if run["corruption_rate"] > 0
            and math.isclose(
                run["restore_fraction"],
                0.0,
                abs_tol=1e-9,
            )
        }
    )

    group_rows: List[Dict] = []
    selected_client_rows: List[Dict] = []

    for scenario, pattern, rate, seed in group_keys:
        clean = _match_single(
            runs,
            scenario=scenario,
            seed=seed,
            rate=0.0,
            restore=0.0,
        )
        corrupt = _match_single(
            runs,
            scenario=scenario,
            seed=seed,
            pattern=pattern,
            rate=rate,
            restore=0.0,
        )

        restore_runs = [
            run
            for run in runs
            if run["scenario"] == scenario
            and run["pattern"] == pattern
            and int(run["seed"]) == seed
            and math.isclose(
                run["corruption_rate"],
                rate,
                abs_tol=1e-9,
            )
            and run["restore_fraction"] > 0
        ]
        if not restore_runs:
            raise RuntimeError(
                "No restoration runs for "
                f"{scenario}/{pattern}/{rate}/seed{seed}"
            )

        # A single globally shared restoration budget is selected only by
        # aggregate validation Macro-F1.
        global_best = sorted(
            restore_runs,
            key=lambda run: (
                -run["val_macro_f1"],
                run["restore_fraction"],
            ),
        )[0]

        clean_clients = _client_frame_with_prefix(
            clean, "clean"
        )
        corrupt_clients = _client_frame_with_prefix(
            corrupt, "corrupt"
        )
        global_clients = _client_frame_with_prefix(
            global_best, "global"
        )

        base = clean_clients.merge(
            corrupt_clients,
            on=["client_id", "dataset"],
            how="inner",
            validate="one_to_one",
        ).merge(
            global_clients,
            on=["client_id", "dataset"],
            how="inner",
            validate="one_to_one",
        )

        candidate_rows = []
        for restore_run in restore_runs:
            candidate = restore_run["clients"].copy()
            candidate["restore_fraction"] = float(
                restore_run["restore_fraction"]
            )
            candidate_rows.append(candidate)

        candidates = pd.concat(
            candidate_rows,
            ignore_index=True,
        )
        # Each client independently selects its budget by local validation
        # Macro-F1; the smaller budget breaks ties.
        candidates = candidates.sort_values(
            [
                "client_id",
                "val_macro_f1",
                "restore_fraction",
            ],
            ascending=[True, False, True],
        )
        personalized = candidates.drop_duplicates(
            subset=["client_id"],
            keep="first",
        ).copy()
        personalized = personalized.rename(
            columns={
                "val_macro_f1": (
                    "personalized_val_macro_f1"
                ),
                "test_macro_f1": (
                    "personalized_test_macro_f1"
                ),
                "num_samples": (
                    "personalized_num_samples"
                ),
                "restore_fraction": (
                    "personalized_restore_fraction"
                ),
            }
        )

        base = base.merge(
            personalized[
                [
                    "client_id",
                    "dataset",
                    "personalized_val_macro_f1",
                    "personalized_test_macro_f1",
                    "personalized_num_samples",
                    "personalized_restore_fraction",
                    "actual_corruption_rate",
                    "actual_restore_fraction",
                    "corruption_operator_gap_mean",
                    "final_operator_gap_mean",
                    "operator_gap_recovered_fraction_mean",
                    "pattern_resolved",
                ]
            ],
            on=["client_id", "dataset"],
            how="inner",
            validate="one_to_one",
        )

        base["scenario"] = scenario
        base["pattern"] = pattern
        base["corruption_rate"] = rate
        base["seed"] = seed
        base["global_restore_fraction"] = float(
            global_best["restore_fraction"]
        )
        base["corruption_gap"] = (
            base["clean_test_macro_f1"]
            - base["corrupt_test_macro_f1"]
        )
        base["global_recovery_gain"] = (
            base["global_test_macro_f1"]
            - base["corrupt_test_macro_f1"]
        )
        base["personalized_recovery_gain"] = (
            base["personalized_test_macro_f1"]
            - base["corrupt_test_macro_f1"]
        )
        base["personalized_vs_global"] = (
            base["personalized_test_macro_f1"]
            - base["global_test_macro_f1"]
        )

        for _, row in base.iterrows():
            selected_client_rows.append(
                row.to_dict()
            )

        weights = base[
            "personalized_num_samples"
        ]
        clean_test = _weighted_mean(
            base["clean_test_macro_f1"],
            weights,
        )
        corrupt_test = _weighted_mean(
            base["corrupt_test_macro_f1"],
            weights,
        )
        global_test = _weighted_mean(
            base["global_test_macro_f1"],
            weights,
        )
        personalized_test = _weighted_mean(
            base["personalized_test_macro_f1"],
            weights,
        )

        corruption_gap = clean_test - corrupt_test
        global_gain = global_test - corrupt_test
        personalized_gain = (
            personalized_test - corrupt_test
        )

        group_rows.append(
            {
                "scenario": scenario,
                "pattern": pattern,
                "corruption_rate": rate,
                "seed": seed,
                "clean_test_macro_f1": clean_test,
                "corrupt_test_macro_f1": corrupt_test,
                "global_restore_test_macro_f1": (
                    global_test
                ),
                "personalized_restore_test_macro_f1": (
                    personalized_test
                ),
                "corruption_gap": corruption_gap,
                "global_recovery_gain": global_gain,
                "personalized_recovery_gain": (
                    personalized_gain
                ),
                "global_recovery_fraction": (
                    global_gain / corruption_gap
                    if corruption_gap > 1e-12
                    else float("nan")
                ),
                "personalized_recovery_fraction": (
                    personalized_gain / corruption_gap
                    if corruption_gap > 1e-12
                    else float("nan")
                ),
                "personalized_vs_global": (
                    personalized_test - global_test
                ),
                "client_positive_rate": float(
                    (
                        base[
                            "personalized_recovery_gain"
                        ]
                        > 1e-12
                    ).mean()
                ),
                "global_restore_fraction": float(
                    global_best["restore_fraction"]
                ),
                "personalized_budget_mean": float(
                    base[
                        "personalized_restore_fraction"
                    ].mean()
                ),
                "personalized_budget_std": float(
                    base[
                        "personalized_restore_fraction"
                    ].std(ddof=0)
                ),
                "personalized_unique_budgets": int(
                    base[
                        "personalized_restore_fraction"
                    ].nunique()
                ),
                "operator_gap_corrupt": float(
                    corrupt["operator_gap_mean"]
                ),
                "operator_gap_global_restore": float(
                    global_best["operator_gap_mean"]
                ),
                "operator_recovered_global": float(
                    global_best[
                        "operator_recovered_mean"
                    ]
                ),
                "client_count": int(len(base)),
            }
        )

    return (
        pd.DataFrame(group_rows),
        pd.DataFrame(selected_client_rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "patterns",
        nargs="+",
        help="Result-directory globs",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    parser.add_argument(
        "--primary-rate",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--min-corruption-gap",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--min-recovery-fraction",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--min-client-positive-rate",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--min-personal-vs-global",
        type=float,
        default=0.005,
    )
    parser.add_argument(
        "--min-budget-std",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--allow-single-scenario",
        action="store_true",
    )
    args = parser.parse_args()

    run_dirs = _expand_patterns(args.patterns)
    runs = []
    for run_dir in run_dirs:
        loaded = _load_run(run_dir)
        if loaded is not None:
            runs.append(loaded)

    if not runs:
        raise RuntimeError(
            "No valid SRA result directories found"
        )

    group_summary, client_selected = (
        build_analysis(runs)
    )

    run_summary = pd.DataFrame(
        [
            {
                key: value
                for key, value in run.items()
                if key != "clients"
            }
            for run in runs
        ]
    )

    primary = group_summary[
        np.isclose(
            group_summary["corruption_rate"],
            float(args.primary_rate),
            atol=1e-9,
        )
    ].copy()
    if primary.empty:
        raise RuntimeError(
            "No groups at primary corruption rate "
            f"{args.primary_rate}"
        )

    scenario_summary = (
        primary.groupby("scenario", as_index=False)
        .agg(
            group_count=("seed", "size"),
            corruption_gap_mean=(
                "corruption_gap",
                "mean",
            ),
            recovery_fraction_mean=(
                "personalized_recovery_fraction",
                "mean",
            ),
            client_positive_rate_mean=(
                "client_positive_rate",
                "mean",
            ),
            personal_vs_global_mean=(
                "personalized_vs_global",
                "mean",
            ),
            budget_std_mean=(
                "personalized_budget_std",
                "mean",
            ),
        )
    )

    gap_pass = bool(
        primary["corruption_gap"].mean()
        >= args.min_corruption_gap
    )
    recovery_values = primary[
        "personalized_recovery_fraction"
    ].replace([np.inf, -np.inf], np.nan)
    recovery_pass = bool(
        recovery_values.mean()
        >= args.min_recovery_fraction
    )
    positive_pass = bool(
        primary["client_positive_rate"].mean()
        >= args.min_client_positive_rate
    )
    personal_gain_pass = bool(
        primary["personalized_vs_global"].mean()
        >= args.min_personal_vs_global
    )
    budget_pass = bool(
        primary["personalized_budget_std"].mean()
        >= args.min_budget_std
    )

    scenario_count = int(
        scenario_summary["scenario"].nunique()
    )
    scenario_coverage_pass = bool(
        args.allow_single_scenario
        or scenario_count >= 2
    )

    if not gap_pass:
        decision = (
            "STOP_SRA_NO_CORRUPTION_HEADROOM"
        )
    elif not recovery_pass:
        decision = (
            "STOP_SRA_ORACLE_RECOVERY_WEAK"
        )
    elif not (
        positive_pass
        and personal_gain_pass
        and budget_pass
        and scenario_coverage_pass
    ):
        decision = (
            "PROCEED_SHARED_RECOVERY_ONLY_"
            "PERSONALIZATION_NOT_SUPPORTED"
        )
    else:
        decision = (
            "PROCEED_FEDSPR_PERSONALIZED_"
            "SPECTRAL_RECOVERY"
        )

    go_no_go = pd.DataFrame(
        [
            {
                "decision": decision,
                "primary_rate": args.primary_rate,
                "mean_corruption_gap": float(
                    primary["corruption_gap"].mean()
                ),
                "mean_personalized_recovery_gain": float(
                    primary[
                        "personalized_recovery_gain"
                    ].mean()
                ),
                "mean_personalized_recovery_fraction": float(
                    recovery_values.mean()
                ),
                "mean_client_positive_rate": float(
                    primary[
                        "client_positive_rate"
                    ].mean()
                ),
                "mean_personalized_vs_global": float(
                    primary[
                        "personalized_vs_global"
                    ].mean()
                ),
                "mean_personalized_budget_std": float(
                    primary[
                        "personalized_budget_std"
                    ].mean()
                ),
                "scenario_count": scenario_count,
                "gap_pass": int(gap_pass),
                "recovery_pass": int(recovery_pass),
                "client_positive_pass": int(
                    positive_pass
                ),
                "personal_gain_pass": int(
                    personal_gain_pass
                ),
                "budget_diversity_pass": int(
                    budget_pass
                ),
                "scenario_coverage_pass": int(
                    scenario_coverage_pass
                ),
            }
        ]
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    run_summary.to_csv(
        output / "sra_run_summary.csv",
        index=False,
    )
    group_summary.to_csv(
        output / "sra_group_summary.csv",
        index=False,
    )
    client_selected.to_csv(
        output / "sra_client_selected.csv",
        index=False,
    )
    scenario_summary.to_csv(
        output / "sra_scenario_summary.csv",
        index=False,
    )
    go_no_go.to_csv(
        output / "sra_go_nogo.csv",
        index=False,
    )

    print("\n=== SRA GROUP SUMMARY ===")
    print(group_summary.to_string(index=False))
    print("\n=== SRA SCENARIO SUMMARY ===")
    print(scenario_summary.to_string(index=False))
    print("\n=== SRA GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
