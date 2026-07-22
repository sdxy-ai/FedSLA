#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


METHODS = ("local", "shared", "oracle", "always", "rc")
SCENARIOS = ("webkb3", "twitch6", "mix6", "mix10")


def parse_run_name(name: str) -> Dict[str, object]:
    wrapped = f"_{name}_"
    method = next(
        (
            value
            for value in METHODS
            if f"_{value}_" in wrapped
        ),
        "unknown",
    )
    scenario = next(
        (
            value
            for value in SCENARIOS
            if f"_{value}_" in wrapped
        ),
        "unknown",
    )
    tokens = name.split("_")
    seed = None
    rounds = None
    if "seed" in tokens:
        index = tokens.index("seed")
        if index + 1 < len(tokens):
            seed = int(tokens[index + 1])
    for token in tokens:
        if token.endswith("r") and token[:-1].isdigit():
            rounds = int(token[:-1])
    return {
        "scenario": scenario,
        "method": method,
        "seed": seed,
        "rounds": rounds,
    }


def _best_round(
    frame: pd.DataFrame,
    metric: str,
) -> int:
    if metric not in frame.columns:
        raise RuntimeError(
            f"selection metric {metric} not found"
        )
    ordered = frame.copy()
    ordered["_row_order"] = np.arange(
        len(ordered)
    )
    selected = ordered.sort_values(
        [metric, "_row_order"],
        ascending=[False, True],
    ).iloc[0]
    return int(selected["round"])


def _per_round_from_clients(
    clients: pd.DataFrame,
) -> pd.DataFrame:
    required = [
        "round",
        "base_val_macro_f1",
        "base_test_macro_f1",
        "val_macro_f1",
        "test_macro_f1",
        "test_macro_f1_gain",
    ]
    missing = [
        column
        for column in required
        if column not in clients.columns
    ]
    if missing:
        raise RuntimeError(
            f"client_metrics.csv missing {missing}"
        )
    grouped = (
        clients.groupby(
            "round",
            as_index=False,
        )
        .agg(
            mean_base_val_macro_f1=(
                "base_val_macro_f1",
                "mean",
            ),
            mean_base_test_macro_f1=(
                "base_test_macro_f1",
                "mean",
            ),
            mean_personalized_val_macro_f1=(
                "val_macro_f1",
                "mean",
            ),
            mean_personalized_test_macro_f1=(
                "test_macro_f1",
                "mean",
            ),
            mean_paired_test_gain=(
                "test_macro_f1_gain",
                "mean",
            ),
        )
    )
    return grouped


def collect_runs(
    patterns: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    directories: List[Path] = []
    for pattern in patterns:
        directories.extend(
            Path(value)
            for value in glob.glob(pattern)
            if Path(value).is_dir()
        )

    run_rows: List[Dict[str, object]] = []
    client_frames: List[pd.DataFrame] = []

    for directory in sorted(set(directories)):
        metrics_path = directory / "metrics.csv"
        clients_path = directory / "client_metrics.csv"
        if (
            not metrics_path.is_file()
            or not clients_path.is_file()
        ):
            continue

        metadata = parse_run_name(
            directory.name
        )
        if metadata["method"] == "unknown":
            continue

        metrics = pd.read_csv(metrics_path)
        clients = pd.read_csv(clients_path)
        per_round = _per_round_from_clients(
            clients
        )

        # Every method is selected by the validation performance of its
        # zero-gate base branch. For local/shared, base and selected branches
        # are identical. For oracle/rc this makes the headroom estimate paired
        # within one run and independent of cross-run CUDA drift.
        base_selected_round = _best_round(
            per_round,
            "mean_base_val_macro_f1",
        )
        personalized_selected_round = _best_round(
            per_round,
            "mean_personalized_val_macro_f1",
        )

        base_row = per_round[
            per_round["round"].astype(int).eq(
                base_selected_round
            )
        ].iloc[0]
        personalized_row = per_round[
            per_round["round"].astype(int).eq(
                personalized_selected_round
            )
        ].iloc[0]

        run_rows.append(
            {
                "run_dir": str(directory),
                **metadata,
                "base_selected_round": int(
                    base_selected_round
                ),
                "personalized_selected_round": int(
                    personalized_selected_round
                ),
                "base_selected_val_macro_f1": float(
                    base_row[
                        "mean_base_val_macro_f1"
                    ]
                ),
                "base_selected_test_macro_f1": float(
                    base_row[
                        "mean_base_test_macro_f1"
                    ]
                ),
                "paired_personalized_test_macro_f1": float(
                    base_row[
                        "mean_personalized_test_macro_f1"
                    ]
                ),
                "paired_test_gain_mean": float(
                    base_row[
                        "mean_paired_test_gain"
                    ]
                ),
                "personalized_selected_val_macro_f1": float(
                    personalized_row[
                        "mean_personalized_val_macro_f1"
                    ]
                ),
                "personalized_selected_test_macro_f1": float(
                    personalized_row[
                        "mean_personalized_test_macro_f1"
                    ]
                ),
            }
        )

        clients = clients.copy()
        clients["scenario"] = metadata["scenario"]
        clients["method"] = metadata["method"]
        clients["seed"] = metadata["seed"]
        clients["run_dir"] = str(directory)
        clients["base_selected_round"] = int(
            base_selected_round
        )
        clients[
            "personalized_selected_round"
        ] = int(
            personalized_selected_round
        )
        client_frames.append(clients)

    if not run_rows or not client_frames:
        raise RuntimeError(
            "no complete FedSLA-XN runs matched"
        )

    return (
        pd.DataFrame(run_rows),
        pd.concat(
            client_frames,
            ignore_index=True,
        ),
    )


def select_paired_rows(
    runs: pd.DataFrame,
    clients: pd.DataFrame,
) -> pd.DataFrame:
    pieces = []
    for _, run in runs.iterrows():
        frame = clients[
            clients["run_dir"].eq(
                run["run_dir"]
            )
            & clients["round"].astype(int).eq(
                int(run["base_selected_round"])
            )
        ].copy()
        frame["selection_protocol"] = (
            "within_run_base_val"
        )
        pieces.append(frame)
    return pd.concat(
        pieces,
        ignore_index=True,
    )


def wide_client_table(
    selected: pd.DataFrame,
) -> pd.DataFrame:
    keys = [
        "scenario",
        "seed",
        "client_id",
        "dataset",
    ]
    static_columns = [
        "homophily",
        "heterophily",
        "label_high_frequency_ratio",
    ]
    metric_columns = [
        "round",
        "base_val_macro_f1",
        "base_test_macro_f1",
        "val_macro_f1",
        "test_macro_f1",
        "test_macro_f1_gain",
        "selected_rank",
        "selected_gamma",
        "paired_mean_gain",
        "paired_lcb",
        "effective_adapter_params",
    ]

    result = None
    for method in METHODS:
        frame = selected[
            selected["method"].eq(method)
        ].copy()
        if frame.empty:
            continue
        available = [
            column
            for column in (
                static_columns
                + metric_columns
            )
            if column in frame.columns
        ]
        frame = frame[keys + available]
        frame = frame.rename(
            columns={
                column: f"{method}_{column}"
                for column in available
            }
        )
        if result is None:
            result = frame
        else:
            result = result.merge(
                frame,
                on=keys,
                how="outer",
            )

    if result is None:
        raise RuntimeError(
            "no method-specific client table"
        )

    for method in METHODS:
        for source in static_columns:
            column = f"{method}_{source}"
            if column in result:
                if source not in result:
                    result[source] = np.nan
                result[source] = result[
                    source
                ].fillna(result[column])

    if {
        "shared_test_macro_f1",
        "local_test_macro_f1",
    }.issubset(result.columns):
        result["shared_vs_local"] = (
            result["shared_test_macro_f1"]
            - result["local_test_macro_f1"]
        )

    if "oracle_test_macro_f1_gain" in result:
        result["oracle_headroom"] = result[
            "oracle_test_macro_f1_gain"
        ]
        result["oracle_active"] = (
            result[
                "oracle_selected_rank"
            ].fillna(0).astype(float)
            > 0.0
        ) & (
            result[
                "oracle_selected_gamma"
            ].fillna(0).astype(float)
            > 0.0
        )

    if "rc_test_macro_f1_gain" in result:
        result["rc_gain"] = result[
            "rc_test_macro_f1_gain"
        ]
        result["rc_active"] = (
            result[
                "rc_selected_rank"
            ].fillna(0).astype(float)
            > 0.0
        ) & (
            result[
                "rc_selected_gamma"
            ].fillna(0).astype(float)
            > 0.0
        )
        if "oracle_headroom" in result:
            denominator = result[
                "oracle_headroom"
            ].where(
                result["oracle_headroom"]
                > 1e-12,
                np.nan,
            )
            result[
                "rc_recovery_fraction"
            ] = result["rc_gain"] / denominator

    return result


def rank_spearman(
    left: pd.Series,
    right: pd.Series,
    minimum_points: int,
) -> float:
    frame = pd.DataFrame(
        {
            "left": pd.to_numeric(
                left,
                errors="coerce",
            ),
            "right": pd.to_numeric(
                right,
                errors="coerce",
            ),
        }
    ).dropna()
    if len(frame) < int(minimum_points):
        return float("nan")
    if (
        frame["left"].nunique() < 2
        or frame["right"].nunique() < 2
    ):
        return 0.0
    return float(
        frame["left"].rank().corr(
            frame["right"].rank()
        )
    )


def scenario_summary(
    wide: pd.DataFrame,
    hetero_threshold: float,
) -> pd.DataFrame:
    rows = []
    for (scenario, seed), frame in wide.groupby(
        ["scenario", "seed"],
        dropna=False,
    ):
        hetero = frame[
            frame["homophily"]
            < float(hetero_threshold)
        ]
        oracle = (
            frame["oracle_headroom"]
            if "oracle_headroom" in frame
            else pd.Series(dtype=float)
        )
        rows.append(
            {
                "scenario": scenario,
                "seed": seed,
                "client_count": int(len(frame)),
                "shared_vs_local_mean": float(
                    frame["shared_vs_local"].mean()
                    if "shared_vs_local" in frame
                    else np.nan
                ),
                "oracle_headroom_mean": float(
                    oracle.mean()
                    if len(oracle)
                    else np.nan
                ),
                "oracle_hetero_headroom_mean": float(
                    hetero[
                        "oracle_headroom"
                    ].mean()
                    if (
                        len(hetero)
                        and "oracle_headroom"
                        in hetero
                    )
                    else np.nan
                ),
                "oracle_positive_client_rate": float(
                    (oracle > 0.0).mean()
                    if len(oracle)
                    else np.nan
                ),
                "oracle_active_rate": float(
                    frame["oracle_active"].mean()
                    if "oracle_active" in frame
                    else np.nan
                ),
                "rc_gain_mean": float(
                    frame["rc_gain"].mean()
                    if "rc_gain" in frame
                    else np.nan
                ),
                "rc_negative_transfer_rate": float(
                    (
                        frame.loc[
                            frame[
                                "rc_active"
                            ],
                            "rc_gain",
                        ]
                        < 0.0
                    ).mean()
                    if (
                        "rc_gain" in frame
                        and "rc_active" in frame
                        and frame[
                            "rc_active"
                        ].any()
                    )
                    else np.nan
                ),
                "rc_recovery_fraction_mean": float(
                    frame.loc[
                        frame[
                            "oracle_headroom"
                        ]
                        > 0.0,
                        "rc_recovery_fraction",
                    ].replace(
                        [np.inf, -np.inf],
                        np.nan,
                    ).mean()
                    if (
                        "rc_recovery_fraction"
                        in frame
                    )
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "patterns",
        nargs="+",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    parser.add_argument(
        "--hetero-threshold",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--min-shared-vs-local",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--min-overall-headroom",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--min-hetero-headroom",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--min-positive-client-rate",
        type=float,
        default=0.70,
    )
    parser.add_argument(
        "--min-predictive-spearman",
        type=float,
        default=0.40,
    )
    parser.add_argument(
        "--min-predictive-points",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--min-rc-recovery-fraction",
        type=float,
        default=0.60,
    )
    parser.add_argument(
        "--max-rc-negative-transfer-rate",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--diagnostic-only",
        action="store_true",
    )
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    runs, clients = collect_runs(
        args.patterns
    )
    paired = select_paired_rows(
        runs,
        clients,
    )
    wide = wide_client_table(paired)
    scenarios = scenario_summary(
        wide,
        args.hetero_threshold,
    )

    shared_vs_local = float(
        wide["shared_vs_local"].mean()
        if "shared_vs_local" in wide
        else np.nan
    )
    overall_headroom = float(
        wide["oracle_headroom"].mean()
        if "oracle_headroom" in wide
        else np.nan
    )
    hetero = wide[
        wide["homophily"]
        < args.hetero_threshold
    ]
    hetero_headroom = float(
        hetero["oracle_headroom"].mean()
        if (
            len(hetero)
            and "oracle_headroom" in hetero
        )
        else np.nan
    )
    positive_rate = float(
        (
            wide["oracle_headroom"]
            > 0.0
        ).mean()
        if "oracle_headroom" in wide
        else np.nan
    )

    correlations = {
        "homophily_gamma_spearman": (
            rank_spearman(
                wide["homophily"],
                wide[
                    "oracle_selected_gamma"
                ],
                args.min_predictive_points,
            )
            if "oracle_selected_gamma" in wide
            else np.nan
        ),
        "highfreq_gamma_spearman": (
            rank_spearman(
                wide[
                    "label_high_frequency_ratio"
                ],
                wide[
                    "oracle_selected_gamma"
                ],
                args.min_predictive_points,
            )
            if "oracle_selected_gamma" in wide
            else np.nan
        ),
        "homophily_headroom_spearman": (
            rank_spearman(
                wide["homophily"],
                wide["oracle_headroom"],
                args.min_predictive_points,
            )
            if "oracle_headroom" in wide
            else np.nan
        ),
        "highfreq_headroom_spearman": (
            rank_spearman(
                wide[
                    "label_high_frequency_ratio"
                ],
                wide["oracle_headroom"],
                args.min_predictive_points,
            )
            if "oracle_headroom" in wide
            else np.nan
        ),
    }
    finite = np.asarray(
        list(correlations.values()),
        dtype=float,
    )
    predictive_strength = float(
        np.nanmax(np.abs(finite))
        if np.isfinite(finite).any()
        else np.nan
    )

    rc_available = (
        "rc_gain" in wide
        and wide["rc_gain"].notna().any()
    )
    if rc_available:
        active = wide[
            "rc_active"
        ].fillna(False)
        active_gains = wide.loc[
            active,
            "rc_gain",
        ]
        rc_negative_rate = float(
            (active_gains < 0.0).mean()
            if len(active_gains)
            else 0.0
        )
        rc_recovery = float(
            wide.loc[
                wide["oracle_headroom"] > 0.0,
                "rc_recovery_fraction",
            ].replace(
                [np.inf, -np.inf],
                np.nan,
            ).mean()
        )
        rc_gain = float(
            wide["rc_gain"].mean()
        )
    else:
        rc_negative_rate = np.nan
        rc_recovery = np.nan
        rc_gain = np.nan

    audit_a_pass = bool(
        np.isfinite(shared_vs_local)
        and shared_vs_local
        >= args.min_shared_vs_local
    )
    audit_b_pass = bool(
        np.isfinite(overall_headroom)
        and np.isfinite(hetero_headroom)
        and np.isfinite(positive_rate)
        and overall_headroom
        >= args.min_overall_headroom
        and hetero_headroom
        >= args.min_hetero_headroom
        and positive_rate
        >= args.min_positive_client_rate
    )
    predictive_pass = bool(
        np.isfinite(predictive_strength)
        and predictive_strength
        >= args.min_predictive_spearman
    )
    audit_c_pass = bool(
        not rc_available
        or (
            rc_recovery
            >= args.min_rc_recovery_fraction
            and rc_negative_rate
            <= args.max_rc_negative_transfer_rate
        )
    )

    if args.diagnostic_only:
        decision = (
            "DIAGNOSTIC_ONLY_NO_GO_NOGO"
        )
    elif not audit_a_pass:
        decision = (
            "STOP_NO_CROSS_NETWORK_"
            "FEDERATION_VALUE"
        )
    elif not audit_b_pass:
        decision = (
            "STOP_NO_NODE_SPECTRAL_HEADROOM"
        )
    elif not predictive_pass:
        decision = (
            "STOP_SPECTRAL_STATE_NOT_PREDICTIVE"
        )
    elif not rc_available:
        decision = (
            "PROCEED_TO_FEDSLA_XN_RC_AUDIT"
        )
    elif not audit_c_pass:
        decision = (
            "PROCEED_HEADROOM_ONLY_"
            "REDESIGN_RC_GATE"
        )
    else:
        decision = "PROCEED_FEDSLA_XN_Q2"

    go = pd.DataFrame(
        [
            {
                "decision": decision,
                "selection_protocol": (
                    "within_run_base_val"
                ),
                "shared_vs_local_mean": (
                    shared_vs_local
                ),
                "oracle_headroom_mean": (
                    overall_headroom
                ),
                "oracle_hetero_headroom_mean": (
                    hetero_headroom
                ),
                "oracle_positive_client_rate": (
                    positive_rate
                ),
                "predictive_point_count": int(
                    len(wide)
                ),
                **correlations,
                "predictive_strength": (
                    predictive_strength
                ),
                "rc_gain_mean": rc_gain,
                "rc_recovery_fraction_mean": (
                    rc_recovery
                ),
                "rc_negative_transfer_rate": (
                    rc_negative_rate
                ),
                "audit_a_pass": int(
                    audit_a_pass
                ),
                "audit_b_pass": int(
                    audit_b_pass
                ),
                "audit_b_predictive_pass": int(
                    predictive_pass
                ),
                "audit_c_pass": int(
                    audit_c_pass
                ),
            }
        ]
    )

    runs.to_csv(
        output / "xn_run_summary.csv",
        index=False,
    )
    paired.to_csv(
        output
        / "xn_paired_selected_client_metrics.csv",
        index=False,
    )
    wide.to_csv(
        output
        / "xn_paired_client_summary.csv",
        index=False,
    )
    # Compatibility alias for earlier commands.
    wide.to_csv(
        output
        / "xn_matched_client_summary.csv",
        index=False,
    )
    scenarios.to_csv(
        output / "xn_scenario_summary.csv",
        index=False,
    )
    go.to_csv(
        output / "xn_go_nogo.csv",
        index=False,
    )

    print(
        "\n=== FEDSLA-XN PAIRED SCENARIO SUMMARY ==="
    )
    print(scenarios.to_string(index=False))
    print(
        "\n=== FEDSLA-XN PAIRED CLIENT SUMMARY ==="
    )
    display = [
        column
        for column in [
            "scenario",
            "seed",
            "dataset",
            "homophily",
            "shared_vs_local",
            "oracle_round",
            "oracle_base_test_macro_f1",
            "oracle_test_macro_f1",
            "oracle_headroom",
            "oracle_selected_rank",
            "oracle_selected_gamma",
            "oracle_active",
        ]
        if column in wide.columns
    ]
    print(wide[display].to_string(index=False))
    print(
        "\n=== FEDSLA-XN GO/NO-GO ==="
    )
    print(go.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
