#!/usr/bin/env python3
"""
Summarize the 3-seed, 100-round FedSLA-SUPA-v3 ablation runs.

Expected experiment directories under --root:

    strictv3_bpn_global_cheb_seed{seed}_seed_{seed}
    strictv3_bpn_alpha0_seed{seed}_seed_{seed}
    strictv3_bpn_anchor_only_seed{seed}_seed_{seed}
    strictv3_bpn_two_layer_suf_seed{seed}_seed_{seed}
    strictv3_bpn_supa_full_seed{seed}_seed_{seed}

The script selects test results using each run's validation-selected best round.
It writes:

1. run-level raw summary;
2. paper-style overall table;
3. paired per-seed deltas for SUPA-v3-full;
4. client-level results at the validation-selected round;
5. SUPA diagnostics for A2/A3/A4;
6. a completeness report.

Usage:

    python scripts/analyze_bpn_supa_v3_ablation.py \
      --root results \
      --rounds 100 \
      --seeds 0,1,2 \
      --out_dir paper_tables/supa_v3_ablation
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


METHODS: Sequence[Tuple[str, str, str]] = [
    (
        "A0 Global-Cheb",
        "strictv3_bpn_global_cheb_seed{seed}",
        "A0",
    ),
    (
        "A1 Corrected-alpha0",
        "strictv3_bpn_alpha0_seed{seed}",
        "A1",
    ),
    (
        "A2 Anchor-only",
        "strictv3_bpn_anchor_only_seed{seed}",
        "A2",
    ),
    (
        "A3 Two-layer-SUF",
        "strictv3_bpn_two_layer_suf_seed{seed}",
        "A3",
    ),
    (
        "A4 SUPA-v3-full",
        "strictv3_bpn_supa_full_seed{seed}",
        "A4",
    ),
]

CLIENT_NAMES = {
    0: "BZR",
    1: "PROTEINS",
    2: "NCI1",
}

CANDIDATES: Dict[str, Sequence[str]] = {
    "round": [
        "current_round",
        "curr_round",
        "round",
    ],
    "best_round": [
        "best_round",
    ],
    "best_val_acc": [
        "best_val_accuracy",
        "best_validation_accuracy",
    ],
    "best_test_acc": [
        "best_test_accuracy",
        "best_acc",
    ],
    "best_val_f1": [
        "best_val_macro_f1",
        "best_validation_macro_f1",
    ],
    "best_test_f1": [
        "best_test_macro_f1",
        "best_macro_f1",
    ],
    "best_worst_test_acc": [
        "best_worst_test_accuracy",
        "best_worst_acc",
    ],
    "best_worst_test_f1": [
        "best_worst_test_macro_f1",
        "best_worst_macro_f1",
    ],
    "best_std_test_acc": [
        "best_std_test_accuracy",
        "best_test_accuracy_std",
        "best_std_acc",
    ],
    "best_std_test_f1": [
        "best_std_test_macro_f1",
        "best_test_macro_f1_std",
        "best_std_macro_f1",
    ],
    "current_test_acc": [
        "current_test_accuracy",
        "curr_test_accuracy",
        "current_acc",
    ],
    "current_test_f1": [
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "current_macro_f1",
    ],
    "current_std_test_acc": [
        "current_std_test_accuracy",
        "std_test_accuracy",
        "current_test_accuracy_std",
    ],
    "current_std_test_f1": [
        "current_std_test_macro_f1",
        "std_test_macro_f1",
        "current_test_macro_f1_std",
    ],
    "upload": [
        "current_upload_params",
        "upload_params",
        "upload",
    ],
    "download": [
        "current_download_params",
        "download_params",
        "download",
    ],
    "total_comm": [
        "current_total_comm_params",
        "total_comm_params",
    ],
    "adapter_params_avg": [
        "current_adapter_params_avg",
        "adapter_params_avg",
    ],
}

CLIENT_CANDIDATES: Dict[str, Sequence[str]] = {
    "round": [
        "round",
        "current_round",
    ],
    "client": [
        "client_id",
        "client",
    ],
    "test_acc": [
        "test_accuracy",
        "accuracy_test",
        "test_acc",
    ],
    "test_f1": [
        "test_macro_f1",
        "macro_f1_test",
    ],
    "val_acc": [
        "val_accuracy",
        "accuracy_val",
        "val_acc",
    ],
    "val_f1": [
        "val_macro_f1",
        "macro_f1_val",
    ],
}

DIAGNOSTIC_CANDIDATES: Dict[str, Sequence[str]] = {
    "supa_active": [
        "current_supa_active",
        "supa_active",
    ],
    "supa_beta_mean": [
        "current_supa_beta_mean",
        "current_supa_beta",
    ],
    "supa_beta_min": [
        "current_supa_beta_min",
    ],
    "supa_beta_max": [
        "current_supa_beta_max",
    ],
    "supa_entropy_mean": [
        "current_supa_entropy_mean",
        "supa_entropy_mean",
    ],
    "supa_self_weight_mean": [
        "current_supa_self_weight_mean",
    ],
    "supa_confidence_mean": [
        "current_supa_confidence_mean",
    ],
    "supa_heterogeneity_mean": [
        "current_supa_heterogeneity_mean",
    ],
    "supa_effective_cross": [
        "current_supa_effective_cross_transfer_mean",
    ],
    "supa_active_client_ratio": [
        "current_supa_active_client_ratio",
    ],
    "supa_fp_dim": [
        "current_supa_fingerprint_dim",
        "current_supa_fp_dim",
    ],
}


def find_col(
    df: pd.DataFrame,
    names: Sequence[str],
) -> Optional[str]:
    return next(
        (name for name in names if name in df.columns),
        None,
    )


def numeric_series(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


def scalar_from_row(
    row: pd.Series,
    df: pd.DataFrame,
    key: str,
) -> float:
    column = find_col(df, CANDIDATES[key])

    if column is None:
        return np.nan

    value = pd.to_numeric(
        pd.Series([row[column]]),
        errors="coerce",
    ).iloc[0]

    return float(value) if pd.notna(value) else np.nan


def mean_std_text(
    values: Iterable[float],
    digits: int = 4,
) -> str:
    series = pd.Series(
        list(values),
        dtype=float,
    ).dropna()

    if series.empty:
        return "-"

    if len(series) == 1:
        return f"{series.iloc[0]:.{digits}f}"

    return (
        f"{series.mean():.{digits}f} ± "
        f"{series.std(ddof=1):.{digits}f}"
    )


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        columns = list(df.columns)
        lines = [
            "| " + " | ".join(columns) + " |",
            "|" + "|".join(["---"] * len(columns)) + "|",
        ]

        for _, row in df.iterrows():
            lines.append(
                "| "
                + " | ".join(
                    str(row[column])
                    for column in columns
                )
                + " |"
            )

        return "\n".join(lines)


def parse_seeds(text: str) -> List[int]:
    normalized = text.replace(" ", ",")

    return [
        int(item)
        for item in normalized.split(",")
        if item.strip()
    ]


def locate_result_dir(
    root: Path,
    template: str,
    seed: int,
) -> Path:
    experiment = template.format(seed=seed)
    expected = root / f"{experiment}_seed_{seed}"

    if expected.is_dir():
        return expected

    # Defensive fallback for a repository that changed the suffix behavior.
    alternatives = sorted(
        root.glob(f"{experiment}*")
    )

    directories = [
        path
        for path in alternatives
        if path.is_dir()
    ]

    if len(directories) == 1:
        return directories[0]

    return expected


def read_client_rows(
    result_dir: Path,
    method: str,
    method_id: str,
    seed: int,
    best_round: int,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    path = result_dir / "client_metrics.csv"

    if not path.is_file():
        return [], {}

    df = pd.read_csv(path)

    if df.empty:
        return [], {}

    round_col = find_col(
        df,
        CLIENT_CANDIDATES["round"],
    )
    client_col = find_col(
        df,
        CLIENT_CANDIDATES["client"],
    )
    test_acc_col = find_col(
        df,
        CLIENT_CANDIDATES["test_acc"],
    )
    test_f1_col = find_col(
        df,
        CLIENT_CANDIDATES["test_f1"],
    )
    val_acc_col = find_col(
        df,
        CLIENT_CANDIDATES["val_acc"],
    )
    val_f1_col = find_col(
        df,
        CLIENT_CANDIDATES["val_f1"],
    )

    if not all(
        [
            round_col,
            client_col,
            test_acc_col,
            test_f1_col,
        ]
    ):
        return [], {}

    selected = df[
        numeric_series(df, round_col)
        == int(best_round)
    ].copy()

    rows: List[Dict[str, object]] = []

    for _, row in selected.iterrows():
        client_id = int(row[client_col])

        output = {
            "method_id": method_id,
            "method": method,
            "seed": seed,
            "best_round": int(best_round),
            "client_id": client_id,
            "dataset": CLIENT_NAMES.get(
                client_id,
                str(client_id),
            ),
            "test_accuracy": float(row[test_acc_col]),
            "test_macro_f1": float(row[test_f1_col]),
        }

        if val_acc_col is not None:
            output["val_accuracy"] = float(
                row[val_acc_col]
            )

        if val_f1_col is not None:
            output["val_macro_f1"] = float(
                row[val_f1_col]
            )

        rows.append(output)

    fallback: Dict[str, float] = {}

    if rows:
        test_acc = np.asarray(
            [row["test_accuracy"] for row in rows],
            dtype=float,
        )
        test_f1 = np.asarray(
            [row["test_macro_f1"] for row in rows],
            dtype=float,
        )

        fallback = {
            "best_worst_test_acc_from_clients": float(
                np.min(test_acc)
            ),
            "best_worst_test_f1_from_clients": float(
                np.min(test_f1)
            ),
            "best_std_test_acc_from_clients": float(
                np.std(test_acc, ddof=0)
            ),
            "best_std_test_f1_from_clients": float(
                np.std(test_f1, ddof=0)
            ),
        }

    return rows, fallback


def read_run(
    root: Path,
    method: str,
    method_id: str,
    template: str,
    seed: int,
    expected_rounds: int,
) -> Tuple[
    Optional[Dict[str, object]],
    Optional[pd.DataFrame],
    List[Dict[str, object]],
    Optional[str],
]:
    result_dir = locate_result_dir(
        root,
        template,
        seed,
    )
    metrics_path = result_dir / "metrics.csv"

    if not metrics_path.is_file():
        return (
            None,
            None,
            [],
            f"missing {metrics_path}",
        )

    df = pd.read_csv(metrics_path)

    if df.empty:
        return (
            None,
            None,
            [],
            f"empty {metrics_path}",
        )

    round_col = find_col(
        df,
        CANDIDATES["round"],
    )

    if round_col is None:
        return (
            None,
            None,
            [],
            f"no round column in {metrics_path}",
        )

    rounds = numeric_series(df, round_col)
    last_round = int(rounds.iloc[-1])

    if (
        len(df) < expected_rounds
        or last_round < expected_rounds - 1
    ):
        return (
            None,
            None,
            [],
            (
                f"incomplete {metrics_path}: "
                f"rows={len(df)}, "
                f"last_round={last_round}"
            ),
        )

    last = df.iloc[-1]
    best_round_value = scalar_from_row(
        last,
        df,
        "best_round",
    )

    if not math.isfinite(best_round_value):
        return (
            None,
            None,
            [],
            f"missing best_round in {metrics_path}",
        )

    best_round = int(best_round_value)

    best_rows = df[
        rounds == best_round
    ]

    best_row = (
        best_rows.iloc[-1]
        if not best_rows.empty
        else last
    )

    client_rows, client_fallback = read_client_rows(
        result_dir=result_dir,
        method=method,
        method_id=method_id,
        seed=seed,
        best_round=best_round,
    )

    row: Dict[str, object] = {
        "method_id": method_id,
        "method": method,
        "seed": seed,
        "result_dir": str(result_dir),
        "rows": len(df),
        "last_round": last_round,
        "best_round": best_round,
        "best_val_accuracy": scalar_from_row(
            last,
            df,
            "best_val_acc",
        ),
        "best_test_accuracy": scalar_from_row(
            last,
            df,
            "best_test_acc",
        ),
        "best_val_macro_f1": scalar_from_row(
            last,
            df,
            "best_val_f1",
        ),
        "best_test_macro_f1": scalar_from_row(
            last,
            df,
            "best_test_f1",
        ),
        "best_worst_test_accuracy": scalar_from_row(
            last,
            df,
            "best_worst_test_acc",
        ),
        "best_worst_test_macro_f1": scalar_from_row(
            last,
            df,
            "best_worst_test_f1",
        ),
        "best_std_test_accuracy": scalar_from_row(
            last,
            df,
            "best_std_test_acc",
        ),
        "best_std_test_macro_f1": scalar_from_row(
            last,
            df,
            "best_std_test_f1",
        ),
        "final_test_accuracy": scalar_from_row(
            last,
            df,
            "current_test_acc",
        ),
        "final_test_macro_f1": scalar_from_row(
            last,
            df,
            "current_test_f1",
        ),
        "upload_params_per_round": scalar_from_row(
            last,
            df,
            "upload",
        ),
        "download_params_per_round": scalar_from_row(
            last,
            df,
            "download",
        ),
        "total_comm_params_per_round": scalar_from_row(
            last,
            df,
            "total_comm",
        ),
        "adapter_params_avg": scalar_from_row(
            last,
            df,
            "adapter_params_avg",
        ),
    }

    if not math.isfinite(
        float(row["best_std_test_accuracy"])
    ):
        row["best_std_test_accuracy"] = scalar_from_row(
            best_row,
            df,
            "current_std_test_acc",
        )

    if not math.isfinite(
        float(row["best_std_test_macro_f1"])
    ):
        row["best_std_test_macro_f1"] = scalar_from_row(
            best_row,
            df,
            "current_std_test_f1",
        )

    fallback_map = {
        "best_worst_test_accuracy": (
            "best_worst_test_acc_from_clients"
        ),
        "best_worst_test_macro_f1": (
            "best_worst_test_f1_from_clients"
        ),
        "best_std_test_accuracy": (
            "best_std_test_acc_from_clients"
        ),
        "best_std_test_macro_f1": (
            "best_std_test_f1_from_clients"
        ),
    }

    for output_name, fallback_name in fallback_map.items():
        current = float(row[output_name])

        if (
            not math.isfinite(current)
            and fallback_name in client_fallback
        ):
            row[output_name] = client_fallback[
                fallback_name
            ]

    active_col = find_col(
        df,
        DIAGNOSTIC_CANDIDATES["supa_active"],
    )

    if active_col is not None:
        active_mask = (
            numeric_series(df, active_col)
            >= 0.5
        )
        active = df[active_mask].copy()
    else:
        active = df.iloc[0:0].copy()

    row["supa_active_rounds"] = len(active)
    row["supa_active_rate"] = (
        float(len(active) / len(df))
        if len(df)
        else np.nan
    )

    for output_name, candidates in (
        DIAGNOSTIC_CANDIDATES.items()
    ):
        if output_name == "supa_active":
            continue

        column = find_col(active, candidates)

        if (
            column is None
            or active.empty
        ):
            row[output_name] = np.nan
            continue

        row[output_name] = float(
            numeric_series(
                active,
                column,
            ).mean()
        )

    return row, df, client_rows, None


def build_overall_summary(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for method, _, method_id in METHODS:
        subset = runs[
            runs["method_id"] == method_id
        ]

        rows.append(
            {
                "ID": method_id,
                "Method": method,
                "Runs": len(subset),
                "Seeds": (
                    ",".join(
                        map(
                            str,
                            sorted(
                                subset["seed"]
                                .astype(int)
                                .tolist()
                            ),
                        )
                    )
                    if len(subset)
                    else "-"
                ),
                "Best Test Acc": mean_std_text(
                    subset["best_test_accuracy"]
                ),
                "Best Test Macro-F1": mean_std_text(
                    subset["best_test_macro_f1"]
                ),
                "Worst-client Acc": mean_std_text(
                    subset[
                        "best_worst_test_accuracy"
                    ]
                ),
                "Worst-client Macro-F1": mean_std_text(
                    subset[
                        "best_worst_test_macro_f1"
                    ]
                ),
                "Client Acc Std": mean_std_text(
                    subset[
                        "best_std_test_accuracy"
                    ]
                ),
                "Upload/round": mean_std_text(
                    subset[
                        "upload_params_per_round"
                    ],
                    digits=0,
                ),
                "Download/round": mean_std_text(
                    subset[
                        "download_params_per_round"
                    ],
                    digits=0,
                ),
                "Private params": mean_std_text(
                    subset["adapter_params_avg"],
                    digits=0,
                ),
            }
        )

    return pd.DataFrame(rows)


def build_paired_deltas(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    full = runs[
        runs["method_id"] == "A4"
    ].set_index("seed")

    metrics = [
        (
            "Best Test Acc",
            "best_test_accuracy",
            True,
        ),
        (
            "Best Test Macro-F1",
            "best_test_macro_f1",
            True,
        ),
        (
            "Worst-client Acc",
            "best_worst_test_accuracy",
            True,
        ),
        (
            "Worst-client Macro-F1",
            "best_worst_test_macro_f1",
            True,
        ),
        (
            "Client Acc Std",
            "best_std_test_accuracy",
            False,
        ),
    ]

    rows = []

    for method, _, method_id in METHODS:
        if method_id == "A4":
            continue

        comparator = runs[
            runs["method_id"] == method_id
        ].set_index("seed")

        common = sorted(
            set(full.index)
            & set(comparator.index)
        )

        for display_name, column, higher_is_better in metrics:
            raw_deltas = []
            oriented_gains = []

            for seed in common:
                full_value = float(
                    full.loc[seed, column]
                )
                comparator_value = float(
                    comparator.loc[seed, column]
                )

                if not (
                    math.isfinite(full_value)
                    and math.isfinite(comparator_value)
                ):
                    continue

                raw_delta = (
                    full_value - comparator_value
                )
                gain = (
                    raw_delta
                    if higher_is_better
                    else -raw_delta
                )

                raw_deltas.append(raw_delta)
                oriented_gains.append(gain)

            rows.append(
                {
                    "Comparison": (
                        f"A4 SUPA-v3-full - {method}"
                    ),
                    "Metric": display_name,
                    "Seeds": ",".join(
                        map(str, common)
                    ),
                    "Mean raw delta": (
                        float(np.mean(raw_deltas))
                        if raw_deltas
                        else np.nan
                    ),
                    "Std raw delta": (
                        float(
                            np.std(
                                raw_deltas,
                                ddof=1,
                            )
                        )
                        if len(raw_deltas) > 1
                        else np.nan
                    ),
                    "Mean oriented gain": (
                        float(
                            np.mean(
                                oriented_gains
                            )
                        )
                        if oriented_gains
                        else np.nan
                    ),
                    "Wins": int(
                        sum(
                            gain > 1e-12
                            for gain in oriented_gains
                        )
                    ),
                    "Ties": int(
                        sum(
                            abs(gain) <= 1e-12
                            for gain in oriented_gains
                        )
                    ),
                    "Losses": int(
                        sum(
                            gain < -1e-12
                            for gain in oriented_gains
                        )
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_client_summary(
    clients: pd.DataFrame,
) -> pd.DataFrame:
    if clients.empty:
        return pd.DataFrame()

    grouped = (
        clients.groupby(
            [
                "method_id",
                "method",
                "client_id",
                "dataset",
            ],
            sort=False,
        )
        .agg(
            runs=("seed", "count"),
            accuracy_mean=(
                "test_accuracy",
                "mean",
            ),
            accuracy_std=(
                "test_accuracy",
                "std",
            ),
            macro_f1_mean=(
                "test_macro_f1",
                "mean",
            ),
            macro_f1_std=(
                "test_macro_f1",
                "std",
            ),
        )
        .reset_index()
    )

    grouped["Accuracy"] = grouped.apply(
        lambda row: (
            f"{row.accuracy_mean:.4f} ± "
            f"{0.0 if pd.isna(row.accuracy_std) else row.accuracy_std:.4f}"
        ),
        axis=1,
    )
    grouped["Macro-F1"] = grouped.apply(
        lambda row: (
            f"{row.macro_f1_mean:.4f} ± "
            f"{0.0 if pd.isna(row.macro_f1_std) else row.macro_f1_std:.4f}"
        ),
        axis=1,
    )

    return grouped[
        [
            "method_id",
            "method",
            "dataset",
            "runs",
            "Accuracy",
            "Macro-F1",
        ]
    ]


def build_diagnostic_summary(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    diagnostic_methods = runs[
        runs["method_id"].isin(
            ["A2", "A3", "A4"]
        )
    ].copy()

    if diagnostic_methods.empty:
        return pd.DataFrame()

    columns = [
        "supa_active_rate",
        "supa_beta_mean",
        "supa_beta_min",
        "supa_beta_max",
        "supa_entropy_mean",
        "supa_self_weight_mean",
        "supa_confidence_mean",
        "supa_heterogeneity_mean",
        "supa_effective_cross",
        "supa_active_client_ratio",
        "supa_fp_dim",
    ]

    rows = []

    for method, _, method_id in METHODS:
        if method_id not in {"A2", "A3", "A4"}:
            continue

        subset = diagnostic_methods[
            diagnostic_methods["method_id"]
            == method_id
        ]

        output = {
            "ID": method_id,
            "Method": method,
            "Runs": len(subset),
        }

        for column in columns:
            output[column] = mean_std_text(
                subset[column]
            )

        rows.append(output)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="results",
    )
    parser.add_argument(
        "--out_dir",
        default="paper_tables/supa_v3_ablation",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2",
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
    )
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seeds = parse_seeds(args.seeds)

    run_rows: List[Dict[str, object]] = []
    client_rows: List[Dict[str, object]] = []
    errors: List[str] = []

    for method, template, method_id in METHODS:
        for seed in seeds:
            (
                run_row,
                _,
                clients,
                error,
            ) = read_run(
                root=root,
                method=method,
                method_id=method_id,
                template=template,
                seed=seed,
                expected_rounds=args.rounds,
            )

            if error is not None:
                errors.append(error)
                continue

            assert run_row is not None
            run_rows.append(run_row)
            client_rows.extend(clients)

    completeness = pd.DataFrame(
        [
            {
                "status": "ERROR",
                "message": error,
            }
            for error in errors
        ]
    )

    if completeness.empty:
        completeness = pd.DataFrame(
            [
                {
                    "status": "PASS",
                    "message": (
                        f"All {len(METHODS) * len(seeds)} "
                        "expected runs are complete."
                    ),
                }
            ]
        )

    completeness.to_csv(
        out_dir / "completeness.csv",
        index=False,
    )

    if errors and not args.allow_missing:
        raise RuntimeError(
            "SUPA-v3 ablation results are incomplete:\n- "
            + "\n- ".join(errors)
        )

    if not run_rows:
        raise RuntimeError(
            "No complete SUPA-v3 ablation runs were found."
        )

    runs = pd.DataFrame(run_rows)
    runs = runs.sort_values(
        ["method_id", "seed"]
    ).reset_index(drop=True)

    runs.to_csv(
        out_dir / "bpn_supa_v3_run_level.csv",
        index=False,
    )

    overall = build_overall_summary(runs)
    overall.to_csv(
        out_dir / "table_bpn_supa_v3_ablation.csv",
        index=False,
    )
    (
        out_dir
        / "table_bpn_supa_v3_ablation.md"
    ).write_text(
        safe_markdown(overall),
        encoding="utf-8",
    )

    deltas = build_paired_deltas(runs)
    deltas.to_csv(
        out_dir / "table_bpn_supa_v3_paired_deltas.csv",
        index=False,
    )
    (
        out_dir
        / "table_bpn_supa_v3_paired_deltas.md"
    ).write_text(
        safe_markdown(deltas),
        encoding="utf-8",
    )

    clients = pd.DataFrame(client_rows)

    if not clients.empty:
        clients = clients.sort_values(
            [
                "method_id",
                "seed",
                "client_id",
            ]
        ).reset_index(drop=True)

        clients.to_csv(
            out_dir
            / "bpn_supa_v3_client_level.csv",
            index=False,
        )

        client_summary = build_client_summary(
            clients
        )
        client_summary.to_csv(
            out_dir
            / "table_bpn_supa_v3_clients.csv",
            index=False,
        )
        (
            out_dir
            / "table_bpn_supa_v3_clients.md"
        ).write_text(
            safe_markdown(client_summary),
            encoding="utf-8",
        )

    diagnostic_columns = [
        "method_id",
        "method",
        "seed",
        "supa_active_rounds",
        "supa_active_rate",
        "supa_beta_mean",
        "supa_beta_min",
        "supa_beta_max",
        "supa_entropy_mean",
        "supa_self_weight_mean",
        "supa_confidence_mean",
        "supa_heterogeneity_mean",
        "supa_effective_cross",
        "supa_active_client_ratio",
        "supa_fp_dim",
    ]

    diagnostics = runs[
        runs["method_id"].isin(
            ["A2", "A3", "A4"]
        )
    ][diagnostic_columns].copy()

    diagnostics.to_csv(
        out_dir
        / "bpn_supa_v3_diagnostics_run_level.csv",
        index=False,
    )

    diagnostic_summary = build_diagnostic_summary(
        runs
    )
    diagnostic_summary.to_csv(
        out_dir
        / "table_bpn_supa_v3_diagnostics.csv",
        index=False,
    )
    (
        out_dir
        / "table_bpn_supa_v3_diagnostics.md"
    ).write_text(
        safe_markdown(diagnostic_summary),
        encoding="utf-8",
    )

    print("\n=== Overall ablation table ===")
    print(safe_markdown(overall))

    print("\n=== A4 paired deltas ===")
    print(safe_markdown(deltas))

    print(
        "\nSaved analysis to: "
        f"{out_dir.resolve()}"
    )

    if errors:
        print("\nSkipped incomplete runs:")

        for error in errors:
            print(f"- {error}")


if __name__ == "__main__":
    main()