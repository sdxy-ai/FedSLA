#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


CONFIGS = [
    "global",
    "single",
    "bsr_energy_prev",
    "bsr_energy_sent",
    "bsr_hybrid_sent",
    "bsr_hybrid_prev",
    "bsr_hybrid_nogate_full",
    "bsr_gate_sent",
    "bsr_full_prev",
    "bsr_full",
]

LABELS = {
    "global": "B0 Global-Cheb",
    "single": "B1 SUPA-v2 single",
    "bsr_energy_prev": (
        "B2 BSR-Energy + prev_avg"
    ),
    "bsr_energy_sent": (
        "B3 BSR-Energy + sent anchor"
    ),
    "bsr_hybrid_sent": (
        "B4 BSR-Hybrid + sent anchor"
    ),
    "bsr_hybrid_prev": (
        "B4a BSR-Hybrid + prev_avg"
    ),
    "bsr_hybrid_nogate_full": (
        "B4b BSR-Hybrid + classifier co-route"
    ),
    "bsr_gate_sent": (
        "B5 BSR-Hybrid + band gate"
    ),
    "bsr_full_prev": (
    "B6a FedSLA-BSR + prev_avg"
    ),
    "bsr_full": (
        "B6 FedSLA-BSR full"
    ),
}

CLIENT_COLUMNS = {
    "round": ("round", "current_round"),
    "client_id": ("client_id", "client"),
    "val_accuracy": (
        "val_accuracy",
        "accuracy_val",
        "val_acc",
    ),
    "test_accuracy": (
        "test_accuracy",
        "accuracy_test",
        "test_acc",
    ),
    "val_macro_f1": (
        "val_macro_f1",
        "macro_f1_val",
    ),
    "test_macro_f1": (
        "test_macro_f1",
        "macro_f1_test",
    ),
}

METRIC_ROUND_COLUMNS = (
    "current_round",
    "curr_round",
    "round",
)

DIAGNOSTICS = [
    "anchor_exact_rate",
    "bsr_route_diversity_l1",
    "bsr_reconstruction_error",
    "bsr_beta_low_mean",
    "bsr_beta_mid_mean",
    "bsr_beta_high_mean",
    "bsr_entropy_low_mean",
    "bsr_entropy_mid_mean",
    "bsr_entropy_high_mean",
    "bsr_self_low_mean",
    "bsr_self_mid_mean",
    "bsr_self_high_mean",
    "bsr_energy_low_mean",
    "bsr_energy_mid_mean",
    "bsr_energy_high_mean",
    "bsr_direction_similarity_mean",
]


def find_col(
    df: pd.DataFrame,
    candidates: Sequence[str],
) -> Optional[str]:
    return next(
        (
            column
            for column in candidates
            if column in df.columns
        ),
        None,
    )


def diagnostic_col(
    df: pd.DataFrame,
    name: str,
) -> Optional[str]:
    return find_col(
        df,
        (
            name,
            f"supa_{name}",
            f"current_{name}",
            f"current_supa_{name}",
        ),
    )


def parse_seeds(text: str) -> List[int]:
    return [
        int(item)
        for item in text.replace(
            ",",
            " ",
        ).split()
        if item
    ]


def parse_configs(text: str) -> List[str]:
    return [
        item
        for item in text.replace(
            ",",
            " ",
        ).split()
        if item
    ]


def fmt(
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


def markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(
            index=False
        )
    except Exception:
        return df.to_string(index=False)


def load_split(
    path: Path,
) -> Dict[int, Dict[str, int]]:
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    output = {}

    for client in payload["clients"]:
        client_id = int(
            client["client_id"]
        )
        output[client_id] = {
            "val_size": len(
                client["val_idx"]
            ),
            "test_size": len(
                client["test_idx"]
            ),
        }

    return output


def normalize_clients(
    path: Path,
    sizes: Dict[int, Dict[str, int]],
) -> pd.DataFrame:
    raw = pd.read_csv(path)
    columns = {}

    for name, candidates in (
        CLIENT_COLUMNS.items()
    ):
        column = find_col(
            raw,
            candidates,
        )

        if column is None:
            raise KeyError(
                f"{path}: missing {name}"
            )

        columns[name] = column

    df = pd.DataFrame(
        {
            "round": pd.to_numeric(
                raw[columns["round"]],
                errors="raise",
            ).astype(int),
            "client_id": pd.to_numeric(
                raw[columns["client_id"]],
                errors="raise",
            ).astype(int),
            "val_accuracy": pd.to_numeric(
                raw[
                    columns["val_accuracy"]
                ],
                errors="raise",
            ),
            "test_accuracy": pd.to_numeric(
                raw[
                    columns["test_accuracy"]
                ],
                errors="raise",
            ),
            "val_macro_f1": pd.to_numeric(
                raw[
                    columns["val_macro_f1"]
                ],
                errors="raise",
            ),
            "test_macro_f1": pd.to_numeric(
                raw[
                    columns["test_macro_f1"]
                ],
                errors="raise",
            ),
        }
    )

    df["val_size"] = df[
        "client_id"
    ].map(
        lambda client_id: sizes[
            int(client_id)
        ]["val_size"]
    )
    df["test_size"] = df[
        "client_id"
    ].map(
        lambda client_id: sizes[
            int(client_id)
        ]["test_size"]
    )

    return df


def weighted_mean(
    values: pd.Series,
    weights: pd.Series,
) -> float:
    return float(
        np.average(
            values.to_numpy(dtype=float),
            weights=weights.to_numpy(
                dtype=float
            ),
        )
    )


def round_table(
    clients: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for round_id, group in clients.groupby(
        "round",
        sort=True,
    ):
        test_acc = group[
            "test_accuracy"
        ].to_numpy(dtype=float)
        test_f1 = group[
            "test_macro_f1"
        ].to_numpy(dtype=float)
        val_acc = group[
            "val_accuracy"
        ].to_numpy(dtype=float)

        rows.append(
            {
                "round": int(round_id),
                "sw_val_accuracy": (
                    weighted_mean(
                        group[
                            "val_accuracy"
                        ],
                        group["val_size"],
                    )
                ),
                "sw_test_accuracy": (
                    weighted_mean(
                        group[
                            "test_accuracy"
                        ],
                        group["test_size"],
                    )
                ),
                "sw_test_macro_f1": (
                    weighted_mean(
                        group[
                            "test_macro_f1"
                        ],
                        group["test_size"],
                    )
                ),
                "mc_val_accuracy": float(
                    np.mean(val_acc)
                ),
                "mc_test_accuracy": float(
                    np.mean(test_acc)
                ),
                "mc_test_macro_f1": float(
                    np.mean(test_f1)
                ),
                "worst_test_accuracy": float(
                    np.min(test_acc)
                ),
                "worst_test_macro_f1": float(
                    np.min(test_f1)
                ),
                "std_test_accuracy": float(
                    np.std(
                        test_acc,
                        ddof=0,
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def select_best(
    rounds: pd.DataFrame,
    policy: str,
) -> pd.Series:
    prefix = (
        "sw"
        if policy == "sample_weighted"
        else "mc"
    )
    column = f"{prefix}_val_accuracy"
    maximum = rounds[column].max()

    return (
        rounds[
            np.isclose(
                rounds[column],
                maximum,
                atol=1e-12,
                rtol=0.0,
            )
        ]
        .sort_values("round")
        .iloc[0]
    )


def active_diagnostics(
    metrics: pd.DataFrame,
) -> Dict[str, float]:
    active_column = find_col(
        metrics,
        (
            "supa_active",
            "active",
            "current_supa_active",
            "current_active",
        ),
    )

    if active_column is not None:
        active = metrics[
            pd.to_numeric(
                metrics[active_column],
                errors="coerce",
            )
            > 0
        ]
    else:
        active = metrics

    output = {}

    for name in DIAGNOSTICS:
        column = diagnostic_col(
            active,
            name,
        )

        if column is None or active.empty:
            output[name] = np.nan
            continue

        values = pd.to_numeric(
            active[column],
            errors="coerce",
        ).dropna()

        output[name] = (
            float(values.mean())
            if not values.empty
            else np.nan
        )

    return output


def build_summary(
    runs: pd.DataFrame,
    policy: str,
) -> pd.DataFrame:
    rows = []

    for config in runs[
        "config"
    ].drop_duplicates():
        subset = runs[
            (runs["config"] == config)
            & (runs["policy"] == policy)
        ]

        rows.append(
            {
                "Config": LABELS.get(
                    config,
                    config,
                ),
                "Runs": len(subset),
                "Seeds": ",".join(
                    map(
                        str,
                        sorted(
                            subset[
                                "seed"
                            ].astype(int)
                        ),
                    )
                ),
                "Best Val Acc": fmt(
                    subset[
                        "best_val_accuracy"
                    ]
                ),
                "Best Test Acc": fmt(
                    subset[
                        "best_test_accuracy"
                    ]
                ),
                "Best Macro-F1": fmt(
                    subset[
                        "best_test_macro_f1"
                    ]
                ),
                "Worst-client Acc": fmt(
                    subset[
                        "worst_test_accuracy"
                    ]
                ),
                "Worst-client Macro-F1": fmt(
                    subset[
                        "worst_test_macro_f1"
                    ]
                ),
                "Client Acc Std": fmt(
                    subset[
                        "std_test_accuracy"
                    ]
                ),
            }
        )

    return pd.DataFrame(rows)


def build_diagnostics(
    runs: pd.DataFrame,
) -> pd.DataFrame:
    subset = runs[
        runs["policy"]
        == "sample_weighted"
    ]

    rows = []

    for config in subset[
        "config"
    ].drop_duplicates():
        group = subset[
            subset["config"] == config
        ]

        row = {
            "Config": LABELS.get(
                config,
                config,
            ),
            "Runs": len(group),
        }

        for name in DIAGNOSTICS:
            row[name] = fmt(
                group[name]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="results",
    )
    parser.add_argument(
        "--split_dir",
        default="results/canonical_splits",
    )
    parser.add_argument(
        "--out_dir",
        default="paper_tables/bsrv1",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--seeds",
        default="0,1",
    )
    parser.add_argument(
        "--configs",
        default=",".join(CONFIGS),
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
    )
    args = parser.parse_args()

    root = Path(args.root)
    split_dir = Path(args.split_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seeds = parse_seeds(args.seeds)
    configs = parse_configs(
        args.configs
    )

    rows = []
    errors = []

    for config in configs:
        for seed in seeds:
            experiment = (
                f"bsrv1_bpn_{config}_"
                f"{args.rounds}r_seed{seed}"
            )
            result_dir = (
                root
                / f"{experiment}_seed_{seed}"
            )
            metrics_path = (
                result_dir / "metrics.csv"
            )
            clients_path = (
                result_dir
                / "client_metrics.csv"
            )
            split_path = (
                split_dir
                / f"bpn_seed{seed}.json"
            )

            try:
                metrics = pd.read_csv(
                    metrics_path
                )
                round_column = find_col(
                    metrics,
                    METRIC_ROUND_COLUMNS,
                )

                if round_column is None:
                    raise KeyError(
                        "metrics round column"
                    )

                last_round = int(
                    pd.to_numeric(
                        metrics[
                            round_column
                        ],
                        errors="raise",
                    ).iloc[-1]
                )

                if (
                    len(metrics) < args.rounds
                    or last_round
                    < args.rounds - 1
                ):
                    raise ValueError(
                        "incomplete metrics"
                    )

                sizes = load_split(
                    split_path
                )
                clients = normalize_clients(
                    clients_path,
                    sizes,
                )
                rounds = round_table(
                    clients
                )
                diagnostics = (
                    active_diagnostics(
                        metrics
                    )
                )

                for policy in (
                    "sample_weighted",
                    "macro_client",
                ):
                    best = select_best(
                        rounds,
                        policy,
                    )
                    prefix = (
                        "sw"
                        if policy
                        == "sample_weighted"
                        else "mc"
                    )

                    rows.append(
                        {
                            "config": config,
                            "seed": seed,
                            "policy": policy,
                            "best_round": int(
                                best["round"]
                            ),
                            "best_val_accuracy": float(
                                best[
                                    f"{prefix}_val_accuracy"
                                ]
                            ),
                            "best_test_accuracy": float(
                                best[
                                    f"{prefix}_test_accuracy"
                                ]
                            ),
                            "best_test_macro_f1": float(
                                best[
                                    f"{prefix}_test_macro_f1"
                                ]
                            ),
                            "worst_test_accuracy": float(
                                best[
                                    "worst_test_accuracy"
                                ]
                            ),
                            "worst_test_macro_f1": float(
                                best[
                                    "worst_test_macro_f1"
                                ]
                            ),
                            "std_test_accuracy": float(
                                best[
                                    "std_test_accuracy"
                                ]
                            ),
                            **diagnostics,
                        }
                    )
            except Exception as error:
                errors.append(
                    f"{config}, seed={seed}: "
                    f"{type(error).__name__}: "
                    f"{error}"
                )

    if errors and not args.allow_missing:
        raise RuntimeError(
            "BSR analysis failed:\n- "
            + "\n- ".join(errors)
        )

    if not rows:
        raise RuntimeError(
            "No complete BSR runs"
        )

    runs = pd.DataFrame(rows)
    runs.to_csv(
        out_dir / "run_level.csv",
        index=False,
    )

    for policy in (
        "sample_weighted",
        "macro_client",
    ):
        table = build_summary(
            runs,
            policy,
        )
        table.to_csv(
            out_dir
            / f"table_{policy}.csv",
            index=False,
        )
        (
            out_dir
            / f"table_{policy}.md"
        ).write_text(
            markdown(table),
            encoding="utf-8",
        )

        print(
            f"\n=== {policy} ==="
        )
        print(markdown(table))

    diagnostics = build_diagnostics(
        runs
    )
    diagnostics.to_csv(
        out_dir
        / "table_bsr_diagnostics.csv",
        index=False,
    )
    (
        out_dir
        / "table_bsr_diagnostics.md"
    ).write_text(
        markdown(diagnostics),
        encoding="utf-8",
    )

    print(
        "\n=== BSR diagnostics ==="
    )
    print(markdown(diagnostics))

    if errors:
        (
            out_dir / "missing.txt"
        ).write_text(
            "\n".join(errors),
            encoding="utf-8",
        )

    print(
        f"\nSaved to: "
        f"{out_dir.resolve()}"
    )


if __name__ == "__main__":
    main()