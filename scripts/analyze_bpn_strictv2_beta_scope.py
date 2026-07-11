#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


CLIENT_NAMES = {
    0: "BZR",
    1: "PROTEINS",
    2: "NCI1",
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

METRIC_COLUMNS = {
    "round": (
        "current_round",
        "curr_round",
        "round",
    ),
    "upload": (
        "current_upload_params",
        "upload_params",
        "upload",
    ),
    "download": (
        "current_download_params",
        "download_params",
        "download",
    ),
    "adapter": (
        "current_adapter_params_avg",
        "adapter_params_avg",
    ),
}


def find_col(
    df: pd.DataFrame,
    candidates: Sequence[str],
) -> Optional[str]:
    return next(
        (
            name
            for name in candidates
            if name in df.columns
        ),
        None,
    )


def parse_items(text: str) -> List[str]:
    return [
        item
        for item in text.replace(",", " ").split()
        if item
    ]


def parse_seeds(text: str) -> List[int]:
    return [
        int(item)
        for item in parse_items(text)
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


def safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def load_split_sizes(
    path: Path,
) -> Dict[int, Dict[str, int]]:
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    output = {}

    for client in payload["clients"]:
        client_id = int(client["client_id"])
        output[client_id] = {
            "val_size": len(client["val_idx"]),
            "test_size": len(client["test_idx"]),
        }

    return output


def normalize_clients(
    path: Path,
    sizes: Dict[int, Dict[str, int]],
) -> pd.DataFrame:
    raw = pd.read_csv(path)
    columns = {}

    for canonical, candidates in (
        CLIENT_COLUMNS.items()
    ):
        column = find_col(raw, candidates)

        if column is None:
            raise KeyError(
                f"{path}: missing {canonical}; "
                f"tried {candidates}"
            )

        columns[canonical] = column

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
                raw[columns["val_accuracy"]],
                errors="raise",
            ),
            "test_accuracy": pd.to_numeric(
                raw[columns["test_accuracy"]],
                errors="raise",
            ),
            "val_macro_f1": pd.to_numeric(
                raw[columns["val_macro_f1"]],
                errors="raise",
            ),
            "test_macro_f1": pd.to_numeric(
                raw[columns["test_macro_f1"]],
                errors="raise",
            ),
        }
    )

    df["val_size"] = df["client_id"].map(
        lambda client_id: sizes[
            int(client_id)
        ]["val_size"]
    )
    df["test_size"] = df["client_id"].map(
        lambda client_id: sizes[
            int(client_id)
        ]["test_size"]
    )

    return df.sort_values(
        ["round", "client_id"]
    ).reset_index(drop=True)


def weighted_mean(
    values: pd.Series,
    weights: pd.Series,
) -> float:
    return float(
        np.average(
            values.to_numpy(dtype=float),
            weights=weights.to_numpy(dtype=float),
        )
    )


def build_rounds(
    clients: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for round_id, group in clients.groupby(
        "round",
        sort=True,
    ):
        group = group.sort_values("client_id")

        if set(group["client_id"]) != set(
            CLIENT_NAMES
        ):
            raise ValueError(
                f"round={round_id}: "
                "incomplete client rows"
            )

        val_acc = group[
            "val_accuracy"
        ].to_numpy(dtype=float)
        val_f1 = group[
            "val_macro_f1"
        ].to_numpy(dtype=float)
        test_acc = group[
            "test_accuracy"
        ].to_numpy(dtype=float)
        test_f1 = group[
            "test_macro_f1"
        ].to_numpy(dtype=float)

        rows.append(
            {
                "round": int(round_id),
                "sw_val_accuracy": weighted_mean(
                    group["val_accuracy"],
                    group["val_size"],
                ),
                "sw_test_accuracy": weighted_mean(
                    group["test_accuracy"],
                    group["test_size"],
                ),
                "sw_val_macro_f1": weighted_mean(
                    group["val_macro_f1"],
                    group["val_size"],
                ),
                "sw_test_macro_f1": weighted_mean(
                    group["test_macro_f1"],
                    group["test_size"],
                ),
                "mc_val_accuracy": float(
                    group["val_accuracy"].mean()
                ),
                "mc_test_accuracy": float(
                    group["test_accuracy"].mean()
                ),
                "mc_val_macro_f1": float(
                    group["val_macro_f1"].mean()
                ),
                "mc_test_macro_f1": float(
                    group["test_macro_f1"].mean()
                ),
                "worst_val_accuracy": float(
                    np.min(val_acc)
                ),
                "worst_val_macro_f1": float(
                    np.min(val_f1)
                ),
                "std_val_accuracy": float(
                    np.std(val_acc, ddof=0)
                ),
                "worst_test_accuracy": float(
                    np.min(test_acc)
                ),
                "worst_test_macro_f1": float(
                    np.min(test_f1)
                ),
                "std_test_accuracy": float(
                    np.std(test_acc, ddof=0)
                ),
            }
        )

    return pd.DataFrame(rows)


def metric_scalar(
    metrics: pd.DataFrame,
    key: str,
) -> float:
    column = find_col(
        metrics,
        METRIC_COLUMNS[key],
    )

    if column is None:
        return np.nan

    value = pd.to_numeric(
        pd.Series(
            [metrics.iloc[-1][column]]
        ),
        errors="coerce",
    ).iloc[0]

    return (
        float(value)
        if pd.notna(value)
        else np.nan
    )


def read_run(
    result_dir: Path,
    split_path: Path,
    expected_rounds: int,
):
    metrics_path = result_dir / "metrics.csv"
    clients_path = result_dir / "client_metrics.csv"

    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)

    if not clients_path.is_file():
        raise FileNotFoundError(clients_path)

    metrics = pd.read_csv(metrics_path)
    round_col = find_col(
        metrics,
        METRIC_COLUMNS["round"],
    )

    if round_col is None:
        raise KeyError(
            f"{metrics_path}: no round column"
        )

    last_round = int(
        pd.to_numeric(
            metrics[round_col],
            errors="raise",
        ).iloc[-1]
    )

    if (
        len(metrics) < expected_rounds
        or last_round < expected_rounds - 1
    ):
        raise ValueError(
            f"incomplete {metrics_path}: "
            f"rows={len(metrics)}, "
            f"last_round={last_round}"
        )

    sizes = load_split_sizes(split_path)
    clients = normalize_clients(
        clients_path,
        sizes,
    )
    rounds = build_rounds(clients)

    comm = {
        "upload_params": metric_scalar(
            metrics,
            "upload",
        ),
        "download_params": metric_scalar(
            metrics,
            "download",
        ),
        "private_params": metric_scalar(
            metrics,
            "adapter",
        ),
    }

    return rounds, comm


def select_best(
    rounds: pd.DataFrame,
    policy: str,
) -> pd.Series:
    prefix = (
        "sw"
        if policy == "sample_weighted"
        else "mc"
    )
    selection = f"{prefix}_val_accuracy"
    best_value = rounds[selection].max()

    candidates = rounds[
        np.isclose(
            rounds[selection],
            best_value,
            atol=1e-12,
            rtol=0.0,
        )
    ].sort_values("round")

    return candidates.iloc[0]


def config_specs(
    betas: List[str],
    scopes: List[str],
    seeds: List[int],
):
    specs = []

    for scope in scopes:
        for beta in betas:
            beta_tag = beta.replace(".", "p")
            label = (
                f"SUPA scope={scope}, beta={beta}"
            )

            for seed in seeds:
                experiment = (
                    f"strictv2opt_bpn_supa_{scope}_"
                    f"beta{beta_tag}_seed{seed}"
                )
                specs.append(
                    (
                        label,
                        experiment,
                        seed,
                    )
                )

    for seed in seeds:
        specs.append(
            (
                "Reference: SUPA-v2 all, beta=0.1",
                (
                    "strictv2_bpn_fedsla_supa_v2_"
                    "center_adapt_beta01_tau05_"
                    f"seed{seed}"
                ),
                seed,
            )
        )
        specs.append(
            (
                "Reference: Global-Cheb",
                (
                    "strictv2_bpn_global_cheb_k7_"
                    f"seed{seed}"
                ),
                seed,
            )
        )

    return specs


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
                "Config": config,
                "Runs": len(subset),
                "Seeds": ",".join(
                    map(
                        str,
                        sorted(
                            subset["seed"]
                            .astype(int)
                            .tolist()
                        ),
                    )
                ),
                "Best Val Acc": fmt(
                    subset[
                        "best_val_accuracy"
                    ]
                ),
                "Worst Val Acc": fmt(
                    subset[
                        "worst_val_accuracy"
                    ]
                ),
                "Val Acc Std": fmt(
                    subset[
                        "std_val_accuracy"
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
                "Upload/round": fmt(
                    subset[
                        "upload_params"
                    ],
                    digits=0,
                ),
            }
        )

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
        default=(
            "paper_tables/"
            "strictv2_beta_scope"
        ),
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--seeds",
        default="0",
    )
    parser.add_argument(
        "--betas",
        default="0.03,0.05,0.075,0.1",
    )
    parser.add_argument(
        "--scopes",
        default="all,spectral",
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
    betas = parse_items(args.betas)
    scopes = parse_items(args.scopes)

    rows = []
    errors = []

    for (
        config,
        experiment,
        seed,
    ) in config_specs(
        betas,
        scopes,
        seeds,
    ):
        result_dir = (
            root
            / f"{experiment}_seed_{seed}"
        )
        split_path = (
            split_dir
            / f"bpn_seed{seed}.json"
        )

        try:
            rounds, comm = read_run(
                result_dir,
                split_path,
                args.rounds,
            )
        except Exception as error:
            errors.append(
                f"{config}, seed={seed}: "
                f"{type(error).__name__}: "
                f"{error}"
            )
            continue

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
                    "worst_val_accuracy": float(
                        best[
                            "worst_val_accuracy"
                        ]
                    ),
                    "worst_val_macro_f1": float(
                        best[
                            "worst_val_macro_f1"
                        ]
                    ),
                    "std_val_accuracy": float(
                        best[
                            "std_val_accuracy"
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
                    **comm,
                }
            )

    if errors and not args.allow_missing:
        raise RuntimeError(
            "Analysis failed:\n- "
            + "\n- ".join(errors)
        )

    if not rows:
        raise RuntimeError(
            "No complete runs found"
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
        summary = build_summary(
            runs,
            policy,
        )

        summary.to_csv(
            out_dir
            / f"table_{policy}.csv",
            index=False,
        )
        (
            out_dir
            / f"table_{policy}.md"
        ).write_text(
            safe_markdown(summary),
            encoding="utf-8",
        )

        print(f"\n=== {policy} ===")
        print(
            safe_markdown(summary)
        )

    if errors:
        (
            out_dir / "missing.txt"
        ).write_text(
            "\n".join(errors),
            encoding="utf-8",
        )

        print("\nSkipped missing runs:")
        for error in errors:
            print(f"- {error}")

    print(
        "\nSaved to: "
        f"{out_dir.resolve()}"
    )


if __name__ == "__main__":
    main()