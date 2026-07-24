#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


METHODS = ("local", "shared", "always", "rc", "oracle")
DISPLAY_NAMES = {
    "local": "Local",
    "shared": "Shared-Cheb",
    "always": "FedSLA-XN",
    "rc": "FedSLA-XN-RC",
    "oracle": "Full-Adapter",
}
RUN_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<scenario>webkb3|twitch6|mix6|mix10)_"
    r"(?P<method>local|shared|always|rc|oracle)_"
    r"(?P<rounds>\d+)r_seed_(?P<seed>\d+)$"
)


def discover(patterns: Sequence[str]) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    seen = set()

    for pattern in patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            if not path.is_dir() or path in seen:
                continue
            match = RUN_RE.match(path.name)
            if match is None:
                continue
            seen.add(path)
            metadata = match.groupdict()
            records.append(
                {
                    "path": path,
                    "scenario": metadata["scenario"],
                    "method": metadata["method"],
                    "rounds": int(metadata["rounds"]),
                    "seed": int(metadata["seed"]),
                }
            )

    if not records:
        raise RuntimeError("No FedSLA-XN final runs matched")
    return records


def per_round(clients: pd.DataFrame) -> pd.DataFrame:
    required = {
        "round",
        "base_val_macro_f1",
        "base_test_macro_f1",
        "val_macro_f1",
        "test_macro_f1",
        "test_macro_f1_gain",
    }
    missing = sorted(required - set(clients.columns))
    if missing:
        raise RuntimeError(f"client_metrics.csv missing {missing}")

    return (
        clients.groupby("round", as_index=False)
        .agg(
            mean_base_val_macro_f1=("base_val_macro_f1", "mean"),
            mean_base_test_macro_f1=("base_test_macro_f1", "mean"),
            mean_method_val_macro_f1=("val_macro_f1", "mean"),
            mean_method_test_macro_f1=("test_macro_f1", "mean"),
            mean_paired_test_gain=("test_macro_f1_gain", "mean"),
            worst_method_test_macro_f1=("test_macro_f1", "min"),
        )
    )


def best_round(frame: pd.DataFrame, metric: str) -> int:
    ordered = frame.copy()
    ordered["_order"] = np.arange(len(ordered))
    return int(
        ordered.sort_values(
            [metric, "_order"],
            ascending=[False, True],
        ).iloc[0]["round"]
    )


def collect(patterns: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    run_rows = []
    endpoint_client_rows = []
    paired_client_rows = []

    for record in discover(patterns):
        path = Path(record["path"])
        clients = pd.read_csv(path / "client_metrics.csv")
        rounds = per_round(clients)

        endpoint_round = best_round(rounds, "mean_method_val_macro_f1")
        base_round = best_round(rounds, "mean_base_val_macro_f1")

        endpoint_clients = clients[
            clients["round"].astype(int).eq(endpoint_round)
        ].copy()
        paired_clients = clients[
            clients["round"].astype(int).eq(base_round)
        ].copy()

        if endpoint_clients.empty or paired_clients.empty:
            raise RuntimeError(f"Selected round missing in {path}")

        method = str(record["method"])
        common = {
            "scenario": record["scenario"],
            "seed": int(record["seed"]),
            "method": method,
            "method_name": DISPLAY_NAMES[method],
            "rounds": int(record["rounds"]),
            "run_dir": str(path),
        }

        run_rows.append(
            {
                **common,
                "endpoint_selected_round": endpoint_round,
                "base_selected_round": base_round,
                "endpoint_mean_val_macro_f1": float(
                    endpoint_clients["val_macro_f1"].mean()
                ),
                "endpoint_mean_test_macro_f1": float(
                    endpoint_clients["test_macro_f1"].mean()
                ),
                "endpoint_worst_test_macro_f1": float(
                    endpoint_clients["test_macro_f1"].min()
                ),
                "paired_base_test_macro_f1": float(
                    paired_clients["base_test_macro_f1"].mean()
                ),
                "paired_method_test_macro_f1": float(
                    paired_clients["test_macro_f1"].mean()
                ),
                "paired_test_gain": float(
                    paired_clients["test_macro_f1_gain"].mean()
                ),
                "paired_positive_rate": float(
                    (paired_clients["test_macro_f1_gain"] > 0.0).mean()
                ),
            }
        )

        selections = [
            ("endpoint", endpoint_clients, endpoint_round, endpoint_client_rows),
            ("paired_base", paired_clients, base_round, paired_client_rows),
        ]
        for selection_name, frame, selected_round, target in selections:
            for _, row in frame.iterrows():
                target.append(
                    {
                        **common,
                        "selection": selection_name,
                        "selected_round": selected_round,
                        "client_id": int(row["client_id"]),
                        "dataset": str(row["dataset"]),
                        "homophily": float(row["homophily"]),
                        "heterophily": float(row["heterophily"]),
                        "label_high_frequency_ratio": float(
                            row["label_high_frequency_ratio"]
                        ),
                        "selected_rank": int(row["selected_rank"]),
                        "selected_gamma": float(row["selected_gamma"]),
                        "effective_adapter_params": int(
                            row["effective_adapter_params"]
                        ),
                        "base_test_macro_f1": float(
                            row["base_test_macro_f1"]
                        ),
                        "test_macro_f1": float(row["test_macro_f1"]),
                        "test_macro_f1_gain": float(
                            row["test_macro_f1_gain"]
                        ),
                        "paired_lcb": float(row["paired_lcb"]),
                    }
                )

    endpoint = pd.DataFrame(endpoint_client_rows)
    paired = pd.DataFrame(paired_client_rows)
    clients = pd.concat([endpoint, paired], ignore_index=True)
    return pd.DataFrame(run_rows), clients


def wide_table(clients: pd.DataFrame, selection: str) -> pd.DataFrame:
    frame = clients[clients["selection"].eq(selection)].copy()
    keys = ["scenario", "seed", "client_id", "dataset"]
    output = None

    columns = [
        "selected_round",
        "homophily",
        "selected_rank",
        "selected_gamma",
        "effective_adapter_params",
        "base_test_macro_f1",
        "test_macro_f1",
        "test_macro_f1_gain",
        "paired_lcb",
    ]

    for method in METHODS:
        item = frame[frame["method"].eq(method)][keys + columns].copy()
        if item.empty:
            continue
        item = item.rename(
            columns={
                column: f"{method}_{column}"
                for column in columns
            }
        )
        output = item if output is None else output.merge(
            item,
            on=keys,
            how="outer",
            validate="one_to_one",
        )

    if output is None:
        raise RuntimeError("No client methods available")

    for method in METHODS:
        column = f"{method}_homophily"
        if column in output.columns:
            if "homophily" not in output.columns:
                output["homophily"] = np.nan
            output["homophily"] = output["homophily"].fillna(
                output[column]
            )

    return output


def clustered_bootstrap(
    frame: pd.DataFrame,
    value_column: str,
    *,
    repetitions: int,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    datasets = sorted(frame["dataset"].dropna().unique())
    if not datasets:
        return float("nan"), float("nan")

    grouped = {
        dataset: frame[frame["dataset"].eq(dataset)]
        for dataset in datasets
    }
    values = []

    for _ in range(repetitions):
        selected = rng.choice(
            datasets,
            size=len(datasets),
            replace=True,
        )
        sample = pd.concat(
            [grouped[dataset] for dataset in selected],
            ignore_index=True,
        )
        values.append(float(sample[value_column].mean()))

    array = np.asarray(values, dtype=float)
    return (
        float(np.quantile(array, 0.025)),
        float(np.quantile(array, 0.975)),
    )


def endpoint_comparisons(
    endpoint_wide: pd.DataFrame,
    bootstrap: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    comparisons = [
        ("shared", "local", "federation"),
        ("always", "shared", "main_method"),
        ("rc", "shared", "rc_endpoint"),
        ("oracle", "shared", "full_adapter_endpoint"),
    ]
    rows = []

    for index, (left, right, name) in enumerate(comparisons):
        left_col = f"{left}_test_macro_f1"
        right_col = f"{right}_test_macro_f1"
        if left_col not in endpoint_wide or right_col not in endpoint_wide:
            continue

        frame = endpoint_wide[
            ["scenario", "seed", "client_id", "dataset", left_col, right_col]
        ].dropna().copy()
        frame["gain"] = frame[left_col] - frame[right_col]
        by_seed = frame.groupby(["scenario", "seed"])["gain"].mean()
        low, high = clustered_bootstrap(
            frame,
            "gain",
            repetitions=bootstrap,
            seed=bootstrap_seed + index * 1009,
        )

        worst_rows = []
        for _, group in frame.groupby(["scenario", "seed"]):
            worst_rows.append(
                float(group[left_col].min() - group[right_col].min())
            )

        rows.append(
            {
                "comparison": name,
                "left_method": DISPLAY_NAMES[left],
                "right_method": DISPLAY_NAMES[right],
                "observation_count": int(len(frame)),
                "mean_gain": float(frame["gain"].mean()),
                "median_gain": float(frame["gain"].median()),
                "positive_client_seed_rate": float(
                    (frame["gain"] > 0.0).mean()
                ),
                "positive_seed_count": int((by_seed > 0.0).sum()),
                "seed_count": int(len(by_seed)),
                "cluster_bootstrap_ci95_low": low,
                "cluster_bootstrap_ci95_high": high,
                "mean_worst_client_gain": float(np.mean(worst_rows)),
                "worst_client_seed_gain": float(frame["gain"].min()),
            }
        )

    return pd.DataFrame(rows)


def paired_adapter_summary(
    paired_wide: pd.DataFrame,
    bootstrap: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    rows = []

    for index, method in enumerate(("always", "rc", "oracle")):
        gain_column = f"{method}_test_macro_f1_gain"
        if gain_column not in paired_wide:
            continue

        columns = [
            "scenario",
            "seed",
            "client_id",
            "dataset",
            gain_column,
            f"{method}_selected_rank",
            f"{method}_selected_gamma",
            f"{method}_effective_adapter_params",
        ]
        frame = paired_wide[columns].dropna(
            subset=[gain_column]
        ).copy()
        frame["gain"] = frame[gain_column]
        active = (
            frame[f"{method}_selected_rank"].fillna(0).astype(float) > 0
        ) & (
            frame[f"{method}_selected_gamma"].fillna(0).astype(float) > 0
        )
        active_gains = frame.loc[active, "gain"]

        low, high = clustered_bootstrap(
            frame,
            "gain",
            repetitions=bootstrap,
            seed=bootstrap_seed + 5000 + index * 1009,
        )

        rows.append(
            {
                "method": DISPLAY_NAMES[method],
                "code_method": method,
                "observation_count": int(len(frame)),
                "mean_paired_gain": float(frame["gain"].mean()),
                "median_paired_gain": float(frame["gain"].median()),
                "positive_paired_rate": float(
                    (frame["gain"] > 0.0).mean()
                ),
                "nonnegative_paired_rate": float(
                    (frame["gain"] >= 0.0).mean()
                ),
                "activation_rate": float(active.mean()),
                "active_count": int(active.sum()),
                "active_negative_transfer_rate": float(
                    (active_gains < 0.0).mean()
                    if len(active_gains)
                    else 0.0
                ),
                "worst_paired_gain": float(frame["gain"].min()),
                "cluster_bootstrap_ci95_low": low,
                "cluster_bootstrap_ci95_high": high,
                "mean_effective_adapter_params": float(
                    frame[f"{method}_effective_adapter_params"].mean()
                ),
            }
        )

    return pd.DataFrame(rows)


def method_summary(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(
            ["scenario", "method", "method_name"],
            as_index=False,
        )
        .agg(
            seed_count=("seed", "nunique"),
            mean_endpoint_test_macro_f1=(
                "endpoint_mean_test_macro_f1",
                "mean",
            ),
            std_endpoint_test_macro_f1=(
                "endpoint_mean_test_macro_f1",
                "std",
            ),
            mean_worst_test_macro_f1=(
                "endpoint_worst_test_macro_f1",
                "mean",
            ),
            std_worst_test_macro_f1=(
                "endpoint_worst_test_macro_f1",
                "std",
            ),
            mean_endpoint_selected_round=(
                "endpoint_selected_round",
                "mean",
            ),
            mean_paired_test_gain=("paired_test_gain", "mean"),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260723)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    runs, clients = collect(args.patterns)
    endpoint_wide = wide_table(clients, "endpoint")
    paired_wide = wide_table(clients, "paired_base")

    methods = method_summary(runs)
    endpoint = endpoint_comparisons(
        endpoint_wide,
        args.bootstrap,
        args.bootstrap_seed,
    )
    adapter = paired_adapter_summary(
        paired_wide,
        args.bootstrap,
        args.bootstrap_seed,
    )

    federation = endpoint[
        endpoint["comparison"].eq("federation")
    ]
    main_method = endpoint[
        endpoint["comparison"].eq("main_method")
    ]
    always_internal = adapter[
        adapter["code_method"].eq("always")
    ]

    status = pd.DataFrame(
        [
            {
                "federation_value_pass": int(
                    len(federation)
                    and float(federation.iloc[0]["mean_gain"]) >= 0.01
                ),
                "main_endpoint_gain_pass": int(
                    len(main_method)
                    and float(main_method.iloc[0]["mean_gain"]) >= 0.01
                    and int(main_method.iloc[0]["positive_seed_count"]) >= 2
                ),
                "low_rank_internal_effect_pass": int(
                    len(always_internal)
                    and float(always_internal.iloc[0]["mean_paired_gain"]) > 0.0
                    and float(
                        always_internal.iloc[0]["positive_paired_rate"]
                    ) >= 0.70
                ),
                "worst_client_non_degrading": int(
                    len(main_method)
                    and float(
                        main_method.iloc[0]["mean_worst_client_gain"]
                    ) >= 0.0
                ),
                "recommended_paper_default": (
                    "FedSLA-XN (code method: always)"
                ),
                "full_adapter_label": (
                    "Full-Adapter ablation; not an oracle upper bound"
                ),
                "rc_label": (
                    "Safety-oriented optional variant; report activation "
                    "and negative-transfer magnitude"
                ),
            }
        ]
    )

    runs.to_csv(output / "xn_final_run_summary.csv", index=False)
    clients.to_csv(
        output / "xn_final_selected_clients_long.csv",
        index=False,
    )
    endpoint_wide.to_csv(
        output / "xn_final_endpoint_client_wide.csv",
        index=False,
    )
    paired_wide.to_csv(
        output / "xn_final_paired_client_wide.csv",
        index=False,
    )
    methods.to_csv(
        output / "xn_final_method_summary.csv",
        index=False,
    )
    endpoint.to_csv(
        output / "xn_final_endpoint_comparisons.csv",
        index=False,
    )
    adapter.to_csv(
        output / "xn_final_adapter_effects.csv",
        index=False,
    )
    status.to_csv(
        output / "xn_final_status.csv",
        index=False,
    )

    print("\n=== METHOD SUMMARY ===")
    print(methods.to_string(index=False))
    print("\n=== ENDPOINT COMPARISONS ===")
    print(endpoint.to_string(index=False))
    print("\n=== PAIRED ADAPTER EFFECTS ===")
    print(adapter.to_string(index=False))
    print("\n=== FINAL STATUS ===")
    print(status.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
