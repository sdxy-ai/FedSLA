#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


LABELS = {
    "global": "T0 Global-Cheb",
    "single": "T1 SUPA-v2 single",
    "bsr_energy_prev": "T2 BSR-Energy",
    "bsr_hybrid_sent": "T3 BSR-Hybrid",
    "bsr_hybrid_nogate_full": "T4 BSR w/o band gate",
    "bsr_gate_sent": "T5 BSR w/o classifier co-route",
    "bsr_full": "T6 FedSLA-BSR full",
    "fedssp": "T7 FedSSP",
}

CLIENT_COLUMNS = {
    "round": ("round", "current_round"),
    "client_id": ("client_id", "client"),
    "val_accuracy": ("val_accuracy", "accuracy_val", "val_acc"),
    "test_accuracy": ("test_accuracy", "accuracy_test", "test_acc"),
    "val_macro_f1": ("val_macro_f1", "macro_f1_val"),
    "test_macro_f1": ("test_macro_f1", "macro_f1_test"),
}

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


def find_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    return next((column for column in candidates if column in df.columns), None)


def diagnostic_col(df: pd.DataFrame, name: str) -> Optional[str]:
    return find_col(
        df,
        (
            name,
            f"supa_{name}",
            f"current_{name}",
            f"current_supa_{name}",
        ),
    )


def parse_ints(text: str) -> List[int]:
    return [int(item) for item in text.replace(",", " ").split() if item]


def parse_configs(text: str) -> List[str]:
    return [item for item in text.replace(",", " ").split() if item]


def fmt(values: Iterable[float], digits: int = 4) -> str:
    series = pd.Series(list(values), dtype=float).dropna()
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
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def load_split(path: Path) -> Dict[int, Dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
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

    for name, candidates in CLIENT_COLUMNS.items():
        column = find_col(raw, candidates)
        if column is None:
            raise KeyError(f"{path}: missing {name}")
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
        lambda cid: sizes[int(cid)]["val_size"]
    )
    df["test_size"] = df["client_id"].map(
        lambda cid: sizes[int(cid)]["test_size"]
    )
    return df


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    return float(
        np.average(
            values.to_numpy(dtype=float),
            weights=weights.to_numpy(dtype=float),
        )
    )


def round_table(clients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for round_id, group in clients.groupby("round", sort=True):
        val_acc = group["val_accuracy"].to_numpy(dtype=float)
        val_f1 = group["val_macro_f1"].to_numpy(dtype=float)
        test_acc = group["test_accuracy"].to_numpy(dtype=float)
        test_f1 = group["test_macro_f1"].to_numpy(dtype=float)

        rows.append(
            {
                "round": int(round_id),
                "sw_val_accuracy": weighted_mean(
                    group["val_accuracy"], group["val_size"]
                ),
                "sw_val_macro_f1": weighted_mean(
                    group["val_macro_f1"], group["val_size"]
                ),
                "sw_test_accuracy": weighted_mean(
                    group["test_accuracy"], group["test_size"]
                ),
                "sw_test_macro_f1": weighted_mean(
                    group["test_macro_f1"], group["test_size"]
                ),
                "mc_val_accuracy": float(np.mean(val_acc)),
                "mc_val_macro_f1": float(np.mean(val_f1)),
                "mc_test_accuracy": float(np.mean(test_acc)),
                "mc_test_macro_f1": float(np.mean(test_f1)),
                "worst_val_accuracy": float(np.min(val_acc)),
                "worst_val_macro_f1": float(np.min(val_f1)),
                "std_val_accuracy": float(np.std(val_acc, ddof=0)),
                "worst_test_accuracy": float(np.min(test_acc)),
                "worst_test_macro_f1": float(np.min(test_f1)),
                "std_test_accuracy": float(np.std(test_acc, ddof=0)),
            }
        )
    return pd.DataFrame(rows)


def select_best(rounds: pd.DataFrame, mode: str) -> pd.Series:
    prefix = "sw" if mode == "sample_weighted" else "mc"
    ordered = rounds.sort_values(
        [
            f"{prefix}_val_accuracy",
            f"{prefix}_val_macro_f1",
            "round",
        ],
        ascending=[False, False, True],
    )
    return ordered.iloc[0]


def load_diagnostics(metrics_path: Path) -> Dict[str, float]:
    if not metrics_path.is_file():
        return {}

    df = pd.read_csv(metrics_path)
    active_col = find_col(
        df,
        (
            "current_supa_active",
            "supa_active",
            "current_active",
            "active",
        ),
    )
    if active_col is not None:
        active = pd.to_numeric(df[active_col], errors="coerce")
        active_df = df.loc[active > 0]
        if not active_df.empty:
            df = active_df

    output = {}
    for name in DIAGNOSTICS:
        column = diagnostic_col(df, name)
        if column is None:
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if not values.empty:
            output[name] = float(values.mean())
    return output


def nearest_route_file(
    route_dir: Path,
    target_round: int,
) -> Optional[Path]:
    pairs = []
    for path in sorted(route_dir.glob("round_*.npz")):
        try:
            round_id = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        pairs.append((round_id, path))

    if not pairs:
        return None

    return min(
        pairs,
        key=lambda item: (
            abs(item[0] - target_round),
            item[0],
        ),
    )[1]


def band_names(num_bands: int) -> List[str]:
    if num_bands == 3:
        return ["low", "mid", "high"]
    return [f"band_{index}" for index in range(num_bands)]


def route_snapshot_rows(
    *,
    path: Path,
    config: str,
    seed: int,
    selected_round: int,
):
    payload = np.load(path, allow_pickle=False)
    routes = np.asarray(payload["routes"], dtype=float)
    client_ids = np.asarray(payload["client_ids"], dtype=int)
    saved_round = int(np.asarray(payload["round"]).item())
    names = band_names(routes.shape[0])

    matrix_rows = []
    top_rows = []

    for band_index, band_name in enumerate(names):
        matrix = routes[band_index]

        for row_index, source_id in enumerate(client_ids):
            for col_index, target_id in enumerate(client_ids):
                matrix_rows.append(
                    {
                        "config": config,
                        "seed": seed,
                        "selected_round": selected_round,
                        "saved_round": saved_round,
                        "band": band_name,
                        "source_client": int(source_id),
                        "target_client": int(target_id),
                        "weight": float(matrix[row_index, col_index]),
                    }
                )

            candidates = [
                index
                for index in range(len(client_ids))
                if index != row_index
            ]
            ordered = sorted(
                candidates,
                key=lambda index: float(matrix[row_index, index]),
                reverse=True,
            )
            top1_index = ordered[0] if ordered else row_index
            top2_index = ordered[1] if len(ordered) > 1 else top1_index

            top_rows.append(
                {
                    "config": config,
                    "seed": seed,
                    "selected_round": selected_round,
                    "saved_round": saved_round,
                    "band": band_name,
                    "client_id": int(source_id),
                    "self_weight": float(matrix[row_index, row_index]),
                    "top1_neighbor": int(client_ids[top1_index]),
                    "top1_weight": float(matrix[row_index, top1_index]),
                    "top2_neighbor": int(client_ids[top2_index]),
                    "top2_weight": float(matrix[row_index, top2_index]),
                }
            )

    pair_distances = []
    for left, right in itertools.combinations(range(routes.shape[0]), 2):
        pair_distances.append(
            float(np.mean(np.abs(routes[left] - routes[right])))
        )

    top_df = pd.DataFrame(top_rows)
    consistency_values = []
    unique_counts = []

    for _, group in top_df.groupby("client_id"):
        neighbors = group["top1_neighbor"].tolist()
        pair_matches = [
            int(left == right)
            for left, right in itertools.combinations(neighbors, 2)
        ]
        if pair_matches:
            consistency_values.append(float(np.mean(pair_matches)))
        unique_counts.append(len(set(neighbors)))

    consistency = (
        float(np.mean(consistency_values))
        if consistency_values
        else np.nan
    )

    summary = {
        "config": config,
        "seed": seed,
        "selected_round": selected_round,
        "saved_round": saved_round,
        "route_file": str(path),
        "num_clients": int(len(client_ids)),
        "num_bands": int(routes.shape[0]),
        "route_pair_l1_mean": (
            float(np.mean(pair_distances))
            if pair_distances
            else 0.0
        ),
        "top1_cross_band_consistency": consistency,
        "top1_cross_band_difference_rate": (
            1.0 - consistency
            if np.isfinite(consistency)
            else np.nan
        ),
        "top1_unique_neighbors_mean": (
            float(np.mean(unique_counts))
            if unique_counts
            else np.nan
        ),
        "self_weight_mean": float(top_df["self_weight"].mean()),
        "top1_weight_mean": float(top_df["top1_weight"].mean()),
        "top1_top2_gap_mean": float(
            (
                top_df["top1_weight"]
                - top_df["top2_weight"]
            ).mean()
        ),
    }
    return summary, matrix_rows, top_rows


def aggregate_table(run_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    rows = []
    subset = run_df[run_df["mode"] == mode]

    for config, group in subset.groupby("config", sort=False):
        rows.append(
            {
                "Config": LABELS.get(config, config),
                "Runs": len(group),
                "Seeds": ",".join(
                    str(seed)
                    for seed in sorted(group["seed"].unique())
                ),
                "Best Val Acc": fmt(group["best_val_accuracy"]),
                "Best Val Macro-F1": fmt(group["best_val_macro_f1"]),
                "Test Acc @ Best-Val": fmt(group["test_accuracy"]),
                "Test Macro-F1 @ Best-Val": fmt(group["test_macro_f1"]),
                "Worst Val Acc": fmt(group["worst_val_accuracy"]),
                "Val Client Acc Std": fmt(group["std_val_accuracy"]),
                "Worst Test Acc": fmt(group["worst_test_accuracy"]),
                "Worst Test Macro-F1": fmt(
                    group["worst_test_macro_f1"]
                ),
                "Test Client Acc Std": fmt(
                    group["std_test_accuracy"]
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    parser.add_argument(
        "--split_dir",
        default="results/canonical_splits",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument(
        "--configs",
        default="global,single,bsr_full",
    )
    args = parser.parse_args()

    root = Path(args.root)
    split_dir = Path(args.split_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = parse_ints(args.seeds)
    configs = parse_configs(args.configs)
    dataset_lower = args.dataset.lower()

    run_rows = []
    diagnostic_rows = []
    route_rows = []
    matrix_rows = []
    top_rows = []

    for config in configs:
        for seed in seeds:
            exp = (
                f"topo{args.clients}_bsrv1_"
                f"{dataset_lower}_{config}_"
                f"{args.rounds}r"
            )
            result_dir = (
                root
                / f"{exp}_seed_{seed}"
            )
            clients_path = result_dir / "client_metrics.csv"
            metrics_path = result_dir / "metrics.csv"
            split_path = (
                split_dir
                / (
                    f"topo_{args.dataset}"
                    f"{args.clients}_seed{seed}.json"
                )
            )

            if not clients_path.is_file():
                print("[WARN] missing", clients_path)
                continue
            if not split_path.is_file():
                print("[WARN] missing", split_path)
                continue

            sizes = load_split(split_path)
            clients = normalize_clients(clients_path, sizes)
            rounds = round_table(clients)

            best_by_mode = {}
            for mode in ("sample_weighted", "macro_client"):
                best = select_best(rounds, mode)
                prefix = "sw" if mode == "sample_weighted" else "mc"
                best_by_mode[mode] = best

                run_rows.append(
                    {
                        "config": config,
                        "seed": seed,
                        "mode": mode,
                        "best_round": int(best["round"]),
                        "best_val_accuracy": float(
                            best[f"{prefix}_val_accuracy"]
                        ),
                        "best_val_macro_f1": float(
                            best[f"{prefix}_val_macro_f1"]
                        ),
                        "test_accuracy": float(
                            best[f"{prefix}_test_accuracy"]
                        ),
                        "test_macro_f1": float(
                            best[f"{prefix}_test_macro_f1"]
                        ),
                        "worst_val_accuracy": float(
                            best["worst_val_accuracy"]
                        ),
                        "worst_val_macro_f1": float(
                            best["worst_val_macro_f1"]
                        ),
                        "std_val_accuracy": float(
                            best["std_val_accuracy"]
                        ),
                        "worst_test_accuracy": float(
                            best["worst_test_accuracy"]
                        ),
                        "worst_test_macro_f1": float(
                            best["worst_test_macro_f1"]
                        ),
                        "std_test_accuracy": float(
                            best["std_test_accuracy"]
                        ),
                    }
                )

            diagnostic_rows.append(
                {
                    "config": config,
                    "seed": seed,
                    **load_diagnostics(metrics_path),
                }
            )

            selected_round = int(
                best_by_mode["sample_weighted"]["round"]
            )
            route_file = nearest_route_file(
                result_dir / "bsr_routes",
                selected_round,
            )
            if route_file is not None:
                summary, matrices, tops = route_snapshot_rows(
                    path=route_file,
                    config=config,
                    seed=seed,
                    selected_round=selected_round,
                )
                route_rows.append(summary)
                matrix_rows.extend(matrices)
                top_rows.extend(tops)

    run_df = pd.DataFrame(run_rows)
    if run_df.empty:
        raise RuntimeError("No valid runs found.")

    run_df.to_csv(out_dir / "run_level.csv", index=False)

    for mode in ("sample_weighted", "macro_client"):
        table = aggregate_table(run_df, mode)
        name = f"table_{mode}"
        table.to_csv(out_dir / f"{name}.csv", index=False)
        md = markdown(table)
        (out_dir / f"{name}.md").write_text(
            md + "\n",
            encoding="utf-8",
        )
        print(f"\n=== {mode} ===")
        print(md)

    diagnostic_df = pd.DataFrame(diagnostic_rows)
    diagnostic_df.to_csv(
        out_dir / "diagnostics_run_level.csv",
        index=False,
    )

    if not diagnostic_df.empty:
        table_rows = []
        for config, group in diagnostic_df.groupby(
            "config",
            sort=False,
        ):
            row = {
                "Config": LABELS.get(config, config),
                "Runs": len(group),
            }
            for name in DIAGNOSTICS:
                if name in group.columns:
                    row[name] = fmt(group[name])
            table_rows.append(row)

        diagnostic_table = pd.DataFrame(table_rows)
        diagnostic_table.to_csv(
            out_dir / "table_bsr_diagnostics.csv",
            index=False,
        )
        diagnostic_md = markdown(diagnostic_table)
        (
            out_dir / "table_bsr_diagnostics.md"
        ).write_text(
            diagnostic_md + "\n",
            encoding="utf-8",
        )
        print("\n=== BSR diagnostics ===")
        print(diagnostic_md)

    if route_rows:
        route_df = pd.DataFrame(route_rows)
        route_df.to_csv(
            out_dir / "route_summary.csv",
            index=False,
        )

        route_table_rows = []
        for config, group in route_df.groupby(
            "config",
            sort=False,
        ):
            route_table_rows.append(
                {
                    "Config": LABELS.get(config, config),
                    "Runs": len(group),
                    "Route pair L1": fmt(
                        group["route_pair_l1_mean"]
                    ),
                    "Cross-band top1 difference": fmt(
                        group[
                            "top1_cross_band_difference_rate"
                        ]
                    ),
                    "Unique top1 neighbors": fmt(
                        group["top1_unique_neighbors_mean"]
                    ),
                    "Self weight": fmt(
                        group["self_weight_mean"]
                    ),
                    "Non-self top1 weight": fmt(
                        group["top1_weight_mean"]
                    ),
                    "Top1–Top2 gap": fmt(
                        group["top1_top2_gap_mean"]
                    ),
                }
            )

        route_table = pd.DataFrame(route_table_rows)
        route_table.to_csv(
            out_dir / "table_route_summary.csv",
            index=False,
        )
        route_md = markdown(route_table)
        (
            out_dir / "table_route_summary.md"
        ).write_text(
            route_md + "\n",
            encoding="utf-8",
        )
        print("\n=== Route summary ===")
        print(route_md)

        pd.DataFrame(matrix_rows).to_csv(
            out_dir / "route_matrices_long.csv",
            index=False,
        )
        pd.DataFrame(top_rows).to_csv(
            out_dir / "route_top_neighbors.csv",
            index=False,
        )

    print(f"\nSaved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()