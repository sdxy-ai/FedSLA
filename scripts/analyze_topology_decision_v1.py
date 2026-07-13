#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified analysis for the FedSLA-BSR decision path.

Selection protocol:
- choose the earliest round with maximum aggregated validation accuracy;
- read every test/fairness metric from that same round;
- never select a method or a round using test performance.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


LABELS = {
    "global_cheb": "Global-Cheb",
    "supa_v2": "SUPA-v2",
    "bsr_only": "FedSLA-BSR",
    "gcfl_plus": "GCFL+",
    "fedstar": "FedStar",
    "fedssp": "FedSSP",
}

METRIC_COLUMNS = {
    "round": [
        "current_round",
        "curr_round",
        "round",
        "communication_round",
        "round_idx",
    ],
    "val_acc": [
        "current_val_accuracy",
        "curr_val_accuracy",
        "val_accuracy",
        "accuracy_val",
        "val_acc",
    ],
    "val_f1": [
        "current_val_macro_f1",
        "curr_val_macro_f1",
        "val_macro_f1",
        "macro_f1_val",
    ],
    "test_acc": [
        "current_test_accuracy",
        "curr_test_accuracy",
        "test_accuracy",
        "accuracy_test",
        "test_acc",
    ],
    "test_f1": [
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "test_macro_f1",
        "macro_f1_test",
    ],
    "worst_acc": [
        "current_worst_test_accuracy",
        "curr_worst_test_accuracy",
        "worst_test_accuracy",
        "worst_test_acc",
    ],
    "worst_f1": [
        "current_worst_test_macro_f1",
        "curr_worst_test_macro_f1",
        "worst_test_macro_f1",
    ],
    "std_acc": [
        "current_std_test_accuracy",
        "curr_std_test_accuracy",
        "std_test_accuracy",
        "client_acc_std",
    ],
    "upload": [
        "current_upload_params",
        "curr_upload_params",
        "upload_params",
    ],
    "download": [
        "current_download_params",
        "curr_download_params",
        "download_params",
    ],
    "comm": [
        "current_total_comm_params",
        "curr_total_comm_params",
        "total_comm_params",
    ],
}

CLIENT_COLUMNS = {
    "round": ["current_round", "curr_round", "round"],
    "client": ["client_id", "client", "client_idx", "cid"],
    "test_acc": [
        "accuracy_test",
        "test_accuracy",
        "current_test_accuracy",
        "test_acc",
    ],
    "test_f1": [
        "macro_f1_test",
        "test_macro_f1",
        "current_test_macro_f1",
    ],
}


def parse_ints(values: Iterable[str]) -> list[int]:
    output: list[int] = []
    for value in values:
        for item in str(value).replace(",", " ").split():
            output.append(int(item))
    return output


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def find_column(
    df: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    exact = {str(column).lower(): str(column) for column in df.columns}
    normalized = {normalize(column): str(column) for column in df.columns}
    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    for candidate in candidates:
        if normalize(candidate) in normalized:
            return normalized[normalize(candidate)]
    if required:
        raise KeyError(
            f"Missing columns {list(candidates)}; "
            f"available={list(df.columns)}"
        )
    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def finite_value(row: pd.Series, column: Optional[str]) -> float:
    if column is None:
        return math.nan
    try:
        value = float(row[column])
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def locate_experiment(
    root: Path,
    dataset: str,
    clients: int,
    rounds: int,
    method: str,
    seed: int,
    prefix: str,
) -> Optional[Path]:
    ds = dataset.lower()
    exact = root / (
        f"topo{clients}_{prefix}_{ds}_{method}_{rounds}r_seed_{seed}"
    )
    if (exact / "metrics.csv").is_file():
        return exact

    compatibility = {
        "global_cheb": [
            f"topo{clients}_bsrv1_{ds}_global_{rounds}r_seed_{seed}",
        ],
        "supa_v2": [
            f"topo{clients}_bsrv1_{ds}_single_{rounds}r_seed_{seed}",
        ],
        "bsr_only": [
            f"topo{clients}_bsrv1_{ds}_bsr_full_{rounds}r_seed_{seed}",
            f"topo{clients}_fedsla_fullv1_{ds}_bsr_only_{rounds}r_seed_{seed}",
            f"topo{clients}_fedsla_fullv2_{ds}_bsr_only_{rounds}r_seed_{seed}",
        ],
        "gcfl_plus": [
            f"topo{clients}_extv1_{ds}_gcfl_plus_{rounds}r_seed_{seed}",
        ],
        "fedstar": [
            f"topo{clients}_extv1_{ds}_fedstar_{rounds}r_seed_{seed}",
        ],
        "fedssp": [
            f"topo{clients}_bsrv1_{ds}_fedssp_{rounds}r_seed_{seed}",
        ],
    }
    for name in compatibility.get(method, []):
        path = root / name
        if (path / "metrics.csv").is_file():
            return path

    matches = sorted(
        path
        for path in root.glob(
            f"*topo{clients}*{ds}*{method}*{rounds}r*seed*{seed}*"
        )
        if path.is_dir() and (path / "metrics.csv").is_file()
    )
    if len(matches) > 1:
        print(
            f"[WARN] Multiple matches for {method} seed={seed}; "
            f"using {matches[0].name}",
            file=sys.stderr,
        )
    return matches[0] if matches else None


def select_best(
    metrics: pd.DataFrame,
) -> tuple[pd.Series, dict[str, Optional[str]]]:
    columns = {
        name: find_column(
            metrics,
            candidates,
            required=name in {"round", "val_acc", "test_acc"},
        )
        for name, candidates in METRIC_COLUMNS.items()
    }
    work = metrics.copy()
    work["_round"] = numeric(work[columns["round"]])
    work["_val_acc"] = numeric(work[columns["val_acc"]])
    work = work.dropna(subset=["_round", "_val_acc"])
    if work.empty:
        raise ValueError("No valid validation rows")
    # Earliest round among exact maximum validation-accuracy ties.
    work = work.sort_values(
        ["_val_acc", "_round"],
        ascending=[False, True],
        kind="mergesort",
    )
    return work.iloc[0], columns


def client_statistics(
    clients: pd.DataFrame,
    selected_round: int,
) -> dict[str, float]:
    round_col = find_column(clients, CLIENT_COLUMNS["round"])
    client_col = find_column(clients, CLIENT_COLUMNS["client"])
    acc_col = find_column(
        clients,
        CLIENT_COLUMNS["test_acc"],
        required=False,
    )
    f1_col = find_column(
        clients,
        CLIENT_COLUMNS["test_f1"],
        required=False,
    )
    chosen = clients[numeric(clients[round_col]) == selected_round]
    result = {
        "client_count": float(chosen[client_col].nunique()),
        "worst_test_acc": math.nan,
        "worst_test_macro_f1": math.nan,
        "client_acc_std": math.nan,
    }
    if acc_col:
        values = numeric(chosen[acc_col]).dropna().to_numpy(float)
        if len(values):
            result["worst_test_acc"] = float(values.min())
            result["client_acc_std"] = float(values.std(ddof=0))
    if f1_col:
        values = numeric(chosen[f1_col]).dropna().to_numpy(float)
        if len(values):
            result["worst_test_macro_f1"] = float(values.min())
    return result


def gcfl_cluster_stats(
    experiment: Path,
    expected_clients: int,
    expected_rounds: int,
) -> dict:
    path = experiment / "gcfl_clusters.jsonl"
    result = {
        "gcfl_log_exists": path.exists(),
        "gcfl_ever_split": False,
        "gcfl_first_split_round": math.nan,
        "gcfl_final_num_clusters": math.nan,
        "gcfl_max_num_clusters": math.nan,
        "gcfl_log_complete": False,
    }
    if not path.exists():
        return result

    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        return result

    counts = [
        len(record.get("cluster_indices", []))
        for record in records
    ]
    split_rounds = [
        int(record.get("round", -1))
        for record in records
        if bool(record.get("split_happened"))
        or len(record.get("cluster_indices", [])) > 1
    ]
    result.update(
        {
            "gcfl_ever_split": max(counts) > 1,
            "gcfl_first_split_round": min(split_rounds)
            if split_rounds
            else math.nan,
            "gcfl_final_num_clusters": counts[-1],
            "gcfl_max_num_clusters": max(counts),
            "gcfl_log_complete": (
                len(records) == expected_rounds
                and len({int(r.get("round", -1)) for r in records})
                == expected_rounds
            ),
        }
    )
    return result


def analyze_run(
    experiment: Path,
    method: str,
    seed: int,
    expected_clients: int,
    expected_rounds: int,
) -> tuple[dict, dict, dict]:
    metrics = pd.read_csv(experiment / "metrics.csv")
    clients = pd.read_csv(experiment / "client_metrics.csv")
    selected, columns = select_best(metrics)
    selected_round = int(finite_value(selected, columns["round"]))
    client_stats = client_statistics(clients, selected_round)

    def selected_or_fallback(metric: str, fallback: str) -> float:
        value = finite_value(selected, columns[metric])
        return value if math.isfinite(value) else client_stats[fallback]

    communication = {}
    for key in ("upload", "download", "comm"):
        column = columns[key]
        if column:
            communication[key] = numeric(metrics[column]).dropna()

    upload = (
        float(communication["upload"].median())
        if "upload" in communication and not communication["upload"].empty
        else math.nan
    )
    download = (
        float(communication["download"].median())
        if "download" in communication and not communication["download"].empty
        else math.nan
    )
    comm = (
        float(communication["comm"].median())
        if "comm" in communication and not communication["comm"].empty
        else (
            upload + download
            if math.isfinite(upload) and math.isfinite(download)
            else math.nan
        )
    )

    per_seed = {
        "method": method,
        "method_label": LABELS.get(method, method),
        "seed": seed,
        "experiment_dir": str(experiment),
        "best_round": selected_round,
        "best_val_acc": finite_value(selected, columns["val_acc"]),
        "best_val_macro_f1": finite_value(selected, columns["val_f1"]),
        "test_acc": finite_value(selected, columns["test_acc"]),
        "test_macro_f1": finite_value(selected, columns["test_f1"]),
        "worst_test_acc": selected_or_fallback(
            "worst_acc",
            "worst_test_acc",
        ),
        "worst_test_macro_f1": selected_or_fallback(
            "worst_f1",
            "worst_test_macro_f1",
        ),
        "client_acc_std": selected_or_fallback(
            "std_acc",
            "client_acc_std",
        ),
        "per_round_upload_params": upload,
        "per_round_download_params": download,
        "per_round_total_comm_params": comm,
    }

    metric_round_col = columns["round"]
    client_round_col = find_column(clients, CLIENT_COLUMNS["round"])
    client_id_col = find_column(clients, CLIENT_COLUMNS["client"])
    key_columns = [
        columns[name]
        for name in ("val_acc", "test_acc", "val_f1", "test_f1")
        if columns[name]
    ]
    validation = {
        "method": method,
        "method_label": LABELS.get(method, method),
        "seed": seed,
        "experiment_dir": str(experiment),
        "metrics_rows": len(metrics),
        "metric_unique_rounds": int(
            numeric(metrics[metric_round_col]).nunique()
        ),
        "client_rows": len(clients),
        "client_unique_rounds": int(
            numeric(clients[client_round_col]).nunique()
        ),
        "client_unique_ids": int(clients[client_id_col].nunique()),
        "duplicate_client_round_rows": int(
            clients.duplicated([client_round_col, client_id_col]).sum()
        ),
        "key_metric_nan_count": int(
            sum(numeric(metrics[column]).isna().sum() for column in key_columns)
        ),
        "best_round": selected_round,
    }
    validation["pass"] = bool(
        validation["metrics_rows"] == expected_rounds
        and validation["metric_unique_rounds"] == expected_rounds
        and validation["client_rows"] == expected_rounds * expected_clients
        and validation["client_unique_rounds"] == expected_rounds
        and validation["client_unique_ids"] == expected_clients
        and validation["duplicate_client_round_rows"] == 0
        and validation["key_metric_nan_count"] == 0
        and 0 <= selected_round < expected_rounds
        and int(client_stats["client_count"]) == expected_clients
    )

    cluster = {"method": method, "seed": seed}
    if method == "gcfl_plus":
        cluster.update(
            gcfl_cluster_stats(
                experiment,
                expected_clients,
                expected_rounds,
            )
        )
    return per_seed, validation, cluster


def aggregate(per_seed: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    metrics = [
        "best_round",
        "best_val_acc",
        "best_val_macro_f1",
        "test_acc",
        "test_macro_f1",
        "worst_test_acc",
        "worst_test_macro_f1",
        "client_acc_std",
        "per_round_upload_params",
        "per_round_download_params",
        "per_round_total_comm_params",
    ]
    rows = []
    for method in methods:
        group = per_seed[per_seed["method"] == method]
        if group.empty:
            continue
        row = {
            "method": method,
            "method_label": LABELS.get(method, method),
            "num_seeds": int(group["seed"].nunique()),
            "seeds": ",".join(
                map(str, sorted(group["seed"].unique()))
            ),
        }
        for metric in metrics:
            values = numeric(group[metric]).dropna()
            row[f"{metric}_mean"] = (
                float(values.mean()) if len(values) else math.nan
            )
            row[f"{metric}_std"] = (
                float(values.std(ddof=1))
                if len(values) > 1
                else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def format_pm(mean: float, std: float, percentage: bool = True) -> str:
    if not math.isfinite(mean):
        return "NA"
    scale = 100.0 if percentage else 1.0
    return f"{mean * scale:.2f} ± {std * scale:.2f}"


def paper_table(aggregated: pd.DataFrame) -> str:
    lines = [
        "| Method | Best Val Acc | Val Macro-F1 | Test Acc | "
        "Test Macro-F1 | Worst Acc | Worst Macro-F1 | "
        "Client Acc Std | Comm./Round |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in aggregated.iterrows():
        lines.append(
            f"| {row.method_label} | "
            f"{format_pm(row.best_val_acc_mean, row.best_val_acc_std)} | "
            f"{format_pm(row.best_val_macro_f1_mean, row.best_val_macro_f1_std)} | "
            f"{format_pm(row.test_acc_mean, row.test_acc_std)} | "
            f"{format_pm(row.test_macro_f1_mean, row.test_macro_f1_std)} | "
            f"{format_pm(row.worst_test_acc_mean, row.worst_test_acc_std)} | "
            f"{format_pm(row.worst_test_macro_f1_mean, row.worst_test_macro_f1_std)} | "
            f"{format_pm(row.client_acc_std_mean, row.client_acc_std_std)} | "
            f"{row.per_round_total_comm_params_mean:,.0f} |"
        )
    return "\n".join(lines) + "\n"


def comparison_table(aggregated: pd.DataFrame) -> pd.DataFrame:
    if "bsr_only" not in set(aggregated["method"]):
        return pd.DataFrame()
    bsr = aggregated[aggregated["method"] == "bsr_only"].iloc[0]
    rows = []
    for baseline in (
        "global_cheb",
        "supa_v2",
        "gcfl_plus",
        "fedstar",
        "fedssp",
    ):
        match = aggregated[aggregated["method"] == baseline]
        if match.empty:
            continue
        other = match.iloc[0]
        rows.append(
            {
                "baseline": baseline,
                "baseline_label": LABELS.get(baseline, baseline),
                "delta_test_acc_pp": 100.0
                * (bsr.test_acc_mean - other.test_acc_mean),
                "delta_test_macro_f1_pp": 100.0
                * (
                    bsr.test_macro_f1_mean
                    - other.test_macro_f1_mean
                ),
                "delta_worst_acc_pp": 100.0
                * (
                    bsr.worst_test_acc_mean
                    - other.worst_test_acc_mean
                ),
                "delta_worst_macro_f1_pp": 100.0
                * (
                    bsr.worst_test_macro_f1_mean
                    - other.worst_test_macro_f1_mean
                ),
                "delta_client_acc_std_pp": 100.0
                * (
                    bsr.client_acc_std_mean
                    - other.client_acc_std_mean
                ),
                "delta_comm_per_round": (
                    bsr.per_round_total_comm_params_mean
                    - other.per_round_total_comm_params_mean
                ),
            }
        )
    return pd.DataFrame(rows)


def decision_text(
    aggregated: pd.DataFrame,
    dataset: str,
    clients: int,
) -> str:
    indexed = {
        row.method: row
        for _, row in aggregated.iterrows()
    }
    lines = [
        "FED-SLA BSR DECISION REPORT",
        "=" * 72,
        f"Scenario: {dataset}, {clients} clients, topology-skew",
        "Selection: earliest maximum validation-accuracy round only.",
        "The automatic A/B/C label is descriptive and is not a "
        "statistical-significance claim.",
        "",
    ]

    required = {"bsr_only", "gcfl_plus", "fedstar"}
    if not required.issubset(indexed):
        lines.append(
            "Decision: INCONCLUSIVE — BSR, GCFL+, and FedStar are "
            "all required."
        )
        return "\n".join(lines) + "\n"

    bsr = indexed["bsr_only"]
    gcfl = indexed["gcfl_plus"]
    star = indexed["fedstar"]

    bsr_vs_gcfl_acc = 100.0 * (
        bsr.test_acc_mean - gcfl.test_acc_mean
    )
    bsr_vs_gcfl_f1 = 100.0 * (
        bsr.test_macro_f1_mean - gcfl.test_macro_f1_mean
    )
    bsr_vs_star_acc = 100.0 * (
        bsr.test_acc_mean - star.test_acc_mean
    )
    bsr_vs_star_f1 = 100.0 * (
        bsr.test_macro_f1_mean - star.test_macro_f1_mean
    )
    average_star_gap = (bsr_vs_star_acc + bsr_vs_star_f1) / 2.0

    lines.extend(
        [
            f"BSR − GCFL+: Acc {bsr_vs_gcfl_acc:+.2f} pp, "
            f"Macro-F1 {bsr_vs_gcfl_f1:+.2f} pp.",
            f"BSR − FedStar: Acc {bsr_vs_star_acc:+.2f} pp, "
            f"Macro-F1 {bsr_vs_star_f1:+.2f} pp.",
            "",
        ]
    )

    if (
        bsr_vs_gcfl_acc >= 0.0
        and bsr_vs_gcfl_f1 >= 0.0
        and bsr_vs_star_acc >= 0.0
        and bsr_vs_star_f1 >= 0.0
    ):
        lines.extend(
            [
                "Decision A",
                "BSR leads both GCFL+ and FedStar on mean Test Acc "
                "and Test Macro-F1 in this scenario.",
                "Keep BSR-only as the primary method and position it "
                "for strong topology heterogeneity/more-client settings.",
            ]
        )
    elif average_star_gap >= -1.5:
        lines.extend(
            [
                "Decision B",
                "BSR remains below GCFL+ but is close to FedStar "
                "(average Acc/F1 gap within 1.5 percentage points).",
                "The next method change should be a route-aware spectral "
                "Adapter coupled to BSR confidence, not another free "
                "Safe-Adapter grid search.",
            ]
        )
    else:
        lines.extend(
            [
                "Decision C",
                "BSR is materially below FedStar on the combined mean "
                "Acc/F1 comparison.",
                "Server-side routing alone is insufficient across the "
                "tested scenarios; revise the method architecture rather "
                "than adding more ablations.",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=Path("./results"))
    parser.add_argument("--dataset", default="NCI1")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "global_cheb",
            "bsr_only",
            "gcfl_plus",
            "fedstar",
            "fedssp",
        ],
    )
    parser.add_argument("--prefix", default="decisionv1")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    seeds = parse_ints(args.seeds)
    root = args.result_root.resolve()
    out = args.output_dir or (
        root
        / (
            f"analysis_topo{args.clients}_{args.prefix}_"
            f"{args.dataset.lower()}_{args.rounds}r"
        )
    )
    out.mkdir(parents=True, exist_ok=True)

    per_seed_rows = []
    validation_rows = []
    cluster_rows = []
    missing = []

    for method in args.methods:
        for seed in seeds:
            experiment = locate_experiment(
                root,
                args.dataset,
                args.clients,
                args.rounds,
                method,
                seed,
                args.prefix,
            )
            if experiment is None:
                print(f"[MISSING] {method} seed={seed}")
                missing.append((method, seed))
                validation_rows.append(
                    {
                        "method": method,
                        "method_label": LABELS.get(method, method),
                        "seed": seed,
                        "experiment_dir": "",
                        "metrics_rows": 0,
                        "metric_unique_rounds": 0,
                        "client_rows": 0,
                        "client_unique_rounds": 0,
                        "client_unique_ids": 0,
                        "duplicate_client_round_rows": 0,
                        "key_metric_nan_count": 0,
                        "best_round": -1,
                        "pass": False,
                    }
                )
                continue

            print(f"[ANALYZE] {experiment.name}")
            per_seed, validation, cluster = analyze_run(
                experiment,
                method,
                seed,
                args.clients,
                args.rounds,
            )
            per_seed_rows.append(per_seed)
            validation_rows.append(validation)
            if method == "gcfl_plus":
                cluster_rows.append(cluster)

    per_seed = pd.DataFrame(per_seed_rows)
    validation = pd.DataFrame(validation_rows)
    clusters = pd.DataFrame(cluster_rows)

    validation.to_csv(out / "validation_report.csv", index=False)
    if per_seed.empty:
        print("[FATAL] No valid experiment found", file=sys.stderr)
        return 2

    aggregated = aggregate(per_seed, args.methods)
    comparisons = comparison_table(aggregated)

    per_seed.to_csv(out / "per_seed_results.csv", index=False)
    aggregated.to_csv(out / "aggregate_results.csv", index=False)
    comparisons.to_csv(out / "bsr_baseline_deltas.csv", index=False)
    clusters.to_csv(out / "gcfl_cluster_summary.csv", index=False)

    table = paper_table(aggregated)
    (out / "paper_table.md").write_text(table, encoding="utf-8")

    decision = decision_text(
        aggregated,
        args.dataset,
        args.clients,
    )
    (out / "decision_report.txt").write_text(
        decision,
        encoding="utf-8",
    )

    print()
    print(table)
    if not comparisons.empty:
        print(comparisons.to_string(index=False))
        print()
    print(decision)
    print(f"[DONE] {out}")

    if args.strict and (
        missing
        or validation.empty
        or not bool(validation["pass"].all())
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())