#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze strict topology-skew external baselines.

Default experiments:
  results/topo5_extv1_proteins_{method}_100r_seed_{seed}

Methods:
  local fedavg fedprox gcfl_plus fedstar

Protocol:
  1. Select the earliest round with the highest aggregated validation accuracy.
  2. Report test/fairness metrics from that same round.
  3. Aggregate seeds with mean ± sample standard deviation.
  4. Validate 100 metric rows and 500 client-metric rows.
  5. Analyze GCFL+ cluster logs.

Outputs:
  validation_report.csv
  per_seed_results.csv
  aggregate_results.csv
  communication_results.csv
  gcfl_cluster_summary.csv
  paper_table.md
  analysis_report.txt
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
    "local": "Local-only",
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "gcfl_plus": "GCFL+",
    "fedstar": "FedStar",
}

MCOLS = {
    "round": [
        "round", "current_round", "curr_round",
        "communication_round", "round_idx",
    ],
    "val_acc": [
        "current_val_accuracy", "curr_val_accuracy",
        "val_accuracy", "accuracy_val", "val_acc",
    ],
    "test_acc": [
        "current_test_accuracy", "curr_test_accuracy",
        "test_accuracy", "accuracy_test", "test_acc",
    ],
    "val_f1": [
        "current_val_macro_f1", "curr_val_macro_f1",
        "val_macro_f1", "macro_f1_val",
    ],
    "test_f1": [
        "current_test_macro_f1", "curr_test_macro_f1",
        "test_macro_f1", "macro_f1_test",
    ],
    "worst_acc": [
        "current_worst_test_accuracy", "curr_worst_test_accuracy",
        "worst_test_accuracy", "worst_test_acc",
    ],
    "worst_f1": [
        "current_worst_test_macro_f1", "curr_worst_test_macro_f1",
        "worst_test_macro_f1",
    ],
    "std_acc": [
        "current_std_test_accuracy", "curr_std_test_accuracy",
        "std_test_accuracy", "client_acc_std", "test_accuracy_std",
    ],
    "std_f1": [
        "current_std_test_macro_f1", "curr_std_test_macro_f1",
        "std_test_macro_f1", "client_f1_std",
    ],
    "upload": [
        "current_upload_params", "curr_upload_params",
        "upload_params", "num_upload_params",
    ],
    "download": [
        "current_download_params", "curr_download_params",
        "download_params", "num_download_params",
    ],
    "comm": [
        "current_total_comm_params", "curr_total_comm_params",
        "total_comm_params", "communication_params",
    ],
}

CCOLS = {
    "round": [
        "round", "current_round", "curr_round",
        "communication_round", "round_idx",
    ],
    "client": [
        "client_id", "current_client_id", "client",
        "current_client", "client_idx", "cid",
    ],
    "test_acc": [
        "current_test_accuracy", "curr_test_accuracy",
        "accuracy_test", "test_accuracy", "test_acc",
    ],
    "test_f1": [
        "current_test_macro_f1", "curr_test_macro_f1",
        "macro_f1_test", "test_macro_f1",
    ],
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def col(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> Optional[str]:
    exact = {str(x).lower(): str(x) for x in df.columns}
    normalized = {norm(x): str(x) for x in df.columns}
    for name in candidates:
        if name.lower() in exact:
            return exact[name.lower()]
    for name in candidates:
        if norm(name) in normalized:
            return normalized[norm(name)]
    if required:
        raise KeyError(f"Missing columns {list(candidates)}; available={list(df.columns)}")
    return None


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def value(row: pd.Series, name: Optional[str]) -> float:
    if name is None:
        return float("nan")
    try:
        x = float(row[name])
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def locate(root: Path, dataset: str, clients: int, rounds: int,
           method: str, seed: int, prefix: Optional[str]) -> Optional[Path]:
    ds = dataset.lower()
    names = []
    if prefix:
        names += [
            f"{prefix}_{ds}_{method}_{rounds}r_seed_{seed}",
            f"{prefix}_{ds}_{method}_{rounds}r_seed{seed}",
        ]
    names += [
        # Intended directory names.
        f"topo{clients}_extv1_{ds}_{method}_{rounds}r_seed_{seed}",
        f"topo{clients}_extv1_{ds}_{method}_{rounds}r_seed{seed}",
        # Compatibility with run_exp.py appending a second seed suffix.
        f"topo{clients}_extv1_{ds}_{method}_{rounds}r_seed_{seed}_seed_{seed}",
        f"topo{clients}_extv1_{ds}_{method}_{rounds}r_seed{seed}_seed_{seed}",
    ]
    for name in names:
        p = root / name
        if (p / "metrics.csv").exists():
            return p

    matches = sorted(
        (
            p for p in root.glob(
                f"*topo*{ds}*{method}*{rounds}r*seed*{seed}*"
            )
            if p.is_dir() and (p / "metrics.csv").exists()
        ),
        key=lambda p: (
            0 if p.name.endswith(f"seed_{seed}_seed_{seed}") else 1,
            0 if p.name.endswith(f"seed_{seed}") else 1,
            len(p.name),
            p.name,
        ),
    )
    if len(matches) > 1:
        print(
            f"[WARN] Multiple matches for {method} seed {seed}; "
            f"using {matches[0].name}. Candidates: "
            + ", ".join(p.name for p in matches),
            file=sys.stderr,
        )
    return matches[0] if matches else None


def best_row(metrics: pd.DataFrame) -> tuple[pd.Series, dict[str, Optional[str]]]:
    names = {
        key: col(metrics, candidates, required=key in {"round", "val_acc", "test_acc"})
        for key, candidates in MCOLS.items()
    }
    rcol, vcol = names["round"], names["val_acc"]
    work = metrics.copy()
    work["_round"] = num(work[rcol])
    work["_val"] = num(work[vcol])
    work = work.dropna(subset=["_round", "_val"])
    if work.empty:
        raise ValueError("No valid round/validation rows")
    work = work.sort_values(["_val", "_round"], ascending=[False, True], kind="mergesort")
    return work.iloc[0], names


def client_stats(clients: pd.DataFrame, selected_round: int) -> dict[str, float]:
    rcol = col(clients, CCOLS["round"])
    ccol = col(clients, CCOLS["client"])
    acol = col(clients, CCOLS["test_acc"], required=False)
    fcol = col(clients, CCOLS["test_f1"], required=False)

    chosen = clients[num(clients[rcol]) == selected_round]
    result = {
        "client_count": float(chosen[ccol].nunique()),
        "worst_acc": float("nan"),
        "worst_f1": float("nan"),
        "std_acc": float("nan"),
        "std_f1": float("nan"),
    }
    if acol:
        x = num(chosen[acol]).dropna().to_numpy(float)
        if len(x):
            result["worst_acc"] = float(x.min())
            result["std_acc"] = float(x.std(ddof=0))
    if fcol:
        x = num(chosen[fcol]).dropna().to_numpy(float)
        if len(x):
            result["worst_f1"] = float(x.min())
            result["std_f1"] = float(x.std(ddof=0))
    return result


def gcfl_stats(exp: Path, expected_clients: int, expected_rounds: int) -> dict:
    path = exp / "gcfl_clusters.jsonl"
    base = {
        "gcfl_log_exists": path.exists(),
        "gcfl_log_rows": 0,
        "gcfl_unique_rounds": 0,
        "gcfl_ever_split": False,
        "gcfl_first_split_round": np.nan,
        "gcfl_final_num_clusters": np.nan,
        "gcfl_max_num_clusters": np.nan,
        "gcfl_final_clusters": "",
        "gcfl_partition_valid": False,
        "gcfl_complete": False,
    }
    if not path.exists():
        return base

    records = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON {path}:{i}: {e}") from e
    if not records:
        return base

    expected = list(range(expected_clients))
    valid = True
    counts = []
    first_split = None
    rounds = []
    for record in records:
        rounds.append(int(record.get("round", -1)))
        clusters = record.get("cluster_indices", [])
        counts.append(len(clusters))
        flat = [int(x) for cluster in clusters for x in cluster]
        if sorted(flat) != expected or len(flat) != len(set(flat)):
            valid = False
        if bool(record.get("split_happened")) and first_split is None:
            first_split = int(record.get("round", -1))

    base.update({
        "gcfl_log_rows": len(records),
        "gcfl_unique_rounds": len(set(rounds)),
        "gcfl_ever_split": max(counts) > 1,
        "gcfl_first_split_round": np.nan if first_split is None else first_split,
        "gcfl_final_num_clusters": counts[-1],
        "gcfl_max_num_clusters": max(counts),
        "gcfl_final_clusters": json.dumps(records[-1].get("cluster_indices", [])),
        "gcfl_partition_valid": valid,
        "gcfl_complete": len(records) == expected_rounds and len(set(rounds)) == expected_rounds,
    })
    return base


def analyze(exp: Path, method: str, seed: int, clients_n: int, rounds_n: int):
    metrics = pd.read_csv(exp / "metrics.csv")
    clients = pd.read_csv(exp / "client_metrics.csv")
    selected, names = best_row(metrics)
    selected_round = int(value(selected, names["round"]))
    cstats = client_stats(clients, selected_round)

    def choose(metric_key: str, fallback_key: str) -> float:
        x = value(selected, names[metric_key])
        return x if math.isfinite(x) else cstats[fallback_key]

    series = {}
    for key in ("upload", "download", "comm"):
        if names[key]:
            series[key] = num(metrics[names[key]]).fillna(0)

    upload = float(series["upload"].median()) if "upload" in series else np.nan
    download = float(series["download"].median()) if "download" in series else np.nan
    comm = float(series["comm"].median()) if "comm" in series else upload + download

    per_seed = {
        "method": method,
        "method_label": LABELS.get(method, method),
        "seed": seed,
        "experiment_dir": str(exp),
        "best_round": selected_round,
        "best_val_acc": value(selected, names["val_acc"]),
        "test_acc": value(selected, names["test_acc"]),
        "best_val_macro_f1": value(selected, names["val_f1"]),
        "test_macro_f1": value(selected, names["test_f1"]),
        "worst_test_acc": choose("worst_acc", "worst_acc"),
        "worst_test_macro_f1": choose("worst_f1", "worst_f1"),
        "client_acc_std": choose("std_acc", "std_acc"),
        "client_macro_f1_std": choose("std_f1", "std_f1"),
        "per_round_upload_params": upload,
        "per_round_download_params": download,
        "per_round_total_comm_params": comm,
        "total_run_upload_params": float(series["upload"].sum()) if "upload" in series else np.nan,
        "total_run_download_params": float(series["download"].sum()) if "download" in series else np.nan,
        "total_run_comm_params": float(series["comm"].sum()) if "comm" in series else comm * len(metrics),
    }

    mr = col(metrics, MCOLS["round"])
    cr = col(clients, CCOLS["round"])
    cc = col(clients, CCOLS["client"])
    key_cols = [names[x] for x in ("val_acc", "test_acc", "val_f1", "test_f1") if names[x]]
    validation = {
        "method": method,
        "method_label": LABELS.get(method, method),
        "seed": seed,
        "experiment_dir": str(exp),
        "metrics_rows": len(metrics),
        "metric_unique_rounds": int(num(metrics[mr]).nunique()),
        "client_rows": len(clients),
        "client_unique_rounds": int(num(clients[cr]).nunique()),
        "client_unique_ids": int(clients[cc].nunique()),
        "duplicate_client_round_rows": int(clients.duplicated([cr, cc]).sum()),
        "key_metric_nan_count": int(sum(num(metrics[x]).isna().sum() for x in key_cols)),
        "best_round": selected_round,
    }
    validation["pass"] = bool(
        validation["metrics_rows"] == rounds_n
        and validation["metric_unique_rounds"] == rounds_n
        and validation["client_rows"] == rounds_n * clients_n
        and validation["client_unique_rounds"] == rounds_n
        and validation["client_unique_ids"] == clients_n
        and validation["duplicate_client_round_rows"] == 0
        and validation["key_metric_nan_count"] == 0
        and 0 <= selected_round < rounds_n
        and int(cstats["client_count"]) == clients_n
    )

    cluster = {"method": method, "seed": seed, "experiment_dir": str(exp)}
    if method == "gcfl_plus":
        cluster.update(gcfl_stats(exp, clients_n, rounds_n))
    return per_seed, validation, cluster


def aggregate(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    metric_cols = [
        "best_round", "best_val_acc", "test_acc", "best_val_macro_f1",
        "test_macro_f1", "worst_test_acc", "worst_test_macro_f1",
        "client_acc_std", "client_macro_f1_std",
        "per_round_upload_params", "per_round_download_params",
        "per_round_total_comm_params", "total_run_comm_params",
    ]
    rows = []
    for method in methods:
        group = df[df.method == method]
        if group.empty:
            continue
        row = {
            "method": method,
            "method_label": LABELS.get(method, method),
            "num_seeds": group.seed.nunique(),
            "seeds": ",".join(map(str, sorted(group.seed.unique()))),
        }
        for metric in metric_cols:
            x = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = x.mean() if len(x) else np.nan
            row[f"{metric}_std"] = x.std(ddof=1) if len(x) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def pm(mean: float, std: float, percent: bool = True) -> str:
    if not math.isfinite(mean):
        return "NA"
    scale = 100 if percent else 1
    return f"{mean * scale:.2f} ± {std * scale:.2f}"


def paper_table(agg: pd.DataFrame) -> str:
    lines = [
        "| Method | Best Val Acc (%) | Test Acc (%) | Test Macro-F1 (%) | "
        "Worst Acc (%) | Worst Macro-F1 (%) | Client Acc Std (%) | Comm./Round |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in agg.iterrows():
        lines.append(
            f"| {r.method_label} | "
            f"{pm(r.best_val_acc_mean, r.best_val_acc_std)} | "
            f"{pm(r.test_acc_mean, r.test_acc_std)} | "
            f"{pm(r.test_macro_f1_mean, r.test_macro_f1_std)} | "
            f"{pm(r.worst_test_acc_mean, r.worst_test_acc_std)} | "
            f"{pm(r.worst_test_macro_f1_mean, r.worst_test_macro_f1_std)} | "
            f"{pm(r.client_acc_std_mean, r.client_acc_std_std)} | "
            f"{r.per_round_total_comm_params_mean:,.0f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-root", type=Path, default=Path("./results"))
    ap.add_argument("--dataset", default="PROTEINS")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+",
                    default=["local", "fedavg", "fedprox", "gcfl_plus", "fedstar"])
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    root = args.result_root.resolve()
    out = args.output_dir or (
        root / f"analysis_topo{args.clients}_external_{args.dataset.lower()}_{args.rounds}r"
    )
    out.mkdir(parents=True, exist_ok=True)

    per_seed_rows, validation_rows, cluster_rows = [], [], []
    missing = []

    for method in args.methods:
        for seed in args.seeds:
            exp = locate(root, args.dataset, args.clients, args.rounds,
                         method, seed, args.prefix)
            if exp is None:
                print(f"[MISSING] {method} seed={seed}")
                missing.append((method, seed))
                validation_rows.append({
                    "method": method, "method_label": LABELS.get(method, method),
                    "seed": seed, "experiment_dir": "", "metrics_rows": 0,
                    "metric_unique_rounds": 0, "client_rows": 0,
                    "client_unique_rounds": 0, "client_unique_ids": 0,
                    "duplicate_client_round_rows": 0, "key_metric_nan_count": 0,
                    "best_round": -1, "pass": False,
                })
                continue
            print(f"[ANALYZE] {exp.name}")
            p, v, c = analyze(exp, method, seed, args.clients, args.rounds)
            per_seed_rows.append(p)
            validation_rows.append(v)
            if method == "gcfl_plus":
                cluster_rows.append(c)

    per_seed = pd.DataFrame(per_seed_rows)
    validation = pd.DataFrame(validation_rows)
    clusters = pd.DataFrame(cluster_rows)
    if per_seed.empty:
        validation.to_csv(out / "validation_report.csv", index=False)
        print("[FATAL] No valid experiment found", file=sys.stderr)
        return 2

    agg = aggregate(per_seed, args.methods)
    comm_cols = [
        "method", "method_label", "seed",
        "per_round_upload_params", "per_round_download_params",
        "per_round_total_comm_params", "total_run_upload_params",
        "total_run_download_params", "total_run_comm_params",
    ]

    per_seed.to_csv(out / "per_seed_results.csv", index=False)
    validation.to_csv(out / "validation_report.csv", index=False)
    agg.to_csv(out / "aggregate_results.csv", index=False)
    per_seed[comm_cols].to_csv(out / "communication_results.csv", index=False)
    clusters.to_csv(out / "gcfl_cluster_summary.csv", index=False)

    table = paper_table(agg)
    (out / "paper_table.md").write_text(table, encoding="utf-8")

    report = [
        "STRICT TOPOLOGY-SKEW EXTERNAL BASELINE ANALYSIS",
        "=" * 70,
        "Selection: earliest round with maximum aggregated validation accuracy.",
        "Test metrics are read from that same round.",
        "",
        f"Validation passed: {int(validation['pass'].sum())}/{len(validation)} runs.",
        "",
        "Aggregate results:",
    ]
    for _, r in agg.iterrows():
        report.append(
            f"{r.method_label}: Test Acc={pm(r.test_acc_mean, r.test_acc_std)}%, "
            f"Macro-F1={pm(r.test_macro_f1_mean, r.test_macro_f1_std)}%, "
            f"Worst Acc={pm(r.worst_test_acc_mean, r.worst_test_acc_std)}%, "
            f"Comm/Round={r.per_round_total_comm_params_mean:,.0f}"
        )

    if not clusters.empty:
        report += ["", "GCFL+ clustering:"]
        for _, r in clusters.iterrows():
            if not bool(r.get("gcfl_log_exists", False)):
                report.append(
                    f"seed={int(r.seed)}: missing gcfl_clusters.jsonl"
                )
                continue
            first = (
                "none"
                if pd.isna(r.gcfl_first_split_round)
                else str(int(r.gcfl_first_split_round))
            )
            final_count = (
                "NA"
                if pd.isna(r.gcfl_final_num_clusters)
                else str(int(r.gcfl_final_num_clusters))
            )
            max_count = (
                "NA"
                if pd.isna(r.gcfl_max_num_clusters)
                else str(int(r.gcfl_max_num_clusters))
            )
            report.append(
                f"seed={int(r.seed)}: ever_split={bool(r.gcfl_ever_split)}, "
                f"first_split={first}, final_clusters={final_count}, "
                f"max_clusters={max_count}, "
                f"partition_valid={bool(r.gcfl_partition_valid)}"
            )

    report += ["", "Per-seed selected rounds:"]
    for _, r in per_seed.sort_values(["method", "seed"]).iterrows():
        report.append(
            f"{r.method_label} seed={int(r.seed)}: round={int(r.best_round)}, "
            f"val={r.best_val_acc:.4f}, test={r.test_acc:.4f}, "
            f"macro-F1={r.test_macro_f1:.4f}"
        )

    text = "\n".join(report) + "\n"
    (out / "analysis_report.txt").write_text(text, encoding="utf-8")

    print()
    print(table)
    print(text)
    print(f"[DONE] {out}")

    if args.strict and (missing or not bool(validation["pass"].all())):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())