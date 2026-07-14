#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def pick(df, names):
    for name in names:
        if name in df.columns:
            return name
    raise KeyError(f"Missing columns: {names}")


def load(label: str, root: Path, last_window: int):
    metrics = pd.read_csv(root / "metrics.csv")
    clients = pd.read_csv(root / "client_metrics.csv")

    rc = pick(metrics, ["current_round", "round"])
    vf = pick(metrics, ["current_val_macro_f1", "curr_val_macro_f1"])
    va = pick(metrics, ["current_val_accuracy", "curr_val_accuracy"])
    tf = pick(metrics, ["current_test_macro_f1", "curr_test_macro_f1"])
    ta = pick(metrics, ["current_test_accuracy", "curr_test_accuracy"])
    wf = pick(
        metrics,
        ["current_worst_test_macro_f1", "worst_test_macro_f1"],
    )

    values = pd.to_numeric(metrics[vf], errors="coerce")
    best = float(values.max())
    chosen = metrics[
        np.isclose(values, best, atol=1e-12, rtol=0.0)
    ].sort_values(rc).iloc[0]
    selected_round = int(chosen[rc])

    finite = values[np.isfinite(values)].to_numpy(float)
    auc = float(np.trapz(finite) / max(len(finite) - 1, 1))

    client_round = pick(clients, ["round", "current_round"])
    client_id = pick(clients, ["client_id"])
    client_f1 = pick(clients, ["macro_f1_test", "test_macro_f1"])
    selected_clients = clients[
        pd.to_numeric(clients[client_round], errors="coerce")
        == selected_round
    ][[client_id, client_f1]].rename(
        columns={
            client_id: "client_id",
            client_f1: f"test_f1_{label}",
        }
    )

    cluster_count = math.nan
    cluster_sizes = ""
    for filename in ["gcfl_clusters.jsonl", "hytg_clusters.jsonl"]:
        path = root / filename
        if not path.is_file():
            continue
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if records:
            final = records[-1].get("cluster_indices", [])
            cluster_count = float(len(final))
            cluster_sizes = "-".join(str(len(c)) for c in final)
        break

    row = {
        "method": label,
        "result_dir": str(root),
        "round_count": int(len(metrics)),
        "selected_round": selected_round,
        "selected_val_macro_f1": float(chosen[vf]),
        "selected_val_accuracy": float(chosen[va]),
        "selected_test_macro_f1": float(chosen[tf]),
        "selected_test_accuracy": float(chosen[ta]),
        "selected_worst_test_macro_f1": float(chosen[wf]),
        "last_window_val_macro_f1": float(
            pd.to_numeric(metrics.tail(last_window)[vf], errors="coerce").mean()
        ),
        "val_macro_f1_auc": auc,
        "final_cluster_count": cluster_count,
        "final_cluster_sizes": cluster_sizes,
    }
    return row, selected_clients


def pct(x):
    return "NA" if not math.isfinite(x) else f"{100*x:.2f}%"


def pp(x):
    return "NA" if not math.isfinite(x) else f"{100*x:+.2f} pp"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gcfl-gin-dir", type=Path, required=True)
    parser.add_argument("--gcfl-cheb-dir", type=Path, required=True)
    parser.add_argument("--hytg-cheb-dir", type=Path, required=True)
    parser.add_argument("--last-window", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = {}
    client_frames = {}
    for label, path in [
        ("GCFL+-GIN", args.gcfl_gin_dir),
        ("GCFL+-Cheb", args.gcfl_cheb_dir),
        ("HyTG-Max2-Cheb", args.hytg_cheb_dir),
    ]:
        rows[label], client_frames[label] = load(
            label,
            path,
            args.last_window,
        )

    keys = [
        "selected_val_macro_f1",
        "selected_test_macro_f1",
        "selected_worst_test_macro_f1",
        "last_window_val_macro_f1",
        "val_macro_f1_auc",
    ]
    backbone = {
        key: rows["GCFL+-Cheb"][key] - rows["GCFL+-GIN"][key]
        for key in keys
    }
    algorithm = {
        key: rows["HyTG-Max2-Cheb"][key] - rows["GCFL+-Cheb"][key]
        for key in keys
    }

    paired = client_frames["GCFL+-Cheb"].merge(
        client_frames["HyTG-Max2-Cheb"],
        on="client_id",
        validate="one_to_one",
    )
    paired["delta_test_f1"] = (
        paired["test_f1_HyTG-Max2-Cheb"]
        - paired["test_f1_GCFL+-Cheb"]
    )

    if (
        algorithm["selected_val_macro_f1"] >= 0.005
        and algorithm["last_window_val_macro_f1"] >= 0.0
    ):
        decision = "HYTG_BEATS_GCFL_SAME_CHEB_BACKBONE"
    elif (
        algorithm["selected_val_macro_f1"] >= 0.0
        and algorithm["val_macro_f1_auc"] >= 0.0
    ):
        decision = "HYTG_WEAK_SAME_BACKBONE_ADVANTAGE"
    elif (
        backbone["selected_val_macro_f1"] <= -0.02
        and algorithm["selected_val_macro_f1"] >= -0.005
    ):
        decision = "BACKBONE_GAP_DOMINATES_HYTG_COMPETITIVE_ON_CHEB"
    else:
        decision = "GCFL_CLUSTERING_STRONGER_ON_SAME_CHEB_BACKBONE"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows.values()).to_csv(
        args.output_dir / "backbone_fair_comparison.csv",
        index=False,
    )
    paired.to_csv(
        args.output_dir / "cheb_algorithm_client_pairs.csv",
        index=False,
    )
    report = {
        "decision": decision,
        "selection_protocol": (
            "Earliest maximum validation Macro-F1; test metrics from same round."
        ),
        "backbone_effect_gcfl_cheb_minus_gin": backbone,
        "algorithm_effect_hytg_minus_gcfl_cheb": algorithm,
        "same_cheb_client_summary": {
            "better": int((paired["delta_test_f1"] > 1e-12).sum()),
            "tie": int((paired["delta_test_f1"].abs() <= 1e-12).sum()),
            "worse": int((paired["delta_test_f1"] < -1e-12).sum()),
            "mean_delta": float(paired["delta_test_f1"].mean()),
        },
        "results": rows,
    }
    (args.output_dir / "backbone_fair_decision.json").write_text(
        json.dumps(report, indent=2, allow_nan=True),
        encoding="utf-8",
    )

    print("=" * 124)
    print("Backbone-fair comparison (validation Macro-F1 selection)")
    print("=" * 124)
    print(
        f"{'method':22s}{'round':>8s}{'Val F1':>11s}{'Test F1':>11s}"
        f"{'Worst F1':>11s}{'Last Val F1':>13s}{'Val AUC':>11s}"
        f"{'clusters':>10s}{'sizes':>10s}"
    )
    print("-" * 124)
    for label in ["GCFL+-GIN", "GCFL+-Cheb", "HyTG-Max2-Cheb"]:
        row = rows[label]
        count = row["final_cluster_count"]
        clusters = "NA" if not math.isfinite(count) else str(int(count))
        sizes = row["final_cluster_sizes"] or "NA"
        print(
            f"{label:22s}{row['selected_round']:>8d}"
            f"{pct(row['selected_val_macro_f1']):>11s}"
            f"{pct(row['selected_test_macro_f1']):>11s}"
            f"{pct(row['selected_worst_test_macro_f1']):>11s}"
            f"{pct(row['last_window_val_macro_f1']):>13s}"
            f"{pct(row['val_macro_f1_auc']):>11s}"
            f"{clusters:>10s}{sizes:>10s}"
        )

    print("-" * 124)
    print("GCFL backbone effect (Cheb - GIN):")
    for key, value in backbone.items():
        print(f"  {key:40s}: {pp(value)}")
    print("\nSame-Cheb algorithm effect (HyTG - GCFL+):")
    for key, value in algorithm.items():
        print(f"  {key:40s}: {pp(value)}")
    summary = report["same_cheb_client_summary"]
    print(
        "\nSame-Cheb client Test F1: "
        f"{summary['better']} better / {summary['tie']} tie / "
        f"{summary['worse']} worse"
    )
    print(f"Mean client delta: {pp(summary['mean_delta'])}")
    print(f"\nDECISION: {decision}")
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
