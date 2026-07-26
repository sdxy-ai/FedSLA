#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


METRIC_COLUMNS = {
    "round": ["current_round", "curr_round", "round"],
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
        "val_f1",
    ],
}

CLIENT_COLUMNS = {
    "round": ["round", "current_round", "curr_round"],
    "client": ["client_id", "client", "client_idx", "cid"],
    "val_acc": ["val_accuracy", "accuracy_val", "val_acc"],
    "val_f1": ["val_macro_f1", "macro_f1_val", "val_f1"],
}


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(frame, candidates: Iterable[str], required=True) -> Optional[str]:
    exact = {str(c).lower(): str(c) for c in frame.columns}
    normalized = {normalize(c): str(c) for c in frame.columns}
    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    for candidate in candidates:
        key = normalize(candidate)
        if key in normalized:
            return normalized[key]
    if required:
        raise KeyError(
            f"Missing {list(candidates)}; available={list(frame.columns)}"
        )
    return None


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def route_summary(exp_dir: Path, last: int):
    files = sorted((exp_dir / "bscr_routes").glob("round_*.npz"))
    if last > 0:
        files = files[-last:]
    if not files:
        raise FileNotFoundError(exp_dir / "bscr_routes")

    rows = []
    for path in files:
        data = np.load(path, allow_pickle=False)
        item = {}
        for key in [
            "raw_agreement",
            "agreement",
            "agreement_gate",
            "band_lambdas",
            "peer_confidence",
            "stability",
            "self_retention",
            "effective_neighbors",
            "peer_gap",
        ]:
            if key in data:
                item[key] = float(np.asarray(data[key], dtype=float).mean())
        if "neighbor_mask" in data:
            item["neighbor_count"] = float(
                np.asarray(data["neighbor_mask"], dtype=float)
                .sum(axis=-1)
                .mean()
            )
        if "band_lambdas" in data and "self_retention" in data:
            lambdas = np.asarray(data["band_lambdas"], dtype=float)
            retention = np.asarray(data["self_retention"], dtype=float)
            item["effective_peer_strength"] = float(
                (lambdas * (1.0 - retention)).mean()
            )
        rows.append(item)

    keys = {key for row in rows for key in row}
    return {
        key: float(np.mean([row[key] for row in rows if key in row]))
        for key in keys
    }


def experiment(exp_dir: Path, last: int):
    metrics = pd.read_csv(exp_dir / "metrics.csv")
    clients = pd.read_csv(exp_dir / "client_metrics.csv")

    round_col = find_column(metrics, METRIC_COLUMNS["round"])
    acc_col = find_column(metrics, METRIC_COLUMNS["val_acc"])
    f1_col = find_column(metrics, METRIC_COLUMNS["val_f1"], required=False)

    work = metrics.copy()
    work["_round"] = numeric(work[round_col])
    work["_acc"] = numeric(work[acc_col])
    best = float(work["_acc"].max())
    selected = work[
        np.isclose(
            work["_acc"].to_numpy(float),
            best,
            atol=1e-12,
            rtol=0.0,
        )
    ].sort_values("_round").iloc[0]
    selected_round = int(selected["_round"])

    client_round = find_column(clients, CLIENT_COLUMNS["round"])
    client_acc = find_column(clients, CLIENT_COLUMNS["val_acc"])
    client_f1 = find_column(
        clients, CLIENT_COLUMNS["val_f1"], required=False
    )
    selected_clients = clients[
        numeric(clients[client_round]) == selected_round
    ]
    acc_values = numeric(selected_clients[client_acc]).dropna().to_numpy(float)
    f1_values = (
        numeric(selected_clients[client_f1]).dropna().to_numpy(float)
        if client_f1 is not None
        else np.asarray([], dtype=float)
    )

    result = {
        "selected_round": float(selected_round),
        "val_acc": float(selected["_acc"]),
        "val_macro_f1": (
            float(selected[f1_col]) if f1_col is not None else math.nan
        ),
        "worst_val_acc": float(acc_values.min()),
        "worst_val_macro_f1": (
            float(f1_values.min()) if f1_values.size else math.nan
        ),
        "val_client_acc_std": float(acc_values.std(ddof=0)),
    }
    result.update(route_summary(exp_dir, last))
    return result


def pct(value):
    return "NA" if not math.isfinite(value) else f"{100.0 * value:.2f}%"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validation-only hard/soft/off comparison for BSCR agreement."
        )
    )
    parser.add_argument("--hard-dir", type=Path, required=True)
    parser.add_argument("--soft-dir", type=Path, required=True)
    parser.add_argument("--off-dir", type=Path, required=True)
    parser.add_argument("--last", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    results = {
        "hard": experiment(args.hard_dir, args.last),
        "soft": experiment(args.soft_dir, args.last),
        "off": experiment(args.off_dir, args.last),
    }

    rows = []
    for mode, values in results.items():
        row = {"mode": mode}
        row.update(values)
        rows.append(row)
    frame = pd.DataFrame(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output_dir / "soft_agreement_comparison.csv",
        index=False,
    )

    print("=" * 92)
    print("BSCR Hard / Soft / Off — validation-only comparison")
    print("=" * 92)
    print(
        f"{'metric':30s}"
        f"{'hard':>18s}"
        f"{'soft':>18s}"
        f"{'off':>18s}"
    )
    print("-" * 92)

    display = [
        "val_acc",
        "val_macro_f1",
        "worst_val_acc",
        "worst_val_macro_f1",
        "band_lambdas",
        "agreement_gate",
        "effective_peer_strength",
        "self_retention",
        "neighbor_count",
        "effective_neighbors",
        "stability",
    ]
    for key in display:
        values = [float(results[m].get(key, math.nan)) for m in ["hard", "soft", "off"]]
        if key in {"neighbor_count", "effective_neighbors"}:
            formatted = [
                "NA" if not math.isfinite(v) else f"{v:.4f}"
                for v in values
            ]
        else:
            formatted = [pct(v) for v in values]
        print(
            f"{key:30s}"
            f"{formatted[0]:>18s}"
            f"{formatted[1]:>18s}"
            f"{formatted[2]:>18s}"
        )

    hard = results["hard"]
    soft = results["soft"]
    soft_acc_delta = soft["val_acc"] - hard["val_acc"]
    soft_f1_delta = soft["val_macro_f1"] - hard["val_macro_f1"]
    soft_worst_f1_delta = (
        soft["worst_val_macro_f1"] - hard["worst_val_macro_f1"]
    )

    if (
        soft_acc_delta >= -0.005
        and soft_f1_delta >= 0.005
        and soft_worst_f1_delta >= -0.005
    ):
        decision = "PROMOTE_SOFT_TO_SEED4"
    elif (
        soft_acc_delta >= -0.005
        and soft_f1_delta >= -0.002
        and soft.get("effective_peer_strength", 0.0)
        > hard.get("effective_peer_strength", 0.0) * 1.25
    ):
        decision = "SOFT_IS_PROMISING_RUN_SEED4"
    elif soft_f1_delta <= -0.01:
        decision = "REJECT_SOFT_KEEP_HARD"
    else:
        decision = "INCONCLUSIVE_COMPARE_WITH_BASELINES"

    report = {
        "decision": decision,
        "soft_minus_hard": {
            "val_acc": soft_acc_delta,
            "val_macro_f1": soft_f1_delta,
            "worst_val_macro_f1": soft_worst_f1_delta,
        },
        "results": results,
    }
    (args.output_dir / "soft_agreement_decision.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("-" * 92)
    print(f"Soft-Hard Val Acc      : {100.0 * soft_acc_delta:+.2f} pp")
    print(f"Soft-Hard Val Macro-F1 : {100.0 * soft_f1_delta:+.2f} pp")
    print(f"Soft-Hard Worst Val F1 : {100.0 * soft_worst_f1_delta:+.2f} pp")
    print(f"DECISION: {decision}")
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()