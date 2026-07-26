#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


GLOBAL = {
    "round": ["current_round", "curr_round", "round"],
    "val_acc": [
        "current_val_accuracy", "curr_val_accuracy",
        "val_accuracy", "val_acc",
    ],
    "val_f1": [
        "current_val_macro_f1", "curr_val_macro_f1",
        "val_macro_f1", "val_f1",
    ],
}
CLIENT = {
    "round": ["round", "current_round", "curr_round"],
    "client": ["client_id", "client", "cid"],
    "val_acc": ["val_accuracy", "accuracy_val", "val_acc"],
    "val_f1": ["val_macro_f1", "macro_f1_val", "val_f1"],
}


def norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
) -> str:
    exact = {str(c).lower(): str(c) for c in frame.columns}
    compact = {norm(c): str(c) for c in frame.columns}
    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    for candidate in candidates:
        if norm(candidate) in compact:
            return compact[norm(candidate)]
    raise KeyError(
        f"Missing {list(candidates)}; "
        f"available={list(frame.columns)}"
    )


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalized_auc(series: pd.Series) -> float:
    values = numeric(series).dropna().to_numpy(float)
    if values.size <= 1:
        return float(values[0]) if values.size else math.nan
    area = (
        np.trapezoid(values, dx=1.0)
        if hasattr(np, "trapezoid")
        else np.trapz(values, dx=1.0)
    )
    return float(area / (values.size - 1))


def load(exp_dir: Path, last_window: int) -> dict[str, float]:
    metrics = pd.read_csv(exp_dir / "metrics.csv")
    clients = pd.read_csv(exp_dir / "client_metrics.csv")

    r = column(metrics, GLOBAL["round"])
    a = column(metrics, GLOBAL["val_acc"])
    f = column(metrics, GLOBAL["val_f1"])
    curve = (
        pd.DataFrame({
            "round": numeric(metrics[r]),
            "acc": numeric(metrics[a]),
            "f1": numeric(metrics[f]),
        })
        .dropna()
        .drop_duplicates("round", keep="last")
        .sort_values("round")
    )

    best_acc = float(curve["acc"].max())
    selected = curve[
        np.isclose(
            curve["acc"],
            best_acc,
            atol=1e-12,
            rtol=0.0,
        )
    ].iloc[0]
    selected_round = int(selected["round"])

    cr = column(clients, CLIENT["round"])
    ca = column(clients, CLIENT["val_acc"])
    cf = column(clients, CLIENT["val_f1"])
    selected_clients = clients[
        numeric(clients[cr]) == selected_round
    ]
    acc_values = numeric(
        selected_clients[ca]
    ).dropna().to_numpy(float)
    f1_values = numeric(
        selected_clients[cf]
    ).dropna().to_numpy(float)

    tail = curve.iloc[
        -min(last_window, len(curve)):
    ]

    return {
        "selected_round": float(selected_round),
        "val_acc": float(selected["acc"]),
        "val_macro_f1": float(selected["f1"]),
        "worst_val_acc": float(acc_values.min()),
        "worst_val_macro_f1": float(f1_values.min()),
        "val_acc_std": float(acc_values.std(ddof=0)),
        "best_val_macro_f1": float(curve["f1"].max()),
        "final_val_macro_f1": float(curve.iloc[-1]["f1"]),
        "last_window_val_acc": float(tail["acc"].mean()),
        "last_window_val_macro_f1": float(
            tail["f1"].mean()
        ),
        "val_acc_auc": normalized_auc(curve["acc"]),
        "val_macro_f1_auc": normalized_auc(curve["f1"]),
    }


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--global-dir", type=Path, required=True)
    parser.add_argument("--hard-dir", type=Path, required=True)
    parser.add_argument("--gated-dir", type=Path, required=True)
    parser.add_argument("--last-window", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    results = {
        "global_cheb": load(
            args.global_dir,
            args.last_window,
        ),
        "hard_bscr": load(
            args.hard_dir,
            args.last_window,
        ),
        "conf04_decpeer": load(
            args.gated_dir,
            args.last_window,
        ),
    }

    hard = results["hard_bscr"]
    gated = results["conf04_decpeer"]

    keys = [
        "val_acc",
        "val_macro_f1",
        "worst_val_macro_f1",
        "last_window_val_acc",
        "last_window_val_macro_f1",
        "val_acc_auc",
        "val_macro_f1_auc",
    ]
    delta = {
        key: gated[key] - hard[key]
        for key in keys
    }

    if (
        delta["val_acc"] >= -0.005
        and delta["val_macro_f1"] >= 0.005
        and delta["worst_val_macro_f1"] >= -0.005
    ):
        decision = "FREEZE_CONF04_FOR_FINAL_SEEDS"
    elif (
        delta["val_acc"] >= -0.005
        and delta["val_macro_f1"] >= -0.002
        and delta["last_window_val_macro_f1"] >= 0.002
    ):
        decision = "CONF04_PROMISING_CONFIRM_ON_SEED3"
    elif (
        delta["val_macro_f1"] <= -0.01
        or delta["worst_val_macro_f1"] <= -0.01
    ):
        decision = "REJECT_CONF04_BUILD_TRANSFER_GAIN_ORACLE"
    else:
        decision = "INCONCLUSIVE_BUILD_TRANSFER_GAIN_ORACLE"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"method": name, **row}
        for name, row in results.items()
    ]).to_csv(
        args.output_dir / "conf04_seed4_comparison.csv",
        index=False,
    )

    report = {
        "decision": decision,
        "gated_minus_hard": delta,
        "results": results,
    }
    (
        args.output_dir / "conf04_seed4_decision.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("=" * 94)
    print(
        "Seed-4 validation: "
        "Global-Cheb / Hard-BSCR / Conf>=0.4 Decoupled-Peer"
    )
    print("=" * 94)
    print(
        f"{'method':20s}"
        f"{'Val Acc':>12s}"
        f"{'Val F1':>12s}"
        f"{'Worst F1':>12s}"
        f"{'Last F1':>12s}"
        f"{'F1 AUC':>12s}"
    )
    print("-" * 94)

    for name in [
        "global_cheb",
        "hard_bscr",
        "conf04_decpeer",
    ]:
        row = results[name]
        print(
            f"{name:20s}"
            f"{pct(row['val_acc']):>12s}"
            f"{pct(row['val_macro_f1']):>12s}"
            f"{pct(row['worst_val_macro_f1']):>12s}"
            f"{pct(row['last_window_val_macro_f1']):>12s}"
            f"{pct(row['val_macro_f1_auc']):>12s}"
        )

    print("-" * 94)
    print(
        "Gated-Hard Val Acc      : "
        f"{100.0 * delta['val_acc']:+.2f} pp"
    )
    print(
        "Gated-Hard Val Macro-F1 : "
        f"{100.0 * delta['val_macro_f1']:+.2f} pp"
    )
    print(
        "Gated-Hard Worst Val F1 : "
        f"{100.0 * delta['worst_val_macro_f1']:+.2f} pp"
    )
    print(
        "Gated-Hard Last-10 F1   : "
        f"{100.0 * delta['last_window_val_macro_f1']:+.2f} pp"
    )
    print(f"DECISION: {decision}")
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())