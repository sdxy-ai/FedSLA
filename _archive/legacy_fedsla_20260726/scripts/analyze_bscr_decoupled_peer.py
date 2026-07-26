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


def norm(x: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def col(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    a = {str(c).lower(): str(c) for c in frame.columns}
    b = {norm(c): str(c) for c in frame.columns}
    for x in candidates:
        if x.lower() in a:
            return a[x.lower()]
    for x in candidates:
        if norm(x) in b:
            return b[norm(x)]
    if required:
        raise KeyError(f"Missing {list(candidates)}")
    return None


def num(x: pd.Series) -> pd.Series:
    return pd.to_numeric(x, errors="coerce")


def auc(values: pd.Series) -> float:
    arr = num(values).dropna().to_numpy(float)
    if arr.size <= 1:
        return float(arr[0]) if arr.size else math.nan
    area = (
        np.trapezoid(arr, dx=1.0)
        if hasattr(np, "trapezoid")
        else np.trapz(arr, dx=1.0)
    )
    return float(area / (arr.size - 1))


def load(exp: Path, last: int) -> dict[str, float]:
    m = pd.read_csv(exp / "metrics.csv")
    c = pd.read_csv(exp / "client_metrics.csv")
    r = col(m, GLOBAL["round"])
    a = col(m, GLOBAL["val_acc"])
    f = col(m, GLOBAL["val_f1"])
    curve = pd.DataFrame({
        "round": num(m[r]),
        "acc": num(m[a]),
        "f1": num(m[f]),
    }).dropna().sort_values("round")

    best = float(curve["acc"].max())
    selected = curve[
        np.isclose(curve["acc"], best, atol=1e-12, rtol=0.0)
    ].iloc[0]
    sr = int(selected["round"])

    cr = col(c, CLIENT["round"])
    ca = col(c, CLIENT["val_acc"])
    cf = col(c, CLIENT["val_f1"])
    selected_clients = c[num(c[cr]) == sr]
    accs = num(selected_clients[ca]).dropna().to_numpy(float)
    f1s = num(selected_clients[cf]).dropna().to_numpy(float)
    tail = curve.iloc[-min(last, len(curve)):]

    return {
        "selected_round": float(sr),
        "val_acc": float(selected["acc"]),
        "val_macro_f1": float(selected["f1"]),
        "worst_val_acc": float(accs.min()),
        "worst_val_macro_f1": float(f1s.min()),
        "val_acc_std": float(accs.std(ddof=0)),
        "best_val_macro_f1": float(curve["f1"].max()),
        "last_val_macro_f1": float(tail["f1"].mean()),
        "val_macro_f1_auc": auc(curve["f1"]),
    }


def pct(x: float) -> str:
    return f"{100*x:.2f}%"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--global-dir", type=Path, required=True)
    p.add_argument("--hard-dir", type=Path, required=True)
    p.add_argument("--decoupled-dir", type=Path, required=True)
    p.add_argument("--last-window", type=int, default=10)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    results = {
        "global_cheb": load(args.global_dir, args.last_window),
        "hard_bscr": load(args.hard_dir, args.last_window),
        "decoupled_peer": load(
            args.decoupled_dir, args.last_window
        ),
    }

    hard = results["hard_bscr"]
    dec = results["decoupled_peer"]

    d_acc = dec["val_acc"] - hard["val_acc"]
    d_f1 = dec["val_macro_f1"] - hard["val_macro_f1"]
    d_worst = (
        dec["worst_val_macro_f1"]
        - hard["worst_val_macro_f1"]
    )
    d_tail = (
        dec["last_val_macro_f1"]
        - hard["last_val_macro_f1"]
    )

    if (
        d_acc >= -0.005
        and d_f1 >= 0.005
        and d_worst >= -0.005
    ):
        decision = "PROMOTE_DECOUPLED_PEER_TO_SEED4"
    elif (
        d_acc >= -0.005
        and d_f1 >= -0.002
        and d_tail >= 0.002
    ):
        decision = "DECOUPLED_PEER_PROMISING_RUN_SEED4"
    elif d_f1 <= -0.01 or d_worst <= -0.01:
        decision = "REJECT_DECOUPLED_PEER"
    else:
        decision = "INCONCLUSIVE_COMPARE_CLIENT_EFFECTS"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([
        {"method": name, **row}
        for name, row in results.items()
    ])
    frame.to_csv(
        args.output_dir / "decoupled_peer_comparison.csv",
        index=False,
    )
    report = {
        "decision": decision,
        "decoupled_minus_hard": {
            "val_acc": d_acc,
            "val_macro_f1": d_f1,
            "worst_val_macro_f1": d_worst,
            "last_window_val_macro_f1": d_tail,
        },
        "results": results,
    }
    (
        args.output_dir / "decoupled_peer_decision.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("=" * 88)
    print("Global-Cheb / Hard-BSCR / Decoupled-Peer BSCR")
    print("=" * 88)
    print(
        f"{'method':20s}{'Val Acc':>12s}{'Val F1':>12s}"
        f"{'Worst F1':>12s}{'Last F1':>12s}{'F1 AUC':>12s}"
    )
    print("-" * 88)
    for name in ["global_cheb", "hard_bscr", "decoupled_peer"]:
        row = results[name]
        print(
            f"{name:20s}"
            f"{pct(row['val_acc']):>12s}"
            f"{pct(row['val_macro_f1']):>12s}"
            f"{pct(row['worst_val_macro_f1']):>12s}"
            f"{pct(row['last_val_macro_f1']):>12s}"
            f"{pct(row['val_macro_f1_auc']):>12s}"
        )
    print("-" * 88)
    print(f"Decoupled-Hard Val Acc      : {100*d_acc:+.2f} pp")
    print(f"Decoupled-Hard Val Macro-F1 : {100*d_f1:+.2f} pp")
    print(f"Decoupled-Hard Worst Val F1 : {100*d_worst:+.2f} pp")
    print(f"Decoupled-Hard Last-10 F1   : {100*d_tail:+.2f} pp")
    print(f"DECISION: {decision}")
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())