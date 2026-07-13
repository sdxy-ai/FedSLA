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


GLOBAL_CANDIDATES = {
    "round": ["current_round", "curr_round", "round", "round_idx"],
    "val_acc": [
        "current_val_accuracy", "curr_val_accuracy",
        "val_accuracy", "accuracy_val", "val_acc",
    ],
    "val_f1": [
        "current_val_macro_f1", "curr_val_macro_f1",
        "val_macro_f1", "macro_f1_val", "val_f1",
    ],
}

CLIENT_CANDIDATES = {
    "round": ["round", "current_round", "curr_round"],
    "client": ["client_id", "client", "client_idx", "cid"],
    "val_acc": ["val_accuracy", "accuracy_val", "val_acc"],
    "val_f1": ["val_macro_f1", "macro_f1_val", "val_f1"],
}


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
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
            f"Missing one of {list(candidates)}; "
            f"available columns={list(frame.columns)}"
        )
    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def auc_mean(values: pd.Series) -> float:
    array = numeric(values).dropna().to_numpy(float)
    if array.size == 0:
        return math.nan
    if array.size == 1:
        return float(array[0])
    if hasattr(np, "trapezoid"):
        area = np.trapezoid(array, dx=1.0)
    else:
        area = np.trapz(array, dx=1.0)
    return float(area / (array.size - 1))


def load_method(
    name: str,
    exp_dir: Path,
    rounds: int,
    clients: int,
    last_window: int,
) -> dict[str, float | str | bool]:
    metrics_path = exp_dir / "metrics.csv"
    client_path = exp_dir / "client_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not client_path.is_file():
        raise FileNotFoundError(client_path)

    metrics = pd.read_csv(metrics_path)
    client_metrics = pd.read_csv(client_path)

    round_col = find_column(metrics, GLOBAL_CANDIDATES["round"])
    acc_col = find_column(metrics, GLOBAL_CANDIDATES["val_acc"])
    f1_col = find_column(metrics, GLOBAL_CANDIDATES["val_f1"])

    curve = pd.DataFrame({
        "round": numeric(metrics[round_col]),
        "val_acc": numeric(metrics[acc_col]),
        "val_macro_f1": numeric(metrics[f1_col]),
    }).dropna(subset=["round", "val_acc", "val_macro_f1"])
    curve = (
        curve.drop_duplicates("round", keep="last")
        .sort_values("round")
        .reset_index(drop=True)
    )

    best_acc = float(curve["val_acc"].max())
    selected = curve[
        np.isclose(
            curve["val_acc"].to_numpy(float),
            best_acc,
            atol=1e-12,
            rtol=0.0,
        )
    ].sort_values("round").iloc[0]
    selected_round = int(selected["round"])

    best_f1_row = curve.sort_values(
        ["val_macro_f1", "round"],
        ascending=[False, True],
        kind="mergesort",
    ).iloc[0]

    c_round = find_column(
        client_metrics,
        CLIENT_CANDIDATES["round"],
    )
    c_client = find_column(
        client_metrics,
        CLIENT_CANDIDATES["client"],
    )
    c_acc = find_column(
        client_metrics,
        CLIENT_CANDIDATES["val_acc"],
    )
    c_f1 = find_column(
        client_metrics,
        CLIENT_CANDIDATES["val_f1"],
    )

    selected_clients = client_metrics[
        numeric(client_metrics[c_round]) == selected_round
    ]
    acc_values = numeric(
        selected_clients[c_acc]
    ).dropna().to_numpy(float)
    f1_values = numeric(
        selected_clients[c_f1]
    ).dropna().to_numpy(float)

    tail = curve.iloc[-min(last_window, len(curve)):]

    result: dict[str, float | str | bool] = {
        "method": name,
        "experiment_dir": str(exp_dir),
        "complete": (
            len(curve) == rounds
            and len(client_metrics) == rounds * clients
            and int(
                numeric(client_metrics[c_round]).nunique()
            ) == rounds
            and int(
                selected_clients[c_client].nunique()
            ) == clients
        ),
        "selected_round": float(selected_round),
        "selected_val_acc": float(selected["val_acc"]),
        "selected_val_macro_f1": float(
            selected["val_macro_f1"]
        ),
        "selected_worst_val_acc": float(acc_values.min()),
        "selected_worst_val_macro_f1": float(
            f1_values.min()
        ),
        "selected_val_acc_std": float(
            acc_values.std(ddof=0)
        ),
        "best_val_macro_f1": float(
            best_f1_row["val_macro_f1"]
        ),
        "best_val_macro_f1_round": float(
            best_f1_row["round"]
        ),
        "final_val_acc": float(curve.iloc[-1]["val_acc"]),
        "final_val_macro_f1": float(
            curve.iloc[-1]["val_macro_f1"]
        ),
        "val_acc_auc": auc_mean(curve["val_acc"]),
        "val_macro_f1_auc": auc_mean(
            curve["val_macro_f1"]
        ),
        "last_window_val_acc": float(
            tail["val_acc"].mean()
        ),
        "last_window_val_macro_f1": float(
            tail["val_macro_f1"].mean()
        ),
    }
    return result


def pp(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def delta_pp(value: float) -> str:
    return f"{100.0 * value:+.2f} pp"


def determine(
    results: dict[str, dict[str, float | str | bool]],
) -> tuple[str, list[str]]:
    hard = results["hard_bscr"]
    bsr = results["bsr"]
    global_cheb = results["global_cheb"]
    uniform = results["uniform_peer"]

    hard_bsr_f1 = (
        float(hard["selected_val_macro_f1"])
        - float(bsr["selected_val_macro_f1"])
    )
    hard_bsr_acc = (
        float(hard["selected_val_acc"])
        - float(bsr["selected_val_acc"])
    )
    hard_bsr_worst = (
        float(hard["selected_worst_val_macro_f1"])
        - float(bsr["selected_worst_val_macro_f1"])
    )
    hard_global_f1 = (
        float(hard["selected_val_macro_f1"])
        - float(global_cheb["selected_val_macro_f1"])
    )
    hard_uniform_f1 = (
        float(hard["selected_val_macro_f1"])
        - float(uniform["selected_val_macro_f1"])
    )
    hard_bsr_tail = (
        float(hard["last_window_val_macro_f1"])
        - float(bsr["last_window_val_macro_f1"])
    )

    reasons = [
        f"Hard-BSR selected Val Acc: {delta_pp(hard_bsr_acc)}",
        f"Hard-BSR selected Val Macro-F1: {delta_pp(hard_bsr_f1)}",
        (
            "Hard-BSR selected Worst Val Macro-F1: "
            f"{delta_pp(hard_bsr_worst)}"
        ),
        (
            "Hard-BSR last-window Val Macro-F1: "
            f"{delta_pp(hard_bsr_tail)}"
        ),
        (
            "Hard-Global-Cheb selected Val Macro-F1: "
            f"{delta_pp(hard_global_f1)}"
        ),
        (
            "Hard-UniformPeer selected Val Macro-F1: "
            f"{delta_pp(hard_uniform_f1)}"
        ),
    ]

    if (
        hard_bsr_f1 >= 0.01
        and hard_bsr_acc >= -0.005
        and hard_bsr_worst >= -0.005
        and hard_global_f1 >= -0.005
    ):
        return "PROMOTE_HARD_BSCR_TO_SEED4", reasons

    if (
        hard_bsr_f1 >= 0.005
        and hard_bsr_acc >= -0.005
        and hard_bsr_tail >= 0.0
        and hard_global_f1 >= -0.01
    ):
        return "HARD_BSCR_PROMISING_RUN_SEED4", reasons

    if hard_bsr_f1 <= -0.01 and hard_bsr_tail <= -0.005:
        return "BSCR_DOES_NOT_BEAT_OLD_BSR", reasons

    if hard_global_f1 <= -0.01:
        return "GLOBAL_CHEB_DOMINATES", reasons

    return "INCONCLUSIVE_RUN_SEED4_ONLY", reasons


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validation-only comparison of Global-Cheb, old BSR, "
            "UniformPeer and Hard BSCR."
        )
    )
    parser.add_argument("--global-dir", type=Path, required=True)
    parser.add_argument("--bsr-dir", type=Path, required=True)
    parser.add_argument("--uniform-dir", type=Path, required=True)
    parser.add_argument("--hard-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--last-window", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    inputs = {
        "global_cheb": args.global_dir,
        "bsr": args.bsr_dir,
        "uniform_peer": args.uniform_dir,
        "hard_bscr": args.hard_dir,
    }

    results = {
        name: load_method(
            name,
            path,
            args.rounds,
            args.clients,
            args.last_window,
        )
        for name, path in inputs.items()
    }

    decision, reasons = determine(results)

    frame = pd.DataFrame(results.values())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output_dir / "stage2_validation_comparison.csv",
        index=False,
    )

    report = {
        "decision": decision,
        "reasons": reasons,
        "results": results,
    }
    (
        args.output_dir / "stage2_decision.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("=" * 112)
    print(
        "Stage-2 validation comparison: "
        "Global-Cheb / BSR / UniformPeer / Hard-BSCR"
    )
    print("=" * 112)
    print(
        f"{'method':16s}"
        f"{'sel rnd':>9s}"
        f"{'sel Acc':>11s}"
        f"{'sel F1':>11s}"
        f"{'worst F1':>12s}"
        f"{'best F1':>11s}"
        f"{'last F1':>11s}"
        f"{'F1 AUC':>11s}"
    )
    print("-" * 112)

    for name in [
        "global_cheb",
        "bsr",
        "uniform_peer",
        "hard_bscr",
    ]:
        row = results[name]
        print(
            f"{name:16s}"
            f"{int(float(row['selected_round'])):>9d}"
            f"{pp(float(row['selected_val_acc'])):>11s}"
            f"{pp(float(row['selected_val_macro_f1'])):>11s}"
            f"{pp(float(row['selected_worst_val_macro_f1'])):>12s}"
            f"{pp(float(row['best_val_macro_f1'])):>11s}"
            f"{pp(float(row['last_window_val_macro_f1'])):>11s}"
            f"{pp(float(row['val_macro_f1_auc'])):>11s}"
        )

    print("-" * 112)
    for name, row in results.items():
        print(f"{name} complete: {row['complete']}")
    print()
    print(f"DECISION: {decision}")
    for reason in reasons:
        print(f"- {reason}")
    print(f"\nSaved: {args.output_dir}")

    return (
        0
        if all(bool(row["complete"]) for row in results.values())
        else 3
    )


if __name__ == "__main__":
    raise SystemExit(main())