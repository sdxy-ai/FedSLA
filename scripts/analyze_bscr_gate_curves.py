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


GLOBAL_COLUMNS = {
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

CLIENT_COLUMNS = {
    "round": ["round", "current_round", "curr_round"],
    "client": ["client_id", "client", "client_idx", "cid"],
    "val_acc": [
        "val_accuracy", "accuracy_val",
        "current_val_accuracy", "val_acc",
    ],
    "val_f1": [
        "val_macro_f1", "macro_f1_val",
        "current_val_macro_f1", "val_f1",
    ],
    "val_loss": [
        "loss_val", "val_loss", "validation_loss",
    ],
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
            f"available={list(frame.columns)}"
        )
    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def load_global_curve(exp_dir: Path) -> pd.DataFrame:
    path = exp_dir / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)
    round_col = find_column(frame, GLOBAL_COLUMNS["round"])
    acc_col = find_column(frame, GLOBAL_COLUMNS["val_acc"])
    f1_col = find_column(
        frame, GLOBAL_COLUMNS["val_f1"], required=False
    )

    result = pd.DataFrame({
        "round": numeric(frame[round_col]),
        "val_acc": numeric(frame[acc_col]),
    })
    result["val_macro_f1"] = (
        numeric(frame[f1_col])
        if f1_col is not None
        else np.nan
    )
    return (
        result.dropna(subset=["round"])
        .drop_duplicates("round", keep="last")
        .sort_values("round")
        .reset_index(drop=True)
    )


def load_client_curve(exp_dir: Path) -> pd.DataFrame:
    path = exp_dir / "client_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)
    columns = {
        name: find_column(
            frame,
            candidates,
            required=name in {"round", "client", "val_acc"},
        )
        for name, candidates in CLIENT_COLUMNS.items()
    }

    work = pd.DataFrame({
        "round": numeric(frame[columns["round"]]),
        "client": numeric(frame[columns["client"]]),
        "val_acc": numeric(frame[columns["val_acc"]]),
    })
    work["val_macro_f1"] = (
        numeric(frame[columns["val_f1"]])
        if columns["val_f1"] is not None
        else np.nan
    )
    work["val_loss"] = (
        numeric(frame[columns["val_loss"]])
        if columns["val_loss"] is not None
        else np.nan
    )
    work = work.dropna(subset=["round", "client"])

    rows = []
    for round_id, group in work.groupby("round", sort=True):
        acc = group["val_acc"].dropna().to_numpy(float)
        f1 = group["val_macro_f1"].dropna().to_numpy(float)
        loss = group["val_loss"].dropna().to_numpy(float)

        rows.append({
            "round": float(round_id),
            "client_count": int(group["client"].nunique()),
            "mean_client_val_acc": (
                float(acc.mean()) if acc.size else math.nan
            ),
            "worst_client_val_acc": (
                float(acc.min()) if acc.size else math.nan
            ),
            "std_client_val_acc": (
                float(acc.std(ddof=0)) if acc.size else math.nan
            ),
            "mean_client_val_macro_f1": (
                float(f1.mean()) if f1.size else math.nan
            ),
            "worst_client_val_macro_f1": (
                float(f1.min()) if f1.size else math.nan
            ),
            "mean_client_val_loss": (
                float(loss.mean()) if loss.size else math.nan
            ),
        })

    return pd.DataFrame(rows).sort_values("round").reset_index(drop=True)


def normalized_auc(values: pd.Series) -> float:
    array = numeric(values).dropna().to_numpy(float)
    if array.size == 0:
        return math.nan
    if array.size == 1:
        return float(array[0])
    return float(np.trapz(array, dx=1.0) / (array.size - 1))


def summarize_curve(
    merged: pd.DataFrame,
    prefix: str,
    last_window: int,
) -> dict[str, float]:
    result: dict[str, float] = {}
    suffix = f"_{prefix}"

    for metric in [
        "val_acc",
        "val_macro_f1",
        "mean_client_val_acc",
        "worst_client_val_acc",
        "std_client_val_acc",
        "mean_client_val_macro_f1",
        "worst_client_val_macro_f1",
        "mean_client_val_loss",
    ]:
        column = metric + suffix
        if column not in merged:
            continue

        values = numeric(merged[column])
        finite = values.dropna()
        if finite.empty:
            continue

        result[f"{metric}_final"] = float(finite.iloc[-1])
        result[f"{metric}_best"] = (
            float(finite.min())
            if metric.endswith("loss")
            else float(finite.max())
        )
        result[f"{metric}_auc"] = normalized_auc(finite)

        tail = finite.iloc[-min(last_window, len(finite)):]
        result[f"{metric}_last_window_mean"] = float(tail.mean())
        result[f"{metric}_last_window_std"] = float(
            tail.std(ddof=0)
        )

    return result


def compare_rounds(
    merged: pd.DataFrame,
    metric: str,
    atol: float = 1e-12,
) -> dict[str, float]:
    on = numeric(merged[f"{metric}_on"])
    off = numeric(merged[f"{metric}_off"])
    valid = on.notna() & off.notna()
    delta = (off[valid] - on[valid]).to_numpy(float)

    if delta.size == 0:
        return {
            "off_better_rounds": 0.0,
            "tie_rounds": 0.0,
            "on_better_rounds": 0.0,
            "mean_delta": math.nan,
            "max_delta": math.nan,
            "min_delta": math.nan,
        }

    return {
        "off_better_rounds": float((delta > atol).sum()),
        "tie_rounds": float((np.abs(delta) <= atol).sum()),
        "on_better_rounds": float((delta < -atol).sum()),
        "mean_delta": float(delta.mean()),
        "max_delta": float(delta.max()),
        "min_delta": float(delta.min()),
    }


def format_pp(value: float) -> str:
    return "NA" if not math.isfinite(value) else f"{100*value:+.2f} pp"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare GateOn/GateOff validation trajectories. "
            "No test metrics are read."
        )
    )
    parser.add_argument("--gate-on-dir", type=Path, required=True)
    parser.add_argument("--gate-off-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--last-window", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    global_on = load_global_curve(args.gate_on_dir).rename(
        columns={
            "val_acc": "val_acc_on",
            "val_macro_f1": "val_macro_f1_on",
        }
    )
    global_off = load_global_curve(args.gate_off_dir).rename(
        columns={
            "val_acc": "val_acc_off",
            "val_macro_f1": "val_macro_f1_off",
        }
    )

    client_on = load_client_curve(args.gate_on_dir).rename(
        columns={
            c: f"{c}_on"
            for c in load_client_curve(args.gate_on_dir).columns
            if c != "round"
        }
    )
    client_off = load_client_curve(args.gate_off_dir).rename(
        columns={
            c: f"{c}_off"
            for c in load_client_curve(args.gate_off_dir).columns
            if c != "round"
        }
    )

    merged = (
        global_on.merge(global_off, on="round", how="outer")
        .merge(client_on, on="round", how="outer")
        .merge(client_off, on="round", how="outer")
        .sort_values("round")
        .reset_index(drop=True)
    )

    for metric in [
        "val_acc",
        "val_macro_f1",
        "mean_client_val_acc",
        "worst_client_val_acc",
        "std_client_val_acc",
        "mean_client_val_macro_f1",
        "worst_client_val_macro_f1",
        "mean_client_val_loss",
    ]:
        on_col = f"{metric}_on"
        off_col = f"{metric}_off"
        if on_col in merged and off_col in merged:
            merged[f"{metric}_delta_off_minus_on"] = (
                numeric(merged[off_col]) - numeric(merged[on_col])
            )

    complete_on = (
        len(global_on) == args.rounds
        and len(client_on) == args.rounds
        and int(client_on["client_count_on"].min()) == args.clients
    )
    complete_off = (
        len(global_off) == args.rounds
        and len(client_off) == args.rounds
        and int(client_off["client_count_off"].min()) == args.clients
    )

    summary = {
        "complete_gate_on": complete_on,
        "complete_gate_off": complete_off,
        "rounds_compared": int(len(merged)),
        "gate_on": summarize_curve(
            merged, "on", args.last_window
        ),
        "gate_off": summarize_curve(
            merged, "off", args.last_window
        ),
        "round_comparisons": {},
    }

    for metric in [
        "val_acc",
        "val_macro_f1",
        "worst_client_val_acc",
        "worst_client_val_macro_f1",
        "mean_client_val_loss",
    ]:
        if (
            f"{metric}_on" in merged
            and f"{metric}_off" in merged
        ):
            summary["round_comparisons"][metric] = compare_rounds(
                merged,
                metric,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(
        args.output_dir / "gate_validation_curves.csv",
        index=False,
    )
    (
        args.output_dir / "gate_curve_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("=" * 88)
    print("BSCR GateOn/GateOff — per-round validation trajectory")
    print("=" * 88)
    print(f"GateOn complete : {complete_on}")
    print(f"GateOff complete: {complete_off}")
    print(f"Rounds compared : {len(merged)}")
    print()

    for metric, comparison in summary["round_comparisons"].items():
        print(f"[{metric}]")
        print(
            "  GateOff better / tie / GateOn better: "
            f"{int(comparison['off_better_rounds'])} / "
            f"{int(comparison['tie_rounds'])} / "
            f"{int(comparison['on_better_rounds'])}"
        )
        print(
            "  Mean delta Off-On: "
            f"{format_pp(comparison['mean_delta'])}"
        )
        print(
            "  Range delta: "
            f"{format_pp(comparison['min_delta'])} to "
            f"{format_pp(comparison['max_delta'])}"
        )

        key = f"{metric}_last_window_mean"
        on_value = summary["gate_on"].get(key, math.nan)
        off_value = summary["gate_off"].get(key, math.nan)
        if math.isfinite(on_value) and math.isfinite(off_value):
            print(
                f"  Last-{args.last_window} mean Off-On: "
                f"{format_pp(off_value - on_value)}"
            )
        print()

    # Additional decision clue for discrete-accuracy plateaus.
    f1_cmp = summary["round_comparisons"].get(
        "val_macro_f1", {}
    )
    loss_cmp = summary["round_comparisons"].get(
        "mean_client_val_loss", {}
    )
    print("[INTERPRETATION]")
    if (
        f1_cmp
        and f1_cmp["off_better_rounds"]
        > f1_cmp["on_better_rounds"]
    ):
        print(
            "- GateOff wins more validation Macro-F1 rounds; "
            "this supports a softer agreement gate."
        )
    elif (
        loss_cmp
        and loss_cmp["mean_delta"] < 0
    ):
        print(
            "- Accuracy/F1 may be quantized, but GateOff has lower "
            "mean validation loss; continue toward Soft Agreement."
        )
    else:
        print(
            "- No consistent GateOff advantage is visible yet; "
            "do not increase lambda without another mechanism check."
        )

    print(f"\nSaved: {args.output_dir}")
    return 0 if complete_on and complete_off else 3


if __name__ == "__main__":
    raise SystemExit(main())