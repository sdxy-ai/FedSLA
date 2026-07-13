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
    "round": ["current_round", "curr_round", "round", "round_idx"],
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
    "worst_val_acc": [
        "current_worst_val_accuracy",
        "curr_worst_val_accuracy",
        "worst_val_accuracy",
        "worst_val_acc",
    ],
    "worst_val_f1": [
        "current_worst_val_macro_f1",
        "curr_worst_val_macro_f1",
        "worst_val_macro_f1",
        "worst_val_f1",
    ],
    "std_val_acc": [
        "current_std_val_accuracy",
        "curr_std_val_accuracy",
        "std_val_accuracy",
        "val_client_acc_std",
    ],
}

CLIENT_COLUMNS = {
    "round": ["round", "current_round", "curr_round"],
    "client": ["client_id", "client", "client_idx", "cid"],
    "val_acc": [
        "val_accuracy",
        "accuracy_val",
        "current_val_accuracy",
        "val_acc",
    ],
    "val_f1": [
        "val_macro_f1",
        "macro_f1_val",
        "current_val_macro_f1",
        "val_f1",
    ],
}


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    exact = {str(column).lower(): str(column) for column in frame.columns}
    normalized = {normalize(column): str(column) for column in frame.columns}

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


def finite_from_row(
    row: pd.Series,
    column: Optional[str],
) -> float:
    if column is None:
        return math.nan
    value = pd.to_numeric(
        pd.Series([row[column]]),
        errors="coerce",
    ).iloc[0]
    if pd.isna(value):
        return math.nan
    value = float(value)
    return value if math.isfinite(value) else math.nan


def select_earliest_best_val(
    metrics: pd.DataFrame,
) -> tuple[pd.Series, dict[str, Optional[str]]]:
    columns = {
        name: find_column(
            metrics,
            candidates,
            required=name in {"round", "val_acc"},
        )
        for name, candidates in METRIC_COLUMNS.items()
    }
    work = metrics.copy()
    work["_round"] = numeric(work[columns["round"]])
    work["_val_acc"] = numeric(work[columns["val_acc"]])
    work = work.dropna(subset=["_round", "_val_acc"])
    if work.empty:
        raise ValueError("No valid validation rows in metrics.csv")

    max_val = float(work["_val_acc"].max())
    tied = work[
        np.isclose(
            work["_val_acc"].to_numpy(float),
            max_val,
            rtol=0.0,
            atol=1e-12,
        )
    ].sort_values("_round", kind="mergesort")
    return tied.iloc[0], columns


def client_stats(
    frame: pd.DataFrame,
    selected_round: int,
) -> dict[str, float]:
    round_col = find_column(frame, CLIENT_COLUMNS["round"])
    client_col = find_column(frame, CLIENT_COLUMNS["client"])
    val_acc_col = find_column(
        frame,
        CLIENT_COLUMNS["val_acc"],
        required=False,
    )
    val_f1_col = find_column(
        frame,
        CLIENT_COLUMNS["val_f1"],
        required=False,
    )

    selected = frame[
        numeric(frame[round_col]) == selected_round
    ].copy()

    result = {
        "num_clients": float(selected[client_col].nunique()),
        "worst_val_acc": math.nan,
        "worst_val_macro_f1": math.nan,
        "val_client_acc_std": math.nan,
    }

    if val_acc_col is not None:
        values = numeric(selected[val_acc_col]).dropna().to_numpy(float)
        if values.size:
            result["worst_val_acc"] = float(values.min())
            result["val_client_acc_std"] = float(
                values.std(ddof=0)
            )

    if val_f1_col is not None:
        values = numeric(selected[val_f1_col]).dropna().to_numpy(float)
        if values.size:
            result["worst_val_macro_f1"] = float(values.min())

    return result


def route_summary(
    experiment_dir: Path,
    last_n: int,
) -> dict[str, float]:
    files = sorted(
        (experiment_dir / "bscr_routes").glob("round_*.npz")
    )
    if not files:
        raise FileNotFoundError(
            f"No BSCR snapshots in {experiment_dir / 'bscr_routes'}"
        )
    if last_n > 0:
        files = files[-last_n:]

    values: dict[str, list[float]] = {
        "agreement": [],
        "band_lambdas": [],
        "peer_confidence": [],
        "stability": [],
        "self_retention": [],
        "effective_neighbors": [],
        "neighbor_count": [],
        "peer_normalized_entropy": [],
        "peer_gap": [],
        "effective_peer_strength": [],
        "effective_self_strength": [],
    }

    for path in files:
        data = np.load(path, allow_pickle=False)

        agreement = np.asarray(
            data["agreement"],
            dtype=np.float64,
        )
        lambdas = np.asarray(
            data["band_lambdas"],
            dtype=np.float64,
        )
        retention = np.asarray(
            data["self_retention"],
            dtype=np.float64,
        )

        values["agreement"].append(float(agreement.mean()))
        values["band_lambdas"].append(float(lambdas.mean()))
        values["self_retention"].append(float(retention.mean()))
        values["effective_peer_strength"].append(
            float((lambdas * (1.0 - retention)).mean())
        )
        values["effective_self_strength"].append(
            float((lambdas * retention).mean())
        )

        for key in [
            "peer_confidence",
            "stability",
            "effective_neighbors",
            "peer_gap",
        ]:
            if key in data:
                values[key].append(
                    float(
                        np.asarray(
                            data[key],
                            dtype=np.float64,
                        ).mean()
                    )
                )

        if "neighbor_mask" in data:
            mask = np.asarray(
                data["neighbor_mask"],
                dtype=np.float64,
            )
            values["neighbor_count"].append(
                float(mask.sum(axis=-1).mean())
            )

        if "peer_routes" in data:
            peer = np.asarray(
                data["peer_routes"],
                dtype=np.float64,
            )
            entropy = -(
                peer * np.log(peer + 1e-12)
            ).sum(axis=-1)
            count = (peer > 0).sum(axis=-1)
            normalized_entropy = np.where(
                count > 1,
                entropy
                / (
                    np.log(np.maximum(count, 1))
                    + 1e-12
                ),
                0.0,
            )
            values["peer_normalized_entropy"].append(
                float(normalized_entropy.mean())
            )

    summary = {
        "route_snapshots": float(len(files)),
    }
    for key, items in values.items():
        summary[key] = (
            float(np.mean(items))
            if items
            else math.nan
        )
    return summary


def experiment_summary(
    experiment_dir: Path,
    rounds: int,
    clients: int,
    last_n: int,
) -> dict[str, float | str | bool]:
    metrics_path = experiment_dir / "metrics.csv"
    clients_path = experiment_dir / "client_metrics.csv"

    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not clients_path.is_file():
        raise FileNotFoundError(clients_path)

    metrics = pd.read_csv(metrics_path)
    client_metrics = pd.read_csv(clients_path)

    selected, columns = select_earliest_best_val(metrics)
    selected_round = int(
        finite_from_row(selected, columns["round"])
    )
    local = client_stats(client_metrics, selected_round)

    def metric_or_local(
        metric_name: str,
        local_name: str,
    ) -> float:
        value = finite_from_row(
            selected,
            columns[metric_name],
        )
        if math.isfinite(value):
            return value
        return float(local[local_name])

    route = route_summary(experiment_dir, last_n)

    client_round_col = find_column(
        client_metrics,
        CLIENT_COLUMNS["round"],
    )
    complete = (
        len(metrics) == rounds
        and numeric(
            metrics[columns["round"]]
        ).nunique() == rounds
        and len(client_metrics) == rounds * clients
        and numeric(
            client_metrics[client_round_col]
        ).nunique() == rounds
        and int(local["num_clients"]) == clients
    )

    result: dict[str, float | str | bool] = {
        "experiment_dir": str(experiment_dir),
        "complete": complete,
        "metrics_rows": float(len(metrics)),
        "client_metric_rows": float(len(client_metrics)),
        "selected_round": float(selected_round),
        "val_acc": finite_from_row(
            selected,
            columns["val_acc"],
        ),
        "val_macro_f1": finite_from_row(
            selected,
            columns["val_f1"],
        ),
        "worst_val_acc": metric_or_local(
            "worst_val_acc",
            "worst_val_acc",
        ),
        "worst_val_macro_f1": metric_or_local(
            "worst_val_f1",
            "worst_val_macro_f1",
        ),
        "val_client_acc_std": metric_or_local(
            "std_val_acc",
            "val_client_acc_std",
        ),
    }
    result.update(route)
    return result


def pp(value: float) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{100.0 * value:.2f}%"


def delta_pp(value: float) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{100.0 * value:+.2f} pp"


def decide(
    gate_on: dict[str, float | str | bool],
    gate_off: dict[str, float | str | bool],
) -> tuple[str, list[str]]:
    acc_delta = float(gate_off["val_acc"]) - float(gate_on["val_acc"])
    f1_delta = (
        float(gate_off["val_macro_f1"])
        - float(gate_on["val_macro_f1"])
    )
    worst_f1_delta = (
        float(gate_off["worst_val_macro_f1"])
        - float(gate_on["worst_val_macro_f1"])
    )
    lambda_ratio = (
        float(gate_off["band_lambdas"])
        / max(float(gate_on["band_lambdas"]), 1e-12)
    )

    reasons = [
        f"GateOff vs GateOn Val Acc: {delta_pp(acc_delta)}",
        f"GateOff vs GateOn Val Macro-F1: {delta_pp(f1_delta)}",
        (
            "GateOff vs GateOn Worst Val Macro-F1: "
            f"{delta_pp(worst_f1_delta)}"
        ),
        f"Lambda ratio GateOff/GateOn: {lambda_ratio:.2f}x",
    ]

    # Strong enough evidence even from this short diagnostic.
    if (
        f1_delta >= 0.01
        and acc_delta >= -0.005
        and worst_f1_delta >= -0.005
    ):
        return (
            "IMPLEMENT_SOFT_AGREEMENT",
            reasons
            + [
                (
                    "GateOff improves validation Macro-F1 without "
                    "materially hurting accuracy/fairness."
                ),
                (
                    "Next: replace the hard ReLU cosine agreement "
                    "with a smooth bounded gate, then run 30-round "
                    "seed-3 confirmation."
                ),
            ],
        )

    if (
        f1_delta <= -0.01
        or acc_delta <= -0.01
        or worst_f1_delta <= -0.01
    ):
        return (
            "KEEP_PROTECTION_AND_IMPLEMENT_SOFT_AGREEMENT",
            reasons
            + [
                (
                    "Removing the gate causes a material validation "
                    "drop, so protection is useful but the current "
                    "hard gate remains too conservative."
                ),
                (
                    "Next: implement Soft Agreement between GateOn "
                    "and GateOff, then compare all three for 30 rounds."
                ),
            ],
        )

    # Nearly identical predictions despite a large lambda difference:
    # 10 rounds are too short for a performance conclusion.
    if lambda_ratio >= 3.0:
        return (
            "RUN_30_ROUND_CONFIRMATION",
            reasons
            + [
                (
                    "The routing strength changed substantially, but "
                    "10-round validation differences are inconclusive."
                ),
                (
                    "Next: run GateOn and GateOff for 30 rounds on "
                    "seed 3 only, with the same warmup and parameters."
                ),
            ],
        )

    return (
        "CHECK_GATE_IMPLEMENTATION",
        reasons
        + [
            (
                "GateOff did not materially change lambda; inspect "
                "the agreement_gate branch before more experiments."
            ),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare BSCR GateOn/GateOff using validation-only "
            "selection and route-strength diagnostics."
        )
    )
    parser.add_argument(
        "--gate-on-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--gate-off-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--last", type=int, default=5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "./results/analysis_bscr_gate_decision"
        ),
    )
    args = parser.parse_args()

    gate_on = experiment_summary(
        args.gate_on_dir,
        args.rounds,
        args.clients,
        args.last,
    )
    gate_off = experiment_summary(
        args.gate_off_dir,
        args.rounds,
        args.clients,
        args.last,
    )

    decision, reasons = decide(gate_on, gate_off)

    rows = []
    for name, result in [
        ("GateOn", gate_on),
        ("GateOff", gate_off),
    ]:
        row = {"variant": name}
        row.update(result)
        rows.append(row)

    frame = pd.DataFrame(rows)
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    frame.to_csv(
        args.output_dir / "gate_comparison.csv",
        index=False,
    )

    report = {
        "decision": decision,
        "reasons": reasons,
        "gate_on": gate_on,
        "gate_off": gate_off,
    }
    (
        args.output_dir / "gate_decision.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 80)
    print("BSCR Gate Ablation — validation-only decision")
    print("=" * 80)
    print(
        f"{'Metric':32s}"
        f"{'GateOn':>15s}"
        f"{'GateOff':>15s}"
        f"{'Off-On':>15s}"
    )
    print("-" * 80)

    metrics = [
        ("selected_round", False),
        ("val_acc", True),
        ("val_macro_f1", True),
        ("worst_val_acc", True),
        ("worst_val_macro_f1", True),
        ("val_client_acc_std", True),
        ("band_lambdas", True),
        ("effective_peer_strength", True),
        ("effective_self_strength", True),
        ("agreement", True),
        ("peer_confidence", True),
        ("stability", True),
        ("neighbor_count", False),
        ("effective_neighbors", False),
        ("peer_normalized_entropy", False),
        ("peer_gap", False),
    ]

    for key, as_percent in metrics:
        on = float(gate_on[key])
        off = float(gate_off[key])
        delta = off - on
        if as_percent:
            on_text = pp(on)
            off_text = pp(off)
            delta_text = delta_pp(delta)
        else:
            on_text = f"{on:.4f}"
            off_text = f"{off:.4f}"
            delta_text = f"{delta:+.4f}"
        print(
            f"{key:32s}"
            f"{on_text:>15s}"
            f"{off_text:>15s}"
            f"{delta_text:>15s}"
        )

    print("-" * 80)
    print(f"GateOn complete : {gate_on['complete']}")
    print(f"GateOff complete: {gate_off['complete']}")
    print()
    print(f"DECISION: {decision}")
    for reason in reasons:
        print(f"- {reason}")
    print()
    print(f"Saved: {args.output_dir}")
    return 0 if gate_on["complete"] and gate_off["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())