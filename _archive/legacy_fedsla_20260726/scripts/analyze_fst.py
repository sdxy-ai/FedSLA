#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def first_existing(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    present = set(columns)
    return next((name for name in candidates if name in present), None)


def safe_spearman(x: pd.Series, y: pd.Series) -> float:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return float("nan")
    return float(frame["x"].rank().corr(frame["y"].rank()))


def discover_result_dirs(inputs: Sequence[str]) -> List[Path]:
    output: List[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            output.append(path)
            continue
        parent = path.parent if str(path.parent) not in {"", "."} else Path(".")
        output.extend(sorted(candidate for candidate in parent.glob(path.name) if candidate.is_dir()))
    unique = []
    seen = set()
    for path in output:
        resolved = path.resolve()
        if resolved not in seen:
            unique.append(path)
            seen.add(resolved)
    return unique


def read_csvs(result_dirs: Sequence[Path], filename: str) -> pd.DataFrame:
    frames = []
    for result_dir in result_dirs:
        path = result_dir / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["result_dir"] = str(result_dir)
        frame["run_name"] = result_dir.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_routes(result_dirs: Sequence[Path]) -> pd.DataFrame:
    rows = []
    for result_dir in result_dirs:
        path = result_dir / "fst_routes.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            for route in record.get("routes", []):
                row = dict(route)
                row["round"] = record.get("round", row.get("round"))
                row["run_name"] = result_dir.name
                row["result_dir"] = str(result_dir)
                rows.append(row)
    return pd.DataFrame(rows)


def normalize_probe(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    required = ["round", "target", "source", "band", "mean_gain"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"fst_pair_band_probe.csv misses columns: {missing}")
    for column in [
        "round", "target", "source", "similarity", "mean_gain", "lcb_gain",
        "macro_f1_gain", "local_energy", "source_energy", "desired_scale",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def normalize_decisions(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    for column in [
        "round", "target", "accepted", "applied", "mean_gain", "lcb_gain",
        "macro_f1_gain", "local_energy", "peer_energy", "desired_scale",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def analyze_h1(probe: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["run_name", "round", "target", "source"]
    for key, group in probe.groupby(group_columns, dropna=False):
        gains = group.groupby("band")["mean_gain"].mean().dropna()
        if len(gains) < 2:
            continue
        row = dict(zip(group_columns, key))
        row.update(
            band_count=int(len(gains)),
            gain_range=float(gains.max() - gains.min()),
            gain_std=float(gains.std(ddof=1)) if len(gains) > 1 else 0.0,
            sign_flip=int((gains > 0).any() and (gains < 0).any()),
            positive_band_fraction=float((gains > 0).mean()),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_h2(probe: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["run_name", "round", "target", "band"]
    for key, group in probe.groupby(group_columns, dropna=False):
        gains = group.groupby("source")["mean_gain"].mean().dropna()
        if len(gains) < 2:
            continue
        row = dict(zip(group_columns, key))
        row.update(
            source_count=int(len(gains)),
            source_gain_range=float(gains.max() - gains.min()),
            source_gain_std=float(gains.std(ddof=1)),
            positive_source_fraction=float((gains > 0).mean()),
            best_source_gain=float(gains.max()),
            worst_source_gain=float(gains.min()),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_h3(probe: pd.DataFrame) -> pd.DataFrame:
    if probe.empty or "similarity" not in probe.columns:
        return pd.DataFrame()
    rows = []
    for run_name, group in probe.groupby("run_name"):
        valid = group[["similarity", "mean_gain"]].dropna()
        if len(valid) < 3:
            continue
        threshold = float(valid["similarity"].quantile(0.75))
        high = valid[valid["similarity"] >= threshold]
        rows.append(
            {
                "run_name": run_name,
                "n": int(len(valid)),
                "spearman_similarity_gain": safe_spearman(
                    valid["similarity"], valid["mean_gain"]
                ),
                "high_similarity_threshold": threshold,
                "high_similarity_negative_gain_rate": float(
                    (high["mean_gain"] < 0).mean()
                ) if len(high) else np.nan,
                "low_similarity_positive_gain_rate": float(
                    (
                        valid[valid["similarity"] <= valid["similarity"].quantile(0.25)][
                            "mean_gain"
                        ]
                        > 0
                    ).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def analyze_gate(decisions: pd.DataFrame) -> pd.DataFrame:
    if decisions.empty or "accepted" not in decisions.columns:
        return pd.DataFrame()
    rows = []
    for run_name, group in decisions.groupby("run_name"):
        accepted = group["accepted"] > 0.5
        actual_positive = group["mean_gain"] > 0.0
        rows.append(
            {
                "run_name": run_name,
                "n": int(len(group)),
                "acceptance_rate": float(accepted.mean()),
                "false_accept_rate": float(
                    (accepted & ~actual_positive).sum() / max(int(accepted.sum()), 1)
                ),
                "false_reject_rate": float(
                    ((~accepted) & actual_positive).sum()
                    / max(int((~accepted).sum()), 1)
                ),
                "accepted_gain_mean": float(group.loc[accepted, "mean_gain"].mean())
                if accepted.any()
                else np.nan,
                "fallback_band_rate": float((~accepted).mean()),
                "accepted_macro_f1_gain_mean": float(
                    group.loc[accepted, "macro_f1_gain"].mean()
                ) if accepted.any() and "macro_f1_gain" in group else np.nan,
            }
        )
    return pd.DataFrame(rows)


def analyze_routes(routes: pd.DataFrame) -> pd.DataFrame:
    if routes.empty:
        return pd.DataFrame()
    for column in ["entropy", "effective_neighbors", "l1_change", "max_weight"]:
        if column in routes.columns:
            routes[column] = pd.to_numeric(routes[column], errors="coerce")
    rows = []
    for run_name, group in routes.groupby("run_name"):
        row = {"run_name": run_name, "route_rows": int(len(group))}
        for column in ["entropy", "effective_neighbors", "l1_change", "max_weight"]:
            if column in group.columns:
                values = group[column].dropna()
                row[f"{column}_mean"] = float(values.mean()) if len(values) else np.nan
                row[f"{column}_p95"] = (
                    float(values.quantile(0.95)) if len(values) else np.nan
                )
        rows.append(row)
    return pd.DataFrame(rows)


def choose_earliest_best_round(metrics: pd.DataFrame) -> Tuple[int, float]:
    round_column = first_existing(metrics.columns, ["round", "communication_round"])
    val_column = first_existing(
        metrics.columns,
        ["val_macro_f1", "curr_val_macro_f1", "current_val_macro_f1"],
    )
    if round_column is None or val_column is None:
        raise ValueError("metrics.csv lacks round or validation Macro-F1")
    work = metrics[[round_column, val_column]].copy()
    work[round_column] = pd.to_numeric(work[round_column], errors="coerce")
    work[val_column] = pd.to_numeric(work[val_column], errors="coerce")
    work = work.dropna()
    best = float(work[val_column].max())
    selected = work[np.isclose(work[val_column], best, rtol=0.0, atol=1e-12)]
    return int(selected[round_column].min()), best


def performance_summary(result_dirs: Sequence[Path]) -> pd.DataFrame:
    rows = []
    for result_dir in result_dirs:
        metrics_path = result_dir / "metrics.csv"
        if not metrics_path.exists():
            continue
        metrics = pd.read_csv(metrics_path)
        try:
            selected_round, selected_val = choose_earliest_best_round(metrics)
        except ValueError:
            continue
        round_column = first_existing(metrics.columns, ["round", "communication_round"])
        selected_row = metrics[
            pd.to_numeric(metrics[round_column], errors="coerce") == selected_round
        ].iloc[0]
        test_f1_column = first_existing(
            metrics.columns,
            ["test_macro_f1", "curr_test_macro_f1", "current_test_macro_f1"],
        )
        test_acc_column = first_existing(
            metrics.columns,
            ["test_acc", "curr_test_acc", "current_test_acc"],
        )
        val_f1_column = first_existing(
            metrics.columns,
            ["val_macro_f1", "curr_val_macro_f1", "current_val_macro_f1"],
        )
        row = {
            "run_name": result_dir.name,
            "result_dir": str(result_dir),
            "round_count": int(len(metrics)),
            "selected_round": selected_round,
            "selected_val_macro_f1": selected_val,
            "selected_test_macro_f1": float(selected_row[test_f1_column])
            if test_f1_column
            else np.nan,
            "selected_test_acc": float(selected_row[test_acc_column])
            if test_acc_column
            else np.nan,
        }
        if val_f1_column:
            values = pd.to_numeric(metrics[val_f1_column], errors="coerce").dropna()
            row["val_macro_f1_auc"] = float(np.trapz(values.to_numpy()) / max(len(values) - 1, 1))
            row["last10_val_macro_f1"] = float(values.tail(10).mean())

        clients_path = result_dir / "client_metrics.csv"
        if clients_path.exists():
            clients = pd.read_csv(clients_path)
            client_round = first_existing(clients.columns, ["round", "communication_round"])
            client_f1 = first_existing(
                clients.columns,
                ["test_macro_f1", "client_test_macro_f1", "macro_f1"],
            )
            if client_round and client_f1:
                selected_clients = clients[
                    pd.to_numeric(clients[client_round], errors="coerce") == selected_round
                ]
                values = pd.to_numeric(selected_clients[client_f1], errors="coerce").dropna()
                if len(values):
                    row["selected_worst_client_macro_f1"] = float(values.min())
                    row["selected_client_macro_f1_std"] = float(values.std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def build_decision(
    h1: pd.DataFrame,
    h2: pd.DataFrame,
    h3: pd.DataFrame,
    gate: pd.DataFrame,
    routes: pd.DataFrame,
) -> pd.DataFrame:
    available = [
        frame for frame in [h1, h2, h3, gate, routes]
        if not frame.empty and "run_name" in frame.columns
    ]
    run_names = sorted(set().union(*(set(frame["run_name"]) for frame in available)))
    rows = []
    for run_name in run_names:
        h1_run = h1[h1["run_name"] == run_name] if not h1.empty else pd.DataFrame()
        h2_run = h2[h2["run_name"] == run_name] if not h2.empty else pd.DataFrame()
        h3_run = h3[h3["run_name"] == run_name] if not h3.empty else pd.DataFrame()
        gate_run = gate[gate["run_name"] == run_name] if not gate.empty else pd.DataFrame()
        route_run = routes[routes["run_name"] == run_name] if not routes.empty else pd.DataFrame()

        sign_flip_rate = float(h1_run["sign_flip"].mean()) if len(h1_run) else np.nan
        band_range = float(h1_run["gain_range"].median()) if len(h1_run) else np.nan
        source_range = float(h2_run["source_gain_range"].median()) if len(h2_run) else np.nan
        high_sim_negative = (
            float(h3_run["high_similarity_negative_gain_rate"].iloc[0])
            if len(h3_run)
            else np.nan
        )
        false_accept = (
            float(gate_run["false_accept_rate"].iloc[0]) if len(gate_run) else np.nan
        )
        route_l1_p95 = (
            float(route_run["l1_change_p95"].iloc[0])
            if len(route_run) and "l1_change_p95" in route_run
            else np.nan
        )
        effective_neighbors = (
            float(route_run["effective_neighbors_mean"].iloc[0])
            if len(route_run) and "effective_neighbors_mean" in route_run
            else np.nan
        )

        h1_pass = (
            (not math.isnan(sign_flip_rate) and sign_flip_rate >= 0.10)
            or (not math.isnan(band_range) and band_range > 0.001)
        )
        h2_pass = not math.isnan(source_range) and source_range > 0.001
        similarity_insufficient = (
            math.isnan(high_sim_negative) or high_sim_negative >= 0.05
        )
        gate_safe = math.isnan(false_accept) or false_accept <= 0.10
        route_safe = math.isnan(route_l1_p95) or route_l1_p95 <= 0.20 + 1e-9
        noncollapsed = (
            math.isnan(effective_neighbors)
            or 1.2 <= effective_neighbors <= 8.5
        )

        if h1_pass and h2_pass and gate_safe and route_safe and noncollapsed:
            decision = "PROCEED_CONTROLLED_INTERVENTION"
        elif not h1_pass:
            decision = "STOP_FREQUENCY_SELECTIVE_STORY"
        elif not h2_pass:
            decision = "KEEP_BAND_PERSONALIZATION_DROP_PAIR_ROUTING"
        else:
            decision = "REVISE_GATE_OR_ROUTE"

        rows.append(
            {
                "run_name": run_name,
                "sign_flip_rate": sign_flip_rate,
                "median_within_pair_gain_range": band_range,
                "median_between_source_gain_range": source_range,
                "high_similarity_negative_gain_rate": high_sim_negative,
                "false_accept_rate": false_accept,
                "route_l1_change_p95": route_l1_p95,
                "effective_neighbors_mean": effective_neighbors,
                "h1_frequency_dependence_pass": int(h1_pass),
                "h2_pair_dependence_pass": int(h2_pass),
                "utility_gate_needed": int(similarity_insufficient),
                "gate_safety_pass": int(gate_safe),
                "route_safety_pass": int(route_safe and noncollapsed),
                "decision": decision,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dirs", nargs="+")
    parser.add_argument("--output-dir", default="results/fst_analysis")
    args = parser.parse_args()

    result_dirs = discover_result_dirs(args.result_dirs)
    if not result_dirs:
        raise SystemExit("No result directories matched")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    probe = normalize_probe(read_csvs(result_dirs, "fst_pair_band_probe.csv"))
    decisions = normalize_decisions(read_csvs(result_dirs, "fst_band_decisions.csv"))
    routes_raw = read_routes(result_dirs)

    h1 = analyze_h1(probe)
    h2 = analyze_h2(probe)
    h3 = analyze_h3(probe)
    gate = analyze_gate(decisions)
    routes = analyze_routes(routes_raw)
    performance = performance_summary(result_dirs)
    decision = build_decision(h1, h2, h3, gate, routes)

    outputs = {
        "fst_probe_all.csv": probe,
        "fst_decisions_all.csv": decisions,
        "fst_h1_frequency_dependence.csv": h1,
        "fst_h2_pair_dependence.csv": h2,
        "fst_h3_similarity_utility.csv": h3,
        "fst_gate_safety.csv": gate,
        "fst_route_stability.csv": routes,
        "fst_performance_summary.csv": performance,
        "fst_go_nogo.csv": decision,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output / filename, index=False)

    print("\n=== FST GO/NO-GO ===")
    print(decision.to_string(index=False) if len(decision) else "No decision rows")
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
