#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd


def discover(patterns: Sequence[str]) -> List[Path]:
    found = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches and Path(pattern).is_dir():
            matches = [pattern]
        found.extend(Path(p) for p in matches if Path(p).is_dir())
    return sorted(set(found))


def read_csvs(dirs: Sequence[Path], name: str) -> pd.DataFrame:
    frames = []
    for directory in dirs:
        path = directory / name
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["run_name"] = directory.name
        frame["result_dir"] = str(directory)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_routes(dirs: Sequence[Path]) -> pd.DataFrame:
    rows = []
    for directory in dirs:
        path = directory / "fst_routes.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            round_id = record.get("round")
            for route in record.get("routes", []):
                row = dict(route)
                row["round"] = round_id
                row["run_name"] = directory.name
                rows.append(row)
    return pd.DataFrame(rows)


def numeric(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def safe_spearman(x: pd.Series, y: pd.Series) -> float:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 3 or frame.x.nunique() < 2 or frame.y.nunique() < 2:
        return float("nan")
    return float(frame.x.rank().corr(frame.y.rank()))


def route_summary(routes: pd.DataFrame) -> pd.DataFrame:
    if routes.empty:
        return pd.DataFrame()
    routes = numeric(
        routes,
        ["entropy", "effective_neighbors", "l1_change", "max_weight"],
    )
    rows = []
    for run, group in routes.groupby("run_name"):
        row = {"run_name": run, "route_rows": len(group)}
        for column in ["entropy", "effective_neighbors", "l1_change", "max_weight"]:
            if column in group:
                values = group[column].dropna()
                row[f"{column}_mean"] = float(values.mean()) if len(values) else np.nan
                row[f"{column}_p95"] = float(values.quantile(0.95)) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_run(
    run_name: str,
    group: pd.DataFrame,
    route_row: pd.DataFrame,
    *,
    min_effect: float,
    noop_multiplier: float,
    min_target_count: int,
) -> dict:
    noop_p95 = 0.0
    if "noop_mean_gain" in group:
        noop = group["noop_mean_gain"].dropna().abs()
        noop_p95 = float(noop.quantile(0.95)) if len(noop) else 0.0
    epsilon = max(float(min_effect), float(noop_multiplier) * noop_p95)

    target_count = int(group.target.nunique()) if "target" in group else 0
    source_count = int(group.source.nunique()) if "source" in group else 0
    round_count = int(group["round"].nunique()) if "round" in group else 0
    row_count = int(len(group))

    h1_rows = []
    for _, cell in group.groupby(["round", "target", "source"], dropna=False):
        gains = cell.groupby("band")["mean_gain"].mean().dropna()
        if len(gains) < 2:
            continue
        h1_rows.append(
            {
                "range": float(gains.max() - gains.min()),
                "actionable_sign_flip": int(
                    float(gains.max()) > epsilon and float(gains.min()) < -epsilon
                ),
                "any_actionable": int(float(gains.abs().max()) > epsilon),
            }
        )
    h1 = pd.DataFrame(h1_rows)
    median_band_range = float(h1["range"].median()) if len(h1) else np.nan
    actionable_sign_flip_rate = (
        float(h1["actionable_sign_flip"].mean()) if len(h1) else np.nan
    )
    actionable_pair_rate = float(h1["any_actionable"].mean()) if len(h1) else np.nan

    h2_rows = []
    for _, cell in group.groupby(["round", "target", "band"], dropna=False):
        gains = cell.groupby("source")["mean_gain"].mean().dropna()
        if len(gains) < 2:
            continue
        h2_rows.append(
            {
                "range": float(gains.max() - gains.min()),
                "best": float(gains.max()),
                "worst": float(gains.min()),
                "actionable": int(float(gains.max() - gains.min()) > epsilon),
            }
        )
    h2 = pd.DataFrame(h2_rows)
    median_source_range = float(h2["range"].median()) if len(h2) else np.nan
    actionable_source_rate = float(h2["actionable"].mean()) if len(h2) else np.nan

    actionable = group[group.mean_gain.abs() > epsilon].copy()
    similarity_gain_rho = safe_spearman(actionable.similarity, actionable.mean_gain) \
        if len(actionable) and "similarity" in actionable else np.nan
    high_similarity_negative_rate = np.nan
    if len(actionable) >= 4 and "similarity" in actionable:
        threshold = float(actionable.similarity.quantile(0.75))
        high = actionable[actionable.similarity >= threshold]
        high_similarity_negative_rate = float((high.mean_gain < -epsilon).mean()) \
            if len(high) else np.nan

    base_spectral_gain = (
        float(group.base_spectral_mean_gain.median())
        if "base_spectral_mean_gain" in group and group.base_spectral_mean_gain.notna().any()
        else np.nan
    )
    total_gain_median = (
        float(group.total_mean_gain.median())
        if "total_mean_gain" in group and group.total_mean_gain.notna().any()
        else np.nan
    )

    route_l1_p95 = np.nan
    effective_neighbors = np.nan
    if len(route_row):
        if "l1_change_p95" in route_row:
            route_l1_p95 = float(route_row.iloc[0]["l1_change_p95"])
        if "effective_neighbors_mean" in route_row:
            effective_neighbors = float(route_row.iloc[0]["effective_neighbors_mean"])

    coverage_pass = target_count >= min_target_count and row_count > 0
    h1_pass = (
        coverage_pass
        and not math.isnan(median_band_range)
        and median_band_range > epsilon
        and not math.isnan(actionable_pair_rate)
        and actionable_pair_rate >= 0.20
    )
    h2_pass = (
        h1_pass
        and not math.isnan(median_source_range)
        and median_source_range > epsilon
        and not math.isnan(actionable_source_rate)
        and actionable_source_rate >= 0.20
    )
    route_pass = (
        (math.isnan(route_l1_p95) or route_l1_p95 <= 0.20 + 1e-9)
        and (math.isnan(effective_neighbors) or 1.2 <= effective_neighbors <= 8.5)
    )

    if not coverage_pass:
        decision = "INSUFFICIENT_PROBE_COVERAGE"
    elif not h1_pass:
        decision = "STOP_OR_REDESIGN_FREQUENCY_INTERVENTION"
    elif h1_pass and not h2_pass:
        decision = "KEEP_CLIENT_BAND_GATING_DROP_PAIR_ROUTING"
    elif not route_pass:
        decision = "PAIR_SIGNAL_EXISTS_REVISE_ROUTE_STABILITY"
    else:
        decision = "PROCEED_PAIR_FREQUENCY_CONTROLLED_INTERVENTION"

    return {
        "run_name": run_name,
        "probe_rows": row_count,
        "target_count": target_count,
        "source_count": source_count,
        "probe_round_count": round_count,
        "noop_abs_gain_p95": noop_p95,
        "practical_effect_epsilon": epsilon,
        "median_within_pair_gain_range": median_band_range,
        "actionable_pair_rate": actionable_pair_rate,
        "actionable_sign_flip_rate": actionable_sign_flip_rate,
        "median_between_source_gain_range": median_source_range,
        "actionable_source_rate": actionable_source_rate,
        "actionable_probe_fraction": float(len(actionable) / max(len(group), 1)),
        "similarity_gain_spearman_actionable": similarity_gain_rho,
        "high_similarity_negative_rate_actionable": high_similarity_negative_rate,
        "median_base_spectral_gain_vs_global": base_spectral_gain,
        "median_total_candidate_gain_vs_global": total_gain_median,
        "route_l1_change_p95": route_l1_p95,
        "effective_neighbors_mean": effective_neighbors,
        "coverage_pass": int(coverage_pass),
        "h1_frequency_dependence_pass": int(h1_pass),
        "h2_pair_dependence_pass": int(h2_pass),
        "route_safety_pass": int(route_pass),
        "decision": decision,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dirs", nargs="+")
    parser.add_argument("--output-dir", default="results/fst_stage1b_analysis")
    parser.add_argument("--min-effect", type=float, default=1e-4)
    parser.add_argument("--noop-multiplier", type=float, default=5.0)
    parser.add_argument("--min-target-count", type=int, default=5)
    args = parser.parse_args()

    dirs = discover(args.result_dirs)
    if not dirs:
        raise SystemExit("No result directories matched")

    probe = read_csvs(dirs, "fst_pair_band_probe.csv")
    if probe.empty:
        raise SystemExit("No fst_pair_band_probe.csv rows found")
    probe = numeric(
        probe,
        [
            "round", "target", "source", "similarity", "mean_gain", "lcb_gain",
            "noop_mean_gain", "base_spectral_mean_gain", "total_mean_gain",
            "diagnostic_gamma", "selected_gamma", "probe_strength",
        ],
    )

    required = {"run_name", "round", "target", "source", "band", "mean_gain"}
    missing = required - set(probe.columns)
    if missing:
        raise SystemExit(f"Missing probe columns: {sorted(missing)}")

    routes = route_summary(read_routes(dirs))
    rows = []
    for run, group in probe.groupby("run_name"):
        route_row = routes[routes.run_name == run] if len(routes) else pd.DataFrame()
        rows.append(
            analyze_run(
                run,
                group,
                route_row,
                min_effect=args.min_effect,
                noop_multiplier=args.noop_multiplier,
                min_target_count=args.min_target_count,
            )
        )
    decision = pd.DataFrame(rows)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    probe.to_csv(output / "fst_stage1b_probe_all.csv", index=False)
    routes.to_csv(output / "fst_stage1b_route_summary.csv", index=False)
    decision.to_csv(output / "fst_stage1b_go_nogo.csv", index=False)

    print("\n=== FST STAGE-1B ROBUST GO/NO-GO ===")
    print(decision.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
