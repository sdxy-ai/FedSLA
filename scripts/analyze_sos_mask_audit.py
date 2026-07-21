#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def infer_run(path: Path) -> Tuple[str, int]:
    lower = path.name.lower()
    scenario = "cross10" if "cross10" in lower else "sm7" if "sm7" in lower else "unknown"
    match = re.search(r"_seed_(\d+)$", lower)
    return scenario, int(match.group(1)) if match else -1


def expand(patterns: Sequence[str], output_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        for item in glob.glob(pattern):
            path = Path(item)
            if path.resolve() == output_dir.resolve():
                continue
            if (path / "sos_mask_crossfit.csv").is_file():
                paths.append(path)
    return sorted(set(paths))


def entropy(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    counts = pd.Series(values).value_counts(normalize=True).to_numpy(float)
    if len(counts) <= 1:
        return 0.0
    raw = float(-(counts * np.log(counts)).sum())
    return raw / math.log(len(counts))


def bits(mask_id: int, width: int = 4) -> Tuple[int, ...]:
    return tuple((int(mask_id) >> index) & 1 for index in range(width))


def jaccard(left: int, right: int, width: int = 4) -> float:
    a = {i for i, value in enumerate(bits(left, width)) if value}
    b = {i for i, value in enumerate(bits(right, width)) if value}
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def global_oof(candidates: pd.DataFrame, crossfit: pd.DataFrame) -> pd.DataFrame:
    output: List[Dict[str, object]] = []
    directions = [("fold_a", "fold_b"), ("fold_b", "fold_a")]
    for round_value in sorted(candidates["round"].dropna().unique()):
        round_candidates = candidates[candidates["round"] == round_value]
        round_cross = crossfit[crossfit["round"] == round_value]
        for select_fold, eval_fold in directions:
            select = round_candidates[round_candidates["split"] == select_fold]
            evaluate = round_candidates[round_candidates["split"] == eval_fold]
            if select.empty or evaluate.empty:
                continue
            aggregate = (
                select.groupby(["mask_id", "gamma"], as_index=False)
                .agg(objective=("objective", "mean"), active_orders=("active_orders", "first"))
                .sort_values(["objective", "active_orders", "gamma", "mask_id"])
            )
            best = aggregate.iloc[0]
            matched = evaluate[
                (evaluate["mask_id"] == best["mask_id"])
                & np.isclose(evaluate["gamma"], best["gamma"], atol=1e-12)
            ]
            personal = round_cross[
                (round_cross["selection_fold"] == select_fold)
                & (round_cross["evaluation_fold"] == eval_fold)
            ]
            if matched.empty or personal.empty:
                continue
            output.append(
                {
                    "round": int(round_value),
                    "selection_fold": select_fold,
                    "evaluation_fold": eval_fold,
                    "global_mask_id": int(best["mask_id"]),
                    "global_gamma": float(best["gamma"]),
                    "global_eval_loss": float(matched["loss"].mean()),
                    "personal_eval_loss": float(personal["eval_selected_loss"].mean()),
                    "personal_gain_vs_global": float(matched["loss"].mean() - personal["eval_selected_loss"].mean()),
                }
            )
    return pd.DataFrame(output)


def summarize(path: Path, epsilon: float) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    scenario, seed = infer_run(path)
    cross = pd.read_csv(path / "sos_mask_crossfit.csv")
    candidates = pd.read_csv(path / "sos_mask_candidates.csv")
    cross["practical_positive"] = cross["loss_gain_vs_full"] > epsilon
    cross["practical_negative"] = cross["loss_gain_vs_full"] < -epsilon

    # One representative personalized mask per client/round.
    representative = (
        cross.groupby(["round", "client_id"])["selected_mask_id"]
        .agg(lambda values: int(pd.Series(values).mode().iloc[0]))
        .reset_index()
    )
    stability_values: List[float] = []
    for _, group in representative.groupby("client_id"):
        values = group.sort_values("round")["selected_mask_id"].tolist()
        stability_values.extend(jaccard(a, b) for a, b in zip(values[:-1], values[1:]))

    global_frame = global_oof(candidates, cross)
    row: Dict[str, object] = {
        "run_name": path.name,
        "scenario": scenario,
        "seed": seed,
        "crossfit_row_count": int(len(cross)),
        "client_round_count": int(len(representative)),
        "median_oof_loss_gain_vs_full": float(cross["loss_gain_vs_full"].median()),
        "mean_oof_loss_gain_vs_full": float(cross["loss_gain_vs_full"].mean()),
        "practical_positive_rate": float(cross["practical_positive"].mean()),
        "practical_negative_rate": float(cross["practical_negative"].mean()),
        "mean_active_orders": float(cross["selected_active_orders"].mean()),
        "median_active_orders": float(cross["selected_active_orders"].median()),
        "unique_nonempty_masks": int(cross.loc[cross["selected_mask_id"] > 0, "selected_mask_id"].nunique()),
        "mask_entropy": float(entropy(representative["selected_mask_id"].tolist())),
        "median_mask_jaccard": float(np.median(stability_values)) if stability_values else math.nan,
        "mean_personal_gain_vs_global": float(global_frame["personal_gain_vs_global"].mean()) if not global_frame.empty else math.nan,
    }
    global_frame.insert(0, "run_name", path.name)
    global_frame.insert(1, "scenario", scenario)
    global_frame.insert(2, "seed", seed)
    return row, representative, global_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("results/sos_mask_audit_analysis"))
    parser.add_argument("--epsilon", type=float, default=1e-4)
    args = parser.parse_args()
    paths = expand(args.patterns, args.output_dir)
    if not paths:
        raise SystemExit("No SOS mask-audit result directories found")

    run_rows: List[Dict[str, object]] = []
    representative_rows: List[pd.DataFrame] = []
    global_rows: List[pd.DataFrame] = []
    candidate_frames: List[pd.DataFrame] = []
    for path in paths:
        row, representative, global_frame = summarize(path, args.epsilon)
        run_rows.append(row)
        representative.insert(0, "run_name", path.name)
        representative_rows.append(representative)
        if not global_frame.empty:
            global_rows.append(global_frame)
        scenario, seed = infer_run(path)
        candidates = pd.read_csv(path / "sos_mask_candidates.csv")
        candidates["run_name"] = path.name
        candidates["scenario"] = scenario
        candidates["seed"] = seed
        candidate_frames.append(candidates)

    runs = pd.DataFrame(run_rows)
    representatives = pd.concat(representative_rows, ignore_index=True)
    global_oof_frame = pd.concat(global_rows, ignore_index=True) if global_rows else pd.DataFrame()
    all_candidates = pd.concat(candidate_frames, ignore_index=True)

    scenario_rows: List[Dict[str, object]] = []
    global_mask_rows: List[Dict[str, object]] = []
    for scenario, group in runs.groupby("scenario"):
        candidate_group = all_candidates[all_candidates["scenario"] == scenario]
        aggregate = (
            candidate_group.groupby(["mask_id", "gamma"], as_index=False)
            .agg(objective=("objective", "mean"), active_orders=("active_orders", "first"))
            .sort_values(["objective", "active_orders", "gamma", "mask_id"])
        )
        best = aggregate.iloc[0]
        global_mask_rows.append(
            {
                "scenario": scenario,
                "global_mask_id": int(best["mask_id"]),
                "global_mask_bits": format(int(best["mask_id"]), "04b")[::-1],
                "global_gamma": float(best["gamma"]),
                "mean_objective": float(best["objective"]),
            }
        )
        scenario_rows.append(
            {
                "scenario": scenario,
                "run_count": int(len(group)),
                "median_oof_loss_gain_vs_full": float(group["median_oof_loss_gain_vs_full"].median()),
                "practical_positive_rate": float(group["practical_positive_rate"].mean()),
                "practical_negative_rate": float(group["practical_negative_rate"].mean()),
                "mean_active_orders": float(group["mean_active_orders"].mean()),
                "unique_nonempty_masks": int(representatives.loc[representatives["run_name"].isin(group["run_name"]), "selected_mask_id"].replace(0, np.nan).nunique()),
                "mask_entropy": float(group["mask_entropy"].mean()),
                "median_mask_jaccard": float(group["median_mask_jaccard"].median()),
                "mean_personal_gain_vs_global": float(group["mean_personal_gain_vs_global"].mean()),
            }
        )
    scenarios = pd.DataFrame(scenario_rows)
    global_masks = pd.DataFrame(global_mask_rows)

    overall = {
        "median_oof_loss_gain_vs_full": float(runs["median_oof_loss_gain_vs_full"].median()),
        "practical_positive_rate": float(runs["practical_positive_rate"].mean()),
        "mean_active_orders": float(runs["mean_active_orders"].mean()),
        "unique_nonempty_masks": int(representatives.loc[representatives["selected_mask_id"] > 0, "selected_mask_id"].nunique()),
        "mask_entropy": float(runs["mask_entropy"].mean()),
        "median_mask_jaccard": float(runs["median_mask_jaccard"].median()),
        "mean_personal_gain_vs_global": float(runs["mean_personal_gain_vs_global"].mean()),
    }
    checks = {
        "pass_sparse_vs_full": overall["median_oof_loss_gain_vs_full"] >= args.epsilon,
        "pass_positive_coverage": overall["practical_positive_rate"] >= 0.30,
        "pass_nontrivial_sparsity": 1.0 <= overall["mean_active_orders"] <= 3.0,
        "pass_mask_diversity": overall["unique_nonempty_masks"] >= 2 and overall["mask_entropy"] >= 0.30,
        "pass_temporal_stability": overall["median_mask_jaccard"] >= 0.50,
        "pass_personal_over_global": overall["mean_personal_gain_vs_global"] >= args.epsilon,
    }
    mandatory = checks["pass_sparse_vs_full"] and checks["pass_positive_coverage"]
    passed = sum(int(value) for value in checks.values())
    decision = "PROCEED_SOS_STAGE1" if mandatory and passed >= 5 else "STOP_SOS_SPARSE_ORDER_NOT_SUPPORTED"
    go_no_go = pd.DataFrame(
        [{
            "decision": decision,
            "passed_check_count": passed,
            "check_count": len(checks),
            "epsilon": args.epsilon,
            **overall,
            **{key: int(value) for key, value in checks.items()},
        }]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / "sos_mask_audit_run_summary.csv", index=False)
    scenarios.to_csv(args.output_dir / "sos_mask_audit_scenario_summary.csv", index=False)
    representatives.to_csv(args.output_dir / "sos_representative_masks.csv", index=False)
    global_masks.to_csv(args.output_dir / "sos_global_masks.csv", index=False)
    if not global_oof_frame.empty:
        global_oof_frame.to_csv(args.output_dir / "sos_global_oof.csv", index=False)
    go_no_go.to_csv(args.output_dir / "sos_mask_audit_go_nogo.csv", index=False)

    print("\n=== SOS MASK AUDIT RUN SUMMARY ===")
    print(runs.to_string(index=False))
    print("\n=== SOS GLOBAL MASKS ===")
    print(global_masks.to_string(index=False))
    print("\n=== SOS MASK AUDIT GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
