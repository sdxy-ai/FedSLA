#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ALIASES = {
    "round": ["current_round", "curr_round", "round"],
    "val_f1": ["current_val_macro_f1", "curr_val_macro_f1", "val_macro_f1"],
    "val_acc": ["current_val_acc", "curr_val_acc", "val_acc", "current_val_accuracy"],
    "test_f1": ["current_test_macro_f1", "curr_test_macro_f1", "test_macro_f1"],
    "test_acc": ["current_test_acc", "curr_test_acc", "test_acc", "current_test_accuracy"],
    "worst_f1": ["current_worst_test_macro_f1", "curr_worst_test_macro_f1", "worst_test_macro_f1"],
    "worst_acc": ["current_worst_test_acc", "curr_worst_test_acc", "worst_test_acc"],
}
CLIENT_ALIASES = {
    "round": ["current_round", "curr_round", "round"],
    "client": ["client_id", "client", "cid"],
    "test_f1": ["test_macro_f1", "current_test_macro_f1"],
}


def find_column(frame: pd.DataFrame, aliases: Sequence[str]) -> Optional[str]:
    lowered = {str(value).lower(): value for value in frame.columns}
    for alias in aliases:
        if alias.lower() in lowered:
            return str(lowered[alias.lower()])
    return None


def normalized_auc(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    if len(values) == 0:
        return math.nan
    if len(values) == 1:
        return float(values[0])
    return float(np.trapz(values) / (len(values) - 1))


def infer(path: Path) -> Tuple[str, int, str]:
    lower = path.name.lower()
    scenario = "cross10" if "cross10" in lower else "sm7" if "sm7" in lower else "unknown"
    match = re.search(r"_seed_(\d+)$", lower)
    seed = int(match.group(1)) if match else -1
    arm = next(
        (
            value
            for value in ("global_sparse", "sparse_order", "client_gate", "global", "full")
            if f"_{value}_" in f"_{lower}_"
        ),
        "unknown",
    )
    return scenario, seed, arm


def selected_client_values(path: Path, selected_round: int) -> Dict[int, float]:
    client_path = path / "client_metrics.csv"
    if not client_path.is_file():
        return {}
    frame = pd.read_csv(client_path)
    columns = {key: find_column(frame, aliases) for key, aliases in CLIENT_ALIASES.items()}
    if any(columns[key] is None for key in columns):
        return {}
    work = pd.DataFrame(
        {key: pd.to_numeric(frame[value], errors="coerce") for key, value in columns.items()}
    ).dropna()
    work = work[work["round"] == float(selected_round)]
    return {int(row.client): float(row.test_f1) for row in work.itertuples()}


def summarize(path: Path) -> Dict[str, object]:
    scenario, seed, arm = infer(path)
    frame = pd.read_csv(path / "metrics.csv")
    columns = {key: find_column(frame, aliases) for key, aliases in ALIASES.items()}
    if columns["round"] is None or columns["val_f1"] is None:
        raise KeyError(f"Cannot resolve metrics columns in {path}")
    work = pd.DataFrame(
        {
            key: pd.to_numeric(frame[value], errors="coerce") if value is not None else np.nan
            for key, value in columns.items()
        }
    ).dropna(subset=["round", "val_f1"])
    selected = work.sort_values(
        ["val_f1", "val_acc", "round"],
        ascending=[False, False, True],
        na_position="last",
    ).iloc[0]
    selected_round = int(selected["round"])
    output: Dict[str, object] = {
        "run_name": path.name,
        "result_dir": str(path),
        "scenario": scenario,
        "seed": seed,
        "arm": arm,
        "selected_round": selected_round,
        "selected_val_macro_f1": float(selected["val_f1"]),
        "val_macro_f1_auc": normalized_auc(work["val_f1"]),
        "selected_client_test_f1": selected_client_values(path, selected_round),
    }
    for key in ("test_f1", "test_acc", "worst_f1", "worst_acc"):
        output[f"selected_{key}"] = float(selected[key]) if pd.notna(selected[key]) else math.nan

    selection_path = path / "sos_mask_selection.csv"
    if selection_path.is_file():
        selection = pd.read_csv(selection_path)
        output["mean_deployed_active_orders"] = float(
            pd.to_numeric(selection["deployed_active_orders"], errors="coerce").mean()
        )
        output["mask_unique_count"] = int(selection["deployed_mask_id"].nunique())
        output["sos_acceptance_rate"] = float(
            pd.to_numeric(selection["accepted"], errors="coerce").mean()
        )
    else:
        output["mean_deployed_active_orders"] = math.nan
        output["mask_unique_count"] = 0
        output["sos_acceptance_rate"] = math.nan
    return output


def expand(patterns: Sequence[str], output_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        for item in glob.glob(pattern):
            path = Path(item)
            if path.resolve() != output_dir.resolve() and (path / "metrics.csv").is_file():
                paths.append(path)
    return sorted(set(paths))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("results/sos_analysis"))
    parser.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    args = parser.parse_args()
    paths = expand(args.patterns, args.output_dir)
    if not paths:
        raise SystemExit("No SOS result directories found")

    rows = [summarize(path) for path in paths]
    client_maps = {
        (row["scenario"], row["seed"], row["arm"]): row.pop("selected_client_test_f1")
        for row in rows
    }
    frame = pd.DataFrame(rows)
    numeric = [
        "val_macro_f1_auc",
        "selected_test_f1",
        "selected_test_acc",
        "selected_worst_f1",
        "selected_worst_acc",
        "mean_deployed_active_orders",
        "mask_unique_count",
        "sos_acceptance_rate",
    ]
    agg = {column: ["mean", "std"] for column in numeric if column in frame}
    summary = frame.groupby(["scenario", "arm"], dropna=False).agg(agg)
    summary.columns = ["_".join(value) for value in summary.columns]
    summary = summary.reset_index()

    paired_rows: List[Dict[str, object]] = []
    for (scenario, seed), group in frame.groupby(["scenario", "seed"]):
        baseline = group[group["arm"] == "full"]
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        base_clients = client_maps.get((scenario, int(seed), "full"), {})
        for _, current in group[group["arm"] != "full"].iterrows():
            row: Dict[str, object] = {
                "scenario": scenario,
                "seed": int(seed),
                "arm": current["arm"],
            }
            for metric in (
                "val_macro_f1_auc",
                "selected_test_f1",
                "selected_test_acc",
                "selected_worst_f1",
                "selected_worst_acc",
            ):
                row[f"delta_{metric}"] = float(current[metric] - base[metric])
            current_clients = client_maps.get((scenario, int(seed), current["arm"]), {})
            common = sorted(set(base_clients) & set(current_clients))
            deltas = [current_clients[index] - base_clients[index] for index in common]
            row["paired_client_count"] = len(deltas)
            row["positive_client_rate"] = float(np.mean(np.asarray(deltas) > 0.0)) if deltas else math.nan
            row["client_test_f1_delta_mean"] = float(np.mean(deltas)) if deltas else math.nan
            row["mean_deployed_active_orders"] = current.get("mean_deployed_active_orders", math.nan)
            row["mask_unique_count"] = current.get("mask_unique_count", 0)
            paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)

    sparse = paired[paired["arm"] == "sparse_order"].copy()
    if sparse.empty:
        decision = "INCONCLUSIVE_MISSING_SPARSE_ORDER"
    else:
        mean_test = float(sparse["delta_selected_test_f1"].mean())
        mean_auc = float(sparse["delta_val_macro_f1_auc"].mean())
        mean_worst = float(sparse["delta_selected_worst_f1"].mean())
        positive_clients = float(sparse["positive_client_rate"].mean())
        scenario_means = sparse.groupby("scenario")["delta_selected_test_f1"].mean()
        positive_scenarios = int((scenario_means >= 0.005).sum())
        nondegraded_scenarios = int((scenario_means >= -0.005).sum())
        client_gate = paired[paired["arm"] == "client_gate"]
        global_sparse = paired[paired["arm"] == "global_sparse"]
        beats_client_gate = client_gate.empty or mean_test > float(client_gate["delta_selected_test_f1"].mean())
        beats_global_sparse = global_sparse.empty or mean_test > float(global_sparse["delta_selected_test_f1"].mean())
        active_mean = float(sparse["mean_deployed_active_orders"].mean())
        if (
            mean_test >= 0.005
            and mean_auc >= -0.005
            and mean_worst >= -0.005
            and positive_clients >= 0.40
            and positive_scenarios >= 1
            and nondegraded_scenarios >= 2
            and beats_client_gate
            and beats_global_sparse
            and 1.0 <= active_mean <= 3.0
        ):
            decision = "PROCEED_SOS_TO_100R" if args.stage == "stage1" else "SOS_FINAL_EVIDENCE_READY"
        elif mean_test > 0.0 and args.stage == "stage1":
            decision = "EXTEND_SOS_STAGE1"
        else:
            decision = "STOP_SOS_NO_STABLE_ADVANTAGE"
    go_no_go = pd.DataFrame([{"decision": decision}])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "sos_run_summary.csv", index=False)
    summary.to_csv(args.output_dir / "sos_scenario_arm_summary.csv", index=False)
    paired.to_csv(args.output_dir / "sos_paired_vs_full.csv", index=False)
    go_no_go.to_csv(args.output_dir / "sos_go_nogo.csv", index=False)

    print("\n=== SOS PAIRED VS FULL ===")
    print(paired.to_string(index=False))
    print("\n=== SOS GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
