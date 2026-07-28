#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def expand(patterns: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        paths.extend(Path(item).resolve() for item in glob.glob(pattern))
    unique = sorted({path for path in paths if path.is_dir()})
    return [
        path
        for path in unique
        if (path / "metrics.csv").is_file()
        and (path / "client_metrics.csv").is_file()
        and (path / "run_complete.json").is_file()
    ]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scenario_from_config(path: Path) -> str:
    return str(json.loads((path / "config.json").read_text())["scenario"])


def seed_from_config(path: Path) -> int:
    return int(json.loads((path / "config.json").read_text())["seed"])


def selected_run(path: Path, method: str) -> Dict[str, object]:
    metrics = read_csv(path / "metrics.csv")
    selected = max(
        metrics,
        key=lambda row: (
            float(row["mean_val_macro_f1"]),
            -int(float(row["round"])),
        ),
    )
    selected_round = int(float(selected["round"]))
    clients = [
        row
        for row in read_csv(path / "client_metrics.csv")
        if int(float(row["round"])) == selected_round
    ]
    if not clients:
        raise RuntimeError(f"No selected-round client rows in {path}")
    config = json.loads((path / "config.json").read_text())
    return {
        "path": str(path),
        "scenario": scenario_from_config(path),
        "seed": seed_from_config(path),
        "method": method,
        "selected_round": selected_round,
        "selected_val_macro_f1": float(selected["mean_val_macro_f1"]),
        "test_macro_f1": float(selected["mean_test_macro_f1"]),
        "worst_test_macro_f1": float(selected["worst_test_macro_f1"]),
        "clients": clients,
        "shared_params": int(
            config.get("shared_parameter_count", config.get("shared_core_params", 0))
        ),
        "method_private_params": int(
            config.get(
                "method_private_parameter_count_client0",
                config.get("private_adapter_params", 0),
            )
        ),
        "mandatory_private_shell_params": (
            int(config["mandatory_private_shell_params_client0"])
            if "mandatory_private_shell_params_client0" in config
            else None
        ),
        "private_total_params": (
            int(config["private_parameter_count_client0"])
            if "private_parameter_count_client0" in config
            else None
        ),
        "upload_params": int(
            config.get("upload_parameter_count", config.get("shared_core_params", 0))
        ),
    }


def mean_std(values: Iterable[float]) -> Tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1) if array.size > 1 else 0.0)


def bootstrap_ci(values: Sequence[float], samples: int, seed: int) -> Tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 1:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(int(samples), array.size), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fedssp", nargs="+", required=True)
    parser.add_argument("--fedsla", nargs="+", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260727)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fedssp_runs = [selected_run(path, "FedSSP-XN (adapted)") for path in expand(args.fedssp)]
    fedsla_runs = [selected_run(path, "FedSLA-XN") for path in expand(args.fedsla)]
    if not fedssp_runs or not fedsla_runs:
        raise RuntimeError("Missing complete FedSSP-XN or FedSLA-XN runs")

    all_runs = fedssp_runs + fedsla_runs
    summary_rows: List[Dict[str, object]] = []
    for scenario in sorted({str(run["scenario"]) for run in all_runs}):
        for method in ["FedSSP-XN (adapted)", "FedSLA-XN"]:
            subset = [
                run for run in all_runs
                if run["scenario"] == scenario and run["method"] == method
            ]
            if not subset:
                continue
            test_mean, test_std = mean_std(float(run["test_macro_f1"]) for run in subset)
            worst_mean, worst_std = mean_std(float(run["worst_test_macro_f1"]) for run in subset)
            summary_rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "seed_count": len(subset),
                    "mean_test_macro_f1": test_mean,
                    "std_test_macro_f1": test_std,
                    "mean_worst_test_macro_f1": worst_mean,
                    "std_worst_test_macro_f1": worst_std,
                    "mean_selected_round": float(np.mean([run["selected_round"] for run in subset])),
                    "shared_params": int(subset[0]["shared_params"]),
                    "method_private_params_client0": int(subset[0]["method_private_params"]),
                    "mandatory_private_shell_params_client0": subset[0]["mandatory_private_shell_params"],
                    "private_total_params_client0": subset[0]["private_total_params"],
                    "upload_params_per_round": int(subset[0]["upload_params"]),
                }
            )

    paired_rows: List[Dict[str, object]] = []
    seed_rows: List[Dict[str, object]] = []
    client_rows: List[Dict[str, object]] = []
    for scenario in sorted({str(run["scenario"]) for run in all_runs}):
        fedssp_map = {
            int(run["seed"]): run for run in fedssp_runs if run["scenario"] == scenario
        }
        fedsla_map = {
            int(run["seed"]): run for run in fedsla_runs if run["scenario"] == scenario
        }
        seeds = sorted(set(fedssp_map) & set(fedsla_map))
        gains = []
        worst_gains = []
        for seed in seeds:
            left = fedssp_map[seed]
            right = fedsla_map[seed]
            gain = float(left["test_macro_f1"]) - float(right["test_macro_f1"])
            worst_gain = float(left["worst_test_macro_f1"]) - float(right["worst_test_macro_f1"])
            gains.append(gain)
            worst_gains.append(worst_gain)
            seed_rows.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "fedssp_test_macro_f1": left["test_macro_f1"],
                    "fedsla_test_macro_f1": right["test_macro_f1"],
                    "gain_fedssp_minus_fedsla": gain,
                    "fedssp_worst_test_macro_f1": left["worst_test_macro_f1"],
                    "fedsla_worst_test_macro_f1": right["worst_test_macro_f1"],
                    "worst_gain": worst_gain,
                }
            )
            left_clients = {int(float(row["client_id"])): row for row in left["clients"]}
            right_clients = {int(float(row["client_id"])): row for row in right["clients"]}
            for client_id in sorted(set(left_clients) & set(right_clients)):
                lrow, rrow = left_clients[client_id], right_clients[client_id]
                client_rows.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "client_id": client_id,
                        "dataset": lrow["dataset"],
                        "fedssp_test_macro_f1": float(lrow["test_macro_f1"]),
                        "fedsla_test_macro_f1": float(rrow["test_macro_f1"]),
                        "gain_fedssp_minus_fedsla": float(lrow["test_macro_f1"]) - float(rrow["test_macro_f1"]),
                    }
                )
        low, high = bootstrap_ci(gains, args.bootstrap_samples, args.bootstrap_seed)
        mean_gain, std_gain = mean_std(gains)
        paired_rows.append(
            {
                "scenario": scenario,
                "comparison": "FedSSP-XN(adapted) - FedSLA-XN",
                "seed_count": len(seeds),
                "mean_gain": mean_gain,
                "std_gain": std_gain,
                "positive_seed_count": sum(value > 0 for value in gains),
                "ci95_low": low,
                "ci95_high": high,
                "mean_worst_gain": float(np.mean(worst_gains)),
                "positive_worst_seed_count": sum(value > 0 for value in worst_gains),
            }
        )

    write_csv(output / "fedssp_xn_method_summary.csv", summary_rows)
    write_csv(output / "fedssp_xn_paired_comparison.csv", paired_rows)
    write_csv(output / "fedssp_xn_seed_paired.csv", seed_rows)
    write_csv(output / "fedssp_xn_client_paired.csv", client_rows)
    (output / "fedssp_xn_analysis.json").write_text(
        json.dumps(
            {"method_summary": summary_rows, "paired_comparison": paired_rows},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print("=== METHOD SUMMARY ===")
    for row in summary_rows:
        print(row)
    print("=== PAIRED COMPARISON ===")
    for row in paired_rows:
        print(row)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
