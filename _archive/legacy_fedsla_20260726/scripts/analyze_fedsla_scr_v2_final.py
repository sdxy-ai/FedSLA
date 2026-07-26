#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


EXPECTED = {
    "v2": "fedsla_scr_v2",
    "v1": "fedsla_scr",
    "fedsla": "always",
}


def discover(patterns: Sequence[str]) -> List[Path]:
    roots = set()
    for pattern in patterns:
        for raw in glob.glob(pattern):
            path = Path(raw)
            if (
                path.is_dir()
                and (path / "config.json").is_file()
                and (path / "metrics.csv").is_file()
                and (path / "client_metrics.csv").is_file()
            ):
                roots.add(path.resolve())
    return sorted(roots)


def load_group(
    patterns: Sequence[str],
    *,
    expected_method: str,
    label: str,
) -> Dict[Tuple[str, int], Dict[str, object]]:
    output: Dict[Tuple[str, int], Dict[str, object]] = {}
    for root in discover(patterns):
        config = json.loads(
            (root / "config.json").read_text(
                encoding="utf-8"
            )
        )
        if str(config.get("method")) != expected_method:
            continue
        metrics = pd.read_csv(root / "metrics.csv")
        clients = pd.read_csv(root / "client_metrics.csv")
        best = metrics.sort_values(
            ["mean_val_macro_f1", "round"],
            ascending=[False, True],
        ).iloc[0]
        selected_round = int(best["round"])
        endpoint = clients[
            clients["round"] == selected_round
        ].copy()
        key = (str(config["scenario"]), int(config["seed"]))
        if key in output:
            raise RuntimeError(f"Duplicate {label} run: {key}")
        output[key] = {
            "run_dir": str(root),
            "label": label,
            "scenario": key[0],
            "seed": key[1],
            "selected_round": selected_round,
            "selected_val": float(
                best["mean_val_macro_f1"]
            ),
            "test": float(endpoint.test_macro_f1.mean()),
            "worst": float(endpoint.test_macro_f1.min()),
            "clients": endpoint,
            "gate_accept_rate": float(
                best.get("gate_accept_rate", 0.0)
            ),
            "false_accept_rate_diagnostic": float(
                best.get(
                    "false_accept_rate_diagnostic",
                    0.0,
                )
            ),
            "task_active": float(
                best.get("task_active", 0.0)
            ),
            "median_task_jsd": float(
                best.get("median_task_jsd", 0.0)
            ),
            "route_l1": float(
                best.get(
                    "mean_route_l1_from_structure",
                    0.0,
                )
            ),
        }
    if not output:
        raise RuntimeError(f"No runs for {label}")
    return output


def bootstrap_ci(
    values: List[float],
    *,
    samples: int,
    seed: int,
) -> Tuple[float, float]:
    generator = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    estimates = np.empty(samples)
    for index in range(samples):
        estimates[index] = generator.choice(
            array,
            size=len(array),
            replace=True,
        ).mean()
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", nargs="+", required=True)
    parser.add_argument("--v1", nargs="+", required=True)
    parser.add_argument("--fedsla", nargs="+", required=True)
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=20000,
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260726,
    )
    parser.add_argument(
        "--output-dir",
        default="results/fedsla_scr_v2_final_analysis",
    )
    arguments = parser.parse_args()

    groups = {
        "FedSLA-SCR-v2": load_group(
            arguments.v2,
            expected_method=EXPECTED["v2"],
            label="FedSLA-SCR-v2",
        ),
        "FedSLA-SCR-v1": load_group(
            arguments.v1,
            expected_method=EXPECTED["v1"],
            label="FedSLA-SCR-v1",
        ),
        "FedSLA-XN": load_group(
            arguments.fedsla,
            expected_method=EXPECTED["fedsla"],
            label="FedSLA-XN",
        ),
    }

    keys = set(groups["FedSLA-SCR-v2"])
    for label, group in groups.items():
        if set(group) != keys:
            raise RuntimeError(
                f"{label} keys differ: "
                f"missing={sorted(keys-set(group))}, "
                f"extra={sorted(set(group)-keys)}"
            )

    endpoint_rows = []
    summary_rows = []
    seed_rows = []
    client_rows = []
    comparison_rows = []

    scenarios = sorted({key[0] for key in keys})
    for label, group in groups.items():
        for key, run in sorted(group.items()):
            endpoint_rows.append(
                {
                    "scenario": key[0],
                    "seed": key[1],
                    "method": label,
                    "selected_round": run["selected_round"],
                    "selected_val_macro_f1": run["selected_val"],
                    "test_macro_f1": run["test"],
                    "worst_test_macro_f1": run["worst"],
                    "gate_accept_rate": run["gate_accept_rate"],
                    "false_accept_rate_diagnostic": run[
                        "false_accept_rate_diagnostic"
                    ],
                    "task_active": run["task_active"],
                    "median_task_jsd": run["median_task_jsd"],
                    "route_l1_from_structure": run["route_l1"],
                    "run_dir": run["run_dir"],
                }
            )

        for scenario in scenarios:
            runs = [
                run
                for key, run in group.items()
                if key[0] == scenario
            ]
            values = [float(run["test"]) for run in runs]
            worst_values = [
                float(run["worst"]) for run in runs
            ]
            summary_rows.append(
                {
                    "scenario": scenario,
                    "method": label,
                    "seed_count": len(runs),
                    "mean_test_macro_f1": float(np.mean(values)),
                    "std_test_macro_f1": float(
                        np.std(values, ddof=1)
                        if len(values) > 1
                        else 0.0
                    ),
                    "mean_worst_test_macro_f1": float(
                        np.mean(worst_values)
                    ),
                    "std_worst_test_macro_f1": float(
                        np.std(worst_values, ddof=1)
                        if len(worst_values) > 1
                        else 0.0
                    ),
                    "mean_selected_round": float(
                        np.mean(
                            [
                                run["selected_round"]
                                for run in runs
                            ]
                        )
                    ),
                    "mean_gate_accept_rate": float(
                        np.mean(
                            [
                                run["gate_accept_rate"]
                                for run in runs
                            ]
                        )
                    ),
                    "mean_route_l1_from_structure": float(
                        np.mean(
                            [run["route_l1"] for run in runs]
                        )
                    ),
                }
            )

    for baseline in ["FedSLA-SCR-v1", "FedSLA-XN"]:
        for scenario in scenarios:
            gains: List[float] = []
            worst_gains: List[float] = []
            for key in sorted(
                key for key in keys if key[0] == scenario
            ):
                v2 = groups["FedSLA-SCR-v2"][key]
                other = groups[baseline][key]
                gain = float(v2["test"]) - float(other["test"])
                worst_gain = (
                    float(v2["worst"])
                    - float(other["worst"])
                )
                gains.append(gain)
                worst_gains.append(worst_gain)
                seed_rows.append(
                    {
                        "scenario": scenario,
                        "seed": key[1],
                        "comparison": (
                            f"FedSLA-SCR-v2 - {baseline}"
                        ),
                        "gain": gain,
                        "worst_gain": worst_gain,
                    }
                )

                v2_clients = {
                    int(row.client_id): row
                    for _, row in v2["clients"].iterrows()
                }
                baseline_clients = {
                    int(row.client_id): row
                    for _, row in other["clients"].iterrows()
                }
                if set(v2_clients) != set(baseline_clients):
                    raise RuntimeError(
                        f"Client mismatch for {key}"
                    )
                for client_id in sorted(v2_clients):
                    left = v2_clients[client_id]
                    right = baseline_clients[client_id]
                    client_rows.append(
                        {
                            "scenario": scenario,
                            "seed": key[1],
                            "client_id": client_id,
                            "dataset": left.dataset,
                            "comparison": (
                                f"FedSLA-SCR-v2 - {baseline}"
                            ),
                            "gain": float(left.test_macro_f1)
                            - float(right.test_macro_f1),
                        }
                    )

            low, high = bootstrap_ci(
                gains,
                samples=arguments.bootstrap_samples,
                seed=arguments.bootstrap_seed,
            )
            comparison_rows.append(
                {
                    "scenario": scenario,
                    "comparison": (
                        f"FedSLA-SCR-v2 - {baseline}"
                    ),
                    "seed_count": len(gains),
                    "mean_gain": float(np.mean(gains)),
                    "std_gain": float(
                        np.std(gains, ddof=1)
                        if len(gains) > 1
                        else 0.0
                    ),
                    "positive_seed_count": sum(
                        gain > 0.0 for gain in gains
                    ),
                    "ci95_low": low,
                    "ci95_high": high,
                    "mean_worst_gain": float(
                        np.mean(worst_gains)
                    ),
                    "positive_worst_seed_count": sum(
                        gain > 0.0 for gain in worst_gains
                    ),
                }
            )

    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(endpoint_rows).to_csv(
        output / "fedsla_scr_v2_run_endpoints.csv",
        index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        output / "fedsla_scr_v2_method_summary.csv",
        index=False,
    )
    pd.DataFrame(comparison_rows).to_csv(
        output / "fedsla_scr_v2_paired_comparison.csv",
        index=False,
    )
    pd.DataFrame(seed_rows).to_csv(
        output / "fedsla_scr_v2_seed_paired.csv",
        index=False,
    )
    pd.DataFrame(client_rows).to_csv(
        output / "fedsla_scr_v2_client_paired.csv",
        index=False,
    )

    print("\n=== METHOD SUMMARY ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("\n=== PAIRED COMPARISONS ===")
    print(pd.DataFrame(comparison_rows).to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
