#!/usr/bin/env python3
"""Real-data CPU lockstep: task_power=0 must equal SCR-v1 exactly."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path.cwd()


def run_command(command: List[str]) -> None:
    subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=True,
    )


def compare_csv(
    left_path: Path,
    right_path: Path,
    columns: Iterable[str],
) -> float:
    left = pd.read_csv(left_path)
    right = pd.read_csv(right_path)
    if len(left) != len(right):
        raise AssertionError(
            f"row count differs: {left_path} vs {right_path}"
        )
    maximum = 0.0
    for column in columns:
        if column not in left or column not in right:
            raise AssertionError(f"Missing common column: {column}")
        left_values = left[column]
        right_values = right[column]
        if pd.api.types.is_numeric_dtype(left_values):
            difference = np.abs(
                left_values.to_numpy(dtype=float)
                - right_values.to_numpy(dtype=float)
            )
            finite = difference[np.isfinite(difference)]
            current = float(finite.max()) if finite.size else 0.0
            maximum = max(maximum, current)
        else:
            if not left_values.astype(str).equals(
                right_values.astype(str)
            ):
                raise AssertionError(
                    f"text column differs: {column}"
                )
    return maximum


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="mix6")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--structure-temperature", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--scr-mix", type=float, default=0.5)
    parser.add_argument(
        "--result-root",
        default="results",
    )
    arguments = parser.parse_args()

    result_root = Path(arguments.result_root)
    v1_name = (
        f"scr_v2_lockstep_v1_{arguments.scenario}_"
        f"{arguments.rounds}r_seed_{arguments.seed}"
    )
    v2_name = (
        f"scr_v2_lockstep_v2_{arguments.scenario}_"
        f"{arguments.rounds}r_seed_{arguments.seed}"
    )
    for name in [v1_name, v2_name]:
        path = result_root / name
        if path.exists():
            shutil.rmtree(path)

    common = [
        "--result-root",
        str(result_root),
        "--data-root",
        "./data/fedsla_xn",
        "--scenario",
        arguments.scenario,
        "--seed",
        str(arguments.seed),
        "--rounds",
        str(arguments.rounds),
        "--use-cuda",
        "0",
        "--gpu",
        "0",
        "--force",
        "0",
        "--hidden-dim",
        "64",
        "--num-layers",
        "2",
        "--order-count",
        "5",
        "--dropout",
        "0.5",
        "--local-epochs",
        "5",
        "--local-lr",
        "0.01",
        "--weight-decay",
        "0.0005",
        "--adapter-rank",
        "1",
        "--adapter-epochs",
        "2",
        "--adapter-lr",
        "0.01",
        "--adapter-weight-decay",
        "0.0001",
        "--adapter-train-gamma",
        "1",
        "--adapter-gamma",
        "1",
        "--spectral-degree",
        "16",
        "--spectral-bands",
        "8",
        "--spectral-probes",
        "8",
        "--spectral-seed",
        "20260726",
        "--spectral-temperature",
        str(arguments.structure_temperature),
        "--spectral-topk",
        str(arguments.topk),
        "--scr-mix",
        str(arguments.scr_mix),
        "--gate-enabled",
        "1",
        "--gate-warmup",
        "0",
        "--gate-delta",
        "0.05",
        "--gate-min-gain",
        "0",
        "--gate-bootstrap-samples",
        "200",
        "--gate-loss-clip",
        "2",
        "--gate-f1-tolerance",
        "0",
    ]

    run_command(
        [
            sys.executable,
            "scripts/run_fedsla_scr.py",
            "--exp-name",
            v1_name,
            *common,
        ]
    )
    run_command(
        [
            sys.executable,
            "scripts/run_fedsla_scr_v2.py",
            "--exp-name",
            v2_name,
            *common,
            "--task-power",
            "0",
            "--task-ema",
            "0.8",
            "--task-temperature-scale",
            "1",
        ]
    )

    v1 = result_root / v1_name
    v2 = result_root / v2_name
    maximum = 0.0
    maximum = max(
        maximum,
        compare_csv(
            v1 / "metrics.csv",
            v2 / "metrics.csv",
            [
                "round",
                "mean_val_macro_f1",
                "mean_test_macro_f1",
                "worst_test_macro_f1",
                "mean_client_adapter_gain",
                "gate_accept_rate",
                "mean_gate_lcb",
                "mean_candidate_test_gain_diagnostic",
                "false_accept_rate_diagnostic",
                "false_reject_rate_diagnostic",
                "mean_self_weight",
                "mean_effective_neighbors",
                "mean_route_entropy",
                "mean_positive_edge_count",
            ],
        ),
    )
    maximum = max(
        maximum,
        compare_csv(
            v1 / "client_metrics.csv",
            v2 / "client_metrics.csv",
            [
                "round",
                "client_id",
                "dataset",
                "gate_accepted",
                "gate_calibration_lcb",
                "gate_test_gain_diagnostic",
                "base_val_macro_f1",
                "val_macro_f1",
                "val_macro_f1_gain",
                "base_test_macro_f1",
                "test_macro_f1",
                "test_macro_f1_gain",
                "test_accuracy",
            ],
        ),
    )
    maximum = max(
        maximum,
        compare_csv(
            v1 / "gate_decisions.csv",
            v2 / "gate_decisions.csv",
            [
                "round",
                "client_id",
                "dataset",
                "decision",
                "accepted",
                "calibration_lcb",
                "calibration_mean_loss_gain",
                "calibration_gain_std",
                "calibration_n",
                "global_calibration_macro_f1",
                "candidate_calibration_macro_f1",
                "candidate_test_macro_f1_gain_diagnostic",
            ],
        ),
    )

    print("=" * 80)
    print("FedSLA-SCR-v2 -> SCR-v1 lockstep")
    print(
        f"scenario={arguments.scenario} "
        f"seed={arguments.seed} rounds={arguments.rounds}"
    )
    print(f"max_metric_diff={maximum:.9g}")
    if maximum != 0.0:
        raise SystemExit("[LOCKSTEP FAIL]")
    print(
        "[LOCKSTEP PASS] task_power=0 exactly equals "
        "structure-only FedSLA-SCR-v1"
    )


if __name__ == "__main__":
    main()
