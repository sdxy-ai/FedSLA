#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def compare_csv(
    left_path: Path,
    right_path: Path,
    *,
    ignore_columns: set[str] | None = None,
) -> float:
    """Compare every actual output column except intentional metadata changes."""
    ignore = ignore_columns or set()
    left = pd.read_csv(left_path)
    right = pd.read_csv(right_path)

    if len(left) != len(right):
        raise AssertionError(
            f"row-count mismatch for {left_path.name}: "
            f"{len(left)} != {len(right)}"
        )

    left_columns = [column for column in left.columns if column not in ignore]
    right_columns = [column for column in right.columns if column not in ignore]

    if left_columns != right_columns:
        raise AssertionError(
            f"column mismatch for {left_path.name}\n"
            f"left={left_columns}\nright={right_columns}"
        )

    maximum_difference = 0.0

    for column in left_columns:
        left_series = left[column]
        right_series = right[column]

        if pd.api.types.is_numeric_dtype(left_series) and pd.api.types.is_numeric_dtype(
            right_series
        ):
            left_values = left_series.to_numpy(dtype=float)
            right_values = right_series.to_numpy(dtype=float)

            if not np.allclose(
                left_values,
                right_values,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            ):
                difference = np.abs(left_values - right_values)
                finite = difference[np.isfinite(difference)]
                local_maximum = float(finite.max()) if finite.size else float("inf")
                raise AssertionError(
                    f"numeric mismatch in {left_path.name}:{column}; "
                    f"max_diff={local_maximum}"
                )

            difference = np.abs(left_values - right_values)
            finite = difference[np.isfinite(difference)]
            if finite.size:
                maximum_difference = max(maximum_difference, float(finite.max()))
        else:
            left_values = left_series.fillna("<NA>").astype(str)
            right_values = right_series.fillna("<NA>").astype(str)
            if not left_values.equals(right_values):
                mismatch = np.flatnonzero(left_values.to_numpy() != right_values.to_numpy())
                row = int(mismatch[0]) if mismatch.size else -1
                raise AssertionError(
                    f"text mismatch in {left_path.name}:{column} at row={row}: "
                    f"{left_values.iloc[row]!r} != {right_values.iloc[row]!r}"
                )

    return maximum_difference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="mix6")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--result-root", default="results")
    args = parser.parse_args()

    base_name = f"prox_lockstep_base_{args.scenario}_{args.rounds}r_seed_{args.seed}"
    prox_name = f"prox_lockstep_mu0_{args.scenario}_{args.rounds}r_seed_{args.seed}"
    result_root = Path(args.result_root)

    for name in (base_name, prox_name):
        directory = result_root / name
        if directory.exists():
            shutil.rmtree(directory)

    common = [
        "--result-root", args.result_root,
        "--data-root", "./data/fedsla_xn",
        "--scenario", args.scenario,
        "--seed", str(args.seed),
        "--rounds", str(args.rounds),
        "--use-cuda", "0",
        "--gpu", "0",
        "--force", "0",
        "--hidden-dim", "64",
        "--num-layers", "2",
        "--order-count", "5",
        "--dropout", "0.5",
        "--local-epochs", "5",
        "--local-lr", "0.01",
        "--weight-decay", "0.0005",
        "--adapter-rank", "1",
        "--adapter-epochs", "2",
        "--adapter-lr", "0.01",
        "--adapter-weight-decay", "0.0001",
        "--adapter-train-gamma", "1",
    ]

    run([
        sys.executable,
        "scripts/run_fedsla_xn.py",
        "--exp-name", base_name,
        "--method", "always",
        *common,
    ])
    run([
        sys.executable,
        "scripts/run_fedsla_prox.py",
        "--exp-name", prox_name,
        *common,
        "--prox-mu", "0",
    ])

    maximum_difference = compare_csv(
        result_root / base_name / "metrics.csv",
        result_root / prox_name / "metrics.csv",
        ignore_columns={"method"},
    )
    maximum_difference = max(
        maximum_difference,
        compare_csv(
            result_root / base_name / "client_metrics.csv",
            result_root / prox_name / "client_metrics.csv",
            ignore_columns={"method"},
        ),
    )

    diagnostics_path = result_root / prox_name / "prox_diagnostics.csv"
    diagnostics = pd.read_csv(diagnostics_path)
    expected_rows = args.rounds * {"webkb3": 3, "twitch6": 6, "mix6": 6, "mix10": 10}[
        args.scenario
    ]
    if len(diagnostics) != expected_rows:
        raise AssertionError(
            f"prox diagnostic row mismatch: {len(diagnostics)} != {expected_rows}"
        )
    if not (diagnostics["delegated_exact_base"].astype(int) == 1).all():
        raise AssertionError("mu=0 did not delegate every base update")
    if not (diagnostics["prox_mu"].astype(float) == 0.0).all():
        raise AssertionError("mu=0 diagnostics contain a nonzero coefficient")

    print(f"max_metric_diff={maximum_difference:.9g}")
    print("[FEDSLA-PROX LOCKSTEP PASS] mu=0 exactly equals FedSLA-XN always")


if __name__ == "__main__":
    main()
