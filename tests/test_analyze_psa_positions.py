#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
ANALYZER = REPO / "scripts/analyze_psa_positions.py"


def write_run(
    root: Path,
    *,
    dataset: str,
    seed: int,
    arm: str,
    test_f1: float,
    worst_f1: float,
) -> None:
    algorithm = (
        "hytg_sp_gin"
        if arm == "readout"
        else "hytg_sp_gin_psa"
    )
    path = root / (
        f"psa_stage0_{arm}_{dataset.lower()}_"
        f"{algorithm}_{arm}_30r_seed_{seed}"
    )
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "round": [0, 1, 2],
            "current_val_macro_f1": [0.50, 0.55, 0.54],
            "current_val_acc": [0.55, 0.60, 0.59],
            "current_test_macro_f1": [
                test_f1 - 0.01,
                test_f1,
                test_f1 - 0.005,
            ],
            "current_test_acc": [0.60, 0.62, 0.61],
            "current_worst_test_macro_f1": [
                worst_f1 - 0.01,
                worst_f1,
                worst_f1 - 0.005,
            ],
            "current_worst_test_acc": [0.50, 0.52, 0.51],
        }
    ).to_csv(path / "metrics.csv", index=False)

    rows = []
    for round_id in (0, 1, 2):
        for client_id in range(10):
            rows.append(
                {
                    "round": round_id,
                    "client_id": client_id,
                    "test_macro_f1": (
                        test_f1
                        + (0.01 if arm == "all" else 0.0)
                        + 0.0001 * client_id
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(
        path / "client_metrics.csv",
        index=False,
    )
    if arm == "all":
        pd.DataFrame(
            {
                "round": [1, 2],
                "client_id": [0, 0],
                "layer": [1, 1],
                "active": [1, 1],
                "residual_ratio": [0.05, 0.06],
                "shared_spectral_shift": [0.20, 0.20],
                "adapted_spectral_shift": [0.15, 0.14],
                "spectral_recovery": [0.05, 0.06],
            }
        ).to_csv(
            path / "psa_layer_diagnostics.csv",
            index=False,
        )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="psa_analyzer_") as value:
        root = Path(value)
        for dataset in ("PROTEINS", "DD"):
            for seed in (0, 1):
                write_run(
                    root,
                    dataset=dataset,
                    seed=seed,
                    arm="readout",
                    test_f1=0.60,
                    worst_f1=0.45,
                )
                write_run(
                    root,
                    dataset=dataset,
                    seed=seed,
                    arm="all",
                    test_f1=0.61,
                    worst_f1=0.46,
                )
        output = root / "analysis"
        subprocess.run(
            [
                sys.executable,
                str(ANALYZER),
                str(root / "psa_stage0_*"),
                "--output-dir",
                str(output),
                "--stage",
                "ablation",
            ],
            cwd=REPO,
            check=True,
        )
        decision = pd.read_csv(output / "psa_go_nogo.csv")
        actual = str(decision.iloc[0]["decision"])
        if actual != "PROCEED_PSA_TO_100R":
            raise AssertionError(actual)
        print("PASS: PSA analyzer synthetic paired test")


if __name__ == "__main__":
    main()
