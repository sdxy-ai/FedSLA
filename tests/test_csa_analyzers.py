#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from typing import Optional
import tempfile
from pathlib import Path

import pandas as pd


def write_run(
    root: Path,
    name: str,
    *,
    holdout: str,
    seed: int,
    arm: str,
    shots: str,
    final_f1: float,
    initial_f1: Optional[float] = None,
    nearest: str = "",
    selected: str = "",
) -> None:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    row = {
        "holdout": holdout,
        "target_dataset": holdout,
        "seed": seed,
        "arm": arm,
        "shots": shots,
        "support_graph_count": 20,
        "nearest_source": nearest,
        "nearest_descriptor_distance": 0.2,
        "selected_source": selected,
        "final_test_macro_f1": final_f1,
        "final_test_accuracy": final_f1 + 0.1,
        "final_val_macro_f1": final_f1 - 0.01,
        "final_val_accuracy": final_f1 + 0.09,
        "initial_test_macro_f1": (
            final_f1 if initial_f1 is None else initial_f1
        ),
        "initial_test_accuracy": final_f1 + 0.08,
    }
    pd.DataFrame([row]).to_csv(
        path / "coldstart_target_audit.csv",
        index=False,
    )


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        for holdout in ("A", "B", "C", "D"):
            for seed in (0, 1):
                write_run(
                    temp,
                    f"h_{holdout}_{seed}_g",
                    holdout=holdout,
                    seed=seed,
                    arm="global_head",
                    shots="all",
                    final_f1=0.40,
                )
                write_run(
                    temp,
                    f"h_{holdout}_{seed}_o",
                    holdout=holdout,
                    seed=seed,
                    arm="oracle_adapter",
                    shots="all",
                    final_f1=0.45,
                )
                for arm, value in (
                    ("zero_adapter", 0.40),
                    ("random_adapter", 0.405),
                    ("average_adapter", 0.41),
                    ("nearest_adapter", 0.43),
                    ("oracle_source", 0.45),
                ):
                    write_run(
                        temp,
                        f"t_{holdout}_{seed}_{arm}",
                        holdout=holdout,
                        seed=seed,
                        arm=arm,
                        shots="5",
                        final_f1=value,
                        initial_f1=value - 0.005,
                        nearest="S1",
                        selected=(
                            "S1"
                            if arm in {
                                "nearest_adapter",
                                "oracle_source",
                            }
                            else arm
                        ),
                    )

        headroom_out = temp / "headroom"
        subprocess.run(
            [
                sys.executable,
                str(
                    repo
                    / "scripts/analyze_coldstart_headroom.py"
                ),
                str(temp / "h_*"),
                "--output-dir",
                str(headroom_out),
            ],
            check=True,
        )
        decision = pd.read_csv(
            headroom_out / "csa_headroom_go_nogo.csv"
        ).iloc[0]["decision"]
        assert decision == "PROCEED_NEAREST_ADAPTER_AUDIT"

        transfer_out = temp / "transfer"
        subprocess.run(
            [
                sys.executable,
                str(
                    repo
                    / "scripts/analyze_nearest_adapter_transfer.py"
                ),
                str(temp / "t_*"),
                "--output-dir",
                str(transfer_out),
                "--primary-shots",
                "5",
            ],
            check=True,
        )
        decision = pd.read_csv(
            transfer_out / "csa_transfer_go_nogo.csv"
        ).iloc[0]["decision"]
        assert decision == "PROCEED_FEDSLA_META"

    print("PASS: CSA analyzers")


if __name__ == "__main__":
    main()
