#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


def audit_fixture(root: Path) -> None:
    run = root / "sos_audit_sm7_hytg_sp_gin_sos_mask16_30r_seed_0"
    run.mkdir(parents=True)
    candidates = []
    crossfit = []
    selections = []
    for round_value in (5, 10):
        for client_id in range(4):
            chosen = 1 + client_id
            for split in ("fold_a", "fold_b"):
                for mask_id in range(16):
                    active = bin(int(mask_id)).count("1")
                    gamma = 0.0 if mask_id == 0 else 0.2
                    loss = 1.0 - (0.002 if mask_id == chosen else 0.0) + 0.00001 * active
                    candidates.append(
                        {
                            "round": round_value,
                            "client_id": client_id,
                            "split": split,
                            "mask_id": mask_id,
                            "mask_bits": format(mask_id, "04b")[::-1],
                            "active_orders": active,
                            "factor": 0.0 if mask_id == 0 else 1.0,
                            "gamma": gamma,
                            "loss": loss,
                            "macro_f1": 0.5,
                            "accuracy": 0.5,
                            "graph_count": 4,
                            "objective": loss + 0.0001 * active / 4,
                        }
                    )
            for selection_fold, evaluation_fold in (("fold_a", "fold_b"), ("fold_b", "fold_a")):
                crossfit.append(
                    {
                        "round": round_value,
                        "client_id": client_id,
                        "selection_fold": selection_fold,
                        "evaluation_fold": evaluation_fold,
                        "selected_mask_id": chosen,
                        "selected_mask_bits": format(chosen, "04b")[::-1],
                        "selected_active_orders": bin(int(chosen)).count("1"),
                        "selected_gamma": 0.2,
                        "selection_objective": 0.998,
                        "eval_selected_loss": 0.998,
                        "eval_selected_macro_f1": 0.51,
                        "eval_full_loss": 1.0,
                        "eval_full_macro_f1": 0.50,
                        "eval_off_loss": 1.001,
                        "eval_off_macro_f1": 0.49,
                        "loss_gain_vs_full": 0.002,
                        "macro_f1_gain_vs_full": 0.01,
                        "loss_gain_vs_off": 0.003,
                        "graph_count": 4,
                    }
                )
            selections.append(
                {
                    "round": round_value,
                    "client_id": client_id,
                    "selected_mask_id": 15,
                    "selected_mask_bits": "1111",
                    "selected_active_orders": 4,
                    "deployed_mask_id": 15,
                    "deployed_active_orders": 4,
                    "accepted": 1,
                }
            )
    pd.DataFrame(candidates).to_csv(run / "sos_mask_candidates.csv", index=False)
    pd.DataFrame(crossfit).to_csv(run / "sos_mask_crossfit.csv", index=False)
    pd.DataFrame(selections).to_csv(run / "sos_mask_selection.csv", index=False)


def result_fixture(root: Path) -> None:
    for arm, test_value in (("full", 0.60), ("sparse_order", 0.62), ("client_gate", 0.605), ("global_sparse", 0.61)):
        run = root / f"sos_stage1_sm7_hytg_sp_gin{'_sos' if arm != 'full' else ''}_{arm}_30r_seed_0"
        run.mkdir(parents=True)
        pd.DataFrame(
            {
                "round": [1, 2],
                "val_macro_f1": [0.50, 0.55],
                "val_acc": [0.55, 0.56],
                "test_macro_f1": [test_value - 0.01, test_value],
                "test_acc": [0.60, 0.61],
                "worst_test_macro_f1": [0.40, 0.41],
            }
        ).to_csv(run / "metrics.csv", index=False)
        pd.DataFrame(
            {
                "round": [2, 2],
                "client_id": [0, 1],
                "test_macro_f1": [test_value, test_value],
            }
        ).to_csv(run / "client_metrics.csv", index=False)
        if arm != "full":
            pd.DataFrame(
                {
                    "deployed_active_orders": [2, 2],
                    "deployed_mask_id": [3, 5],
                    "accepted": [1, 1],
                }
            ).to_csv(run / "sos_mask_selection.csv", index=False)


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as value:
        root = Path(value)
        audit_fixture(root)
        audit_out = root / "audit_out"
        subprocess.run(
            [
                sys.executable,
                str(repo / "scripts/analyze_sos_mask_audit.py"),
                str(root / "sos_audit_*"),
                "--output-dir",
                str(audit_out),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert (audit_out / "sos_mask_audit_go_nogo.csv").is_file()
        assert (audit_out / "sos_global_masks.csv").is_file()

        result_fixture(root)
        result_out = root / "result_out"
        subprocess.run(
            [
                sys.executable,
                str(repo / "scripts/analyze_sos_results.py"),
                str(root / "sos_stage1_*"),
                "--output-dir",
                str(result_out),
                "--stage",
                "stage1",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert (result_out / "sos_go_nogo.csv").is_file()
    print("PASS: SOS analyzers")


if __name__ == "__main__":
    main()
