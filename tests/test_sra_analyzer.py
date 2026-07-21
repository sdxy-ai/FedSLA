from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


script = Path("scripts/analyze_sra_headroom.py")
spec = importlib.util.spec_from_file_location(
    "analyze_sra_headroom",
    script,
)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def fake_run(
    scenario,
    pattern,
    seed,
    rate,
    restore,
    val,
    test,
    client_tests,
    client_vals,
):
    clients = pd.DataFrame(
        {
            "client_id": [0, 1],
            "dataset": ["A", "B"],
            "val_macro_f1": client_vals,
            "test_macro_f1": client_tests,
            "num_samples": [10, 10],
            "pattern_resolved": [pattern, pattern],
            "actual_corruption_rate": [rate, rate],
            "actual_restore_fraction": [
                restore, restore
            ],
            "corruption_operator_gap_mean": [0.4, 0.4],
            "final_operator_gap_mean": [
                0.4 * (1 - restore),
                0.4 * (1 - restore),
            ],
            "operator_gap_recovered_fraction_mean": [
                restore, restore
            ],
        }
    )
    return {
        "run_dir": "synthetic",
        "scenario": scenario,
        "pattern": pattern,
        "seed": seed,
        "corruption_rate": rate,
        "restore_fraction": restore,
        "selected_round": 1,
        "val_macro_f1": val,
        "test_macro_f1": test,
        "operator_gap_mean": 0.4 * (1 - restore),
        "operator_recovered_mean": restore,
        "clients": clients,
    }


runs = [
    fake_run(
        "s", "clean", 0, 0.0, 0.0,
        0.80, 0.80, [0.80, 0.80], [0.80, 0.80]
    ),
    fake_run(
        "s", "mixed", 0, 0.3, 0.0,
        0.70, 0.70, [0.70, 0.70], [0.70, 0.70]
    ),
    fake_run(
        "s", "mixed", 0, 0.3, 0.25,
        0.74, 0.74, [0.78, 0.70], [0.79, 0.70]
    ),
    fake_run(
        "s", "mixed", 0, 0.3, 0.75,
        0.76, 0.76, [0.70, 0.82], [0.70, 0.83]
    ),
]

groups, clients = module.build_analysis(runs)
assert len(groups) == 1
row = groups.iloc[0]
assert row["corruption_gap"] > 0.09
assert row["personalized_restore_test_macro_f1"] > 0.79
assert row["personalized_vs_global"] > 0.03
assert row["personalized_unique_budgets"] == 2
assert len(clients) == 2

print("PASS: SRA analyzer personalized/global budget selection")
