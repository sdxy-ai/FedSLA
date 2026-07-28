#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def write_run(root: Path, scenario: str, tau: float, vals: list[float]) -> Path:
    path = root / f"{scenario}_tau{tau:g}"
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"scenario": scenario, "seed": 0, "tau_weight": tau}),
        encoding="utf-8",
    )
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "round", "mean_val_macro_f1", "mean_test_macro_f1",
                "worst_test_macro_f1",
            ],
        )
        writer.writeheader()
        for round_index, val in enumerate(vals):
            writer.writerow({
                "round": round_index,
                "mean_val_macro_f1": val,
                "mean_test_macro_f1": val - 0.01,
                "worst_test_macro_f1": val - 0.10,
            })
    (path / "run_complete.json").write_text("{}", encoding="utf-8")
    return path


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    analyzer = repo / "scripts" / "analyze_fedssp_xn_tau_screen.py"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        candidates = []
        baselines = []
        for scenario in ("mix6", "mix10"):
            candidates.append(write_run(root, scenario, 1.0, [0.50, 0.52]))
            candidates.append(write_run(root, scenario, 10.0, [0.50, 0.54]))
            baselines.append(write_run(root, scenario, 100.0, [0.50, 0.53]))
        out = root / "analysis"
        command = [
            sys.executable, str(analyzer),
            "--candidates", *[str(path) for path in candidates],
            "--tau100", *[str(path) for path in baselines],
            "--horizon", "100",
            "--minimum-val-gain", "0.003",
            "--maximum-selected-round-exclusive", "95",
            "--output-dir", str(out),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        decisions = json.loads((out / "fedssp_tau_decision.json").read_text())
        assert decisions["mix6"]["selected_tau"] == 10.0
        assert decisions["mix10"]["selected_tau"] == 10.0
        assert (out / "selected_tau_mix6.txt").read_text().strip() == "10"
        assert (out / "selected_tau_mix10.txt").read_text().strip() == "10"
    print("[FEDSSP-XN TAU SCREEN TEST PASS]")


if __name__ == "__main__":
    main()
