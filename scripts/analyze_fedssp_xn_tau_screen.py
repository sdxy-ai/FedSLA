#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def expand(patterns: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        paths.extend(Path(item).resolve() for item in glob.glob(pattern))
    return sorted({
        path for path in paths
        if path.is_dir()
        and (path / "config.json").is_file()
        and (path / "metrics.csv").is_file()
        and (path / "run_complete.json").is_file()
    })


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


def tau_from_config(config: Dict[str, object]) -> float:
    return float(config.get("tau_weight", 100.0))


def selected_within_horizon(path: Path, horizon: int) -> Dict[str, object]:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    rows = [
        row for row in read_csv(path / "metrics.csv")
        if int(float(row["round"])) < int(horizon)
    ]
    if not rows:
        raise RuntimeError(f"No metric rows below horizon={horizon}: {path}")
    selected = max(
        rows,
        key=lambda row: (
            float(row["mean_val_macro_f1"]),
            -int(float(row["round"])),
        ),
    )
    return {
        "path": str(path),
        "scenario": str(config["scenario"]),
        "seed": int(config["seed"]),
        "tau_weight": tau_from_config(config),
        "selected_round": int(float(selected["round"])),
        "selected_val_macro_f1": float(selected["mean_val_macro_f1"]),
        "test_macro_f1_diagnostic": float(selected["mean_test_macro_f1"]),
        "worst_test_macro_f1_diagnostic": float(selected["worst_test_macro_f1"]),
        "horizon": int(horizon),
    }


def unique_by_scenario_tau(rows: Iterable[Dict[str, object]]) -> Dict[tuple, Dict[str, object]]:
    result: Dict[tuple, Dict[str, object]] = {}
    for row in rows:
        key = (str(row["scenario"]), float(row["tau_weight"]))
        if key in result:
            raise RuntimeError(
                f"Duplicate complete run for scenario={key[0]} tau={key[1]}: "
                f"{result[key]['path']} and {row['path']}"
            )
        result[key] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--tau100", nargs="+", required=True)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--minimum-val-gain", type=float, default=0.003)
    parser.add_argument("--maximum-selected-round-exclusive", type=int, default=95)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    candidate_paths = expand(args.candidates)
    tau100_paths = expand(args.tau100)
    rows = [selected_within_horizon(path, args.horizon) for path in candidate_paths]
    rows.extend(selected_within_horizon(path, args.horizon) for path in tau100_paths)
    indexed = unique_by_scenario_tau(rows)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    screen_rows: List[Dict[str, object]] = []
    decisions: Dict[str, Dict[str, object]] = {}

    for scenario in ("mix6", "mix10"):
        required = [(scenario, 1.0), (scenario, 10.0), (scenario, 100.0)]
        missing = [key for key in required if key not in indexed]
        if missing:
            raise RuntimeError(f"Missing screen inputs: {missing}")

        baseline = indexed[(scenario, 100.0)]
        alternatives = [indexed[(scenario, 1.0)], indexed[(scenario, 10.0)]]
        best_alt = max(
            alternatives,
            key=lambda row: (
                float(row["selected_val_macro_f1"]),
                float(row["tau_weight"]),
            ),
        )
        gain = (
            float(best_alt["selected_val_macro_f1"])
            - float(baseline["selected_val_macro_f1"])
        )
        early_enough = (
            int(best_alt["selected_round"])
            < int(args.maximum_selected_round_exclusive)
        )
        select_alt = gain >= float(args.minimum_val_gain) and early_enough
        selected = best_alt if select_alt else baseline
        reason = (
            "validation_gain_pass"
            if select_alt
            else (
                "late_peak_keep_tau100"
                if gain >= float(args.minimum_val_gain) and not early_enough
                else "insufficient_validation_gain_keep_tau100"
            )
        )

        for tau in (1.0, 10.0, 100.0):
            row = dict(indexed[(scenario, tau)])
            row.update({
                "val_gain_vs_tau100": (
                    float(row["selected_val_macro_f1"])
                    - float(baseline["selected_val_macro_f1"])
                ),
                "selected_for_final": int(float(selected["tau_weight"]) == tau),
            })
            screen_rows.append(row)

        decisions[scenario] = {
            "scenario": scenario,
            "selected_tau": float(selected["tau_weight"]),
            "decision": (
                f"SELECT_TAU_{float(selected['tau_weight']):g}"
                if float(selected["tau_weight"]) != 100.0
                else "KEEP_TAU_100"
            ),
            "reason": reason,
            "best_alternative_tau": float(best_alt["tau_weight"]),
            "best_alternative_val_gain_vs_tau100": gain,
            "best_alternative_selected_round": int(best_alt["selected_round"]),
            "tau100_val_macro_f1": float(baseline["selected_val_macro_f1"]),
            "selected_val_macro_f1": float(selected["selected_val_macro_f1"]),
            "horizon": int(args.horizon),
            "minimum_val_gain": float(args.minimum_val_gain),
            "maximum_selected_round_exclusive": int(
                args.maximum_selected_round_exclusive
            ),
            "decision_uses_validation_only": True,
            "selected_path": str(selected["path"]),
            "tau100_path": str(baseline["path"]),
        }
        (output / f"selected_tau_{scenario}.txt").write_text(
            f"{float(selected['tau_weight']):g}\n", encoding="utf-8"
        )

    write_csv(output / "fedssp_tau_screen.csv", screen_rows)
    write_csv(output / "fedssp_tau_decision.csv", list(decisions.values()))
    (output / "fedssp_tau_decision.json").write_text(
        json.dumps(decisions, indent=2, sort_keys=True), encoding="utf-8"
    )

    print("=== FEDSSP-XN MINIMAL TAU SCREEN ===")
    for row in screen_rows:
        print(
            f"{row['scenario']} tau={float(row['tau_weight']):g} "
            f"val={float(row['selected_val_macro_f1']):.6f} "
            f"gain_vs_100={float(row['val_gain_vs_tau100']):+.6f} "
            f"round={int(row['selected_round'])} "
            f"selected={bool(row['selected_for_final'])}"
        )
    print("=== DECISIONS ===")
    for scenario, decision in decisions.items():
        print(
            f"{scenario}: {decision['decision']} "
            f"selected_tau={decision['selected_tau']:g} "
            f"reason={decision['reason']}"
        )
    print(json.dumps(decisions, indent=2, sort_keys=True))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
