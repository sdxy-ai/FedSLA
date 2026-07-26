#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def discover(patterns: Sequence[str]) -> List[Path]:
    result = set()
    for pattern in patterns:
        for raw in glob.glob(pattern):
            path = Path(raw)
            if (
                path.is_dir()
                and (path / "config.json").is_file()
                and (path / "gate_decisions.csv").is_file()
                and (path / "metrics.csv").is_file()
            ):
                result.add(path.resolve())
    return sorted(result)


def load_group(
    patterns: Sequence[str],
    *,
    expected_method: str,
    last_rounds: int,
) -> Dict[Tuple[str, int], Dict[str, float]]:
    output = {}
    for root in discover(patterns):
        config = json.loads(
            (root / "config.json").read_text(
                encoding="utf-8"
            )
        )
        if str(config.get("method")) != expected_method:
            continue
        metrics = pd.read_csv(root / "metrics.csv")
        gates = pd.read_csv(root / "gate_decisions.csv")
        selected = metrics.sort_values(
            ["mean_val_macro_f1", "round"],
            ascending=[False, True],
        ).iloc[0]
        selected_round = int(selected["round"])
        window = gates[
            gates["round"]
            >= max(0, selected_round - last_rounds + 1)
        ]
        eligible = window[
            window.decision.isin(
                ["safe_accept", "safe_reject"]
            )
        ]
        accepted = eligible[eligible.accepted == 1]
        rejected = eligible[eligible.accepted == 0]
        key = (str(config["scenario"]), int(config["seed"]))
        output[key] = {
            "selected_round": selected_round,
            "eligible_decisions": len(eligible),
            "accept_rate": (
                len(accepted) / len(eligible)
                if len(eligible)
                else 0.0
            ),
            "false_accept_rate_diagnostic": (
                (
                    accepted[
                        "candidate_test_macro_f1_gain_diagnostic"
                    ]
                    < 0.0
                ).mean()
                if len(accepted)
                else 0.0
            ),
            "false_reject_rate_diagnostic": (
                (
                    rejected[
                        "candidate_test_macro_f1_gain_diagnostic"
                    ]
                    > 0.0
                ).mean()
                if len(rejected)
                else 0.0
            ),
            "mean_accepted_test_gain_diagnostic": (
                accepted[
                    "candidate_test_macro_f1_gain_diagnostic"
                ].mean()
                if len(accepted)
                else 0.0
            ),
            "mean_rejected_test_gain_diagnostic": (
                rejected[
                    "candidate_test_macro_f1_gain_diagnostic"
                ].mean()
                if len(rejected)
                else 0.0
            ),
            "mean_lcb": (
                eligible["calibration_lcb"].mean()
                if len(eligible)
                else 0.0
            ),
        }
    if not output:
        raise RuntimeError(
            f"No runs for method={expected_method}"
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", nargs="+", required=True)
    parser.add_argument("--v1", nargs="+")
    parser.add_argument("--last-rounds", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        default="results/fedsla_scr_v2_safety_analysis",
    )
    arguments = parser.parse_args()

    v2 = load_group(
        arguments.v2,
        expected_method="fedsla_scr_v2",
        last_rounds=arguments.last_rounds,
    )
    v1 = (
        load_group(
            arguments.v1,
            expected_method="fedsla_scr",
            last_rounds=arguments.last_rounds,
        )
        if arguments.v1
        else None
    )
    if v1 is not None and set(v1) != set(v2):
        raise RuntimeError("v1/v2 run keys differ")

    seed_rows = []
    for key in sorted(v2):
        row = {
            "scenario": key[0],
            "seed": key[1],
            **{f"v2_{name}": value for name, value in v2[key].items()},
        }
        if v1 is not None:
            row.update(
                {
                    f"v1_{name}": value
                    for name, value in v1[key].items()
                }
            )
            row.update(
                {
                    "accept_rate_change": (
                        v2[key]["accept_rate"]
                        - v1[key]["accept_rate"]
                    ),
                    "false_accept_rate_change_diagnostic": (
                        v2[key][
                            "false_accept_rate_diagnostic"
                        ]
                        - v1[key][
                            "false_accept_rate_diagnostic"
                        ]
                    ),
                    "accepted_test_gain_change_diagnostic": (
                        v2[key][
                            "mean_accepted_test_gain_diagnostic"
                        ]
                        - v1[key][
                            "mean_accepted_test_gain_diagnostic"
                        ]
                    ),
                }
            )
        seed_rows.append(row)

    seed_frame = pd.DataFrame(seed_rows)
    summary = seed_frame.groupby(
        "scenario",
        as_index=False,
    ).mean(numeric_only=True)
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    seed_frame.to_csv(
        output / "fedsla_scr_v2_safety_seed.csv",
        index=False,
    )
    summary.to_csv(
        output / "fedsla_scr_v2_safety_summary.csv",
        index=False,
    )

    print("\n=== FEDSLA-SCR-V2 SAFETY ===")
    print(summary.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
