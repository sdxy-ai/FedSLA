#!/usr/bin/env python3
"""Pre-registered fast Go/No-Go analysis for FedSLA-SCR-v2.

Selection and the Go/No-Go decision use validation Macro-F1 only. Test columns
are emitted as diagnostics and are never used by the decision rule.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


EXPECTED_METHODS = {
    "v2": "fedsla_scr_v2",
    "v1": "fedsla_scr",
    "fedsla": "always",
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        return list(csv.DictReader(handle))


def discover(patterns: Sequence[str]) -> List[Path]:
    result = set()
    for pattern in patterns:
        for raw in glob.glob(pattern):
            path = Path(raw)
            if (
                path.is_dir()
                and (path / "config.json").is_file()
                and (path / "metrics.csv").is_file()
                and (path / "client_metrics.csv").is_file()
            ):
                # Legacy frozen FedSLA-XN runs predate run_complete.json.
                # Requiring config + round metrics + client metrics preserves
                # compatibility while still excluding partial/empty outputs.
                result.add(path.resolve())
    return sorted(result)


def parse_horizons(raw: str) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for token in raw.split(","):
        scenario, value = token.strip().split("=", 1)
        result[scenario.strip()] = int(value)
    if not result:
        raise ValueError("No horizons were supplied")
    return result


def safe_std(values: List[float]) -> float:
    return float(stdev(values)) if len(values) >= 2 else 0.0


def load_group(
    patterns: Sequence[str],
    *,
    expected_method: str,
    horizons: Mapping[str, int],
) -> Dict[Tuple[str, int], Dict[str, object]]:
    result: Dict[Tuple[str, int], Dict[str, object]] = {}
    for path in discover(patterns):
        config = json.loads(
            (path / "config.json").read_text(
                encoding="utf-8"
            )
        )
        if str(config.get("method")) != expected_method:
            continue
        scenario = str(config["scenario"])
        if scenario not in horizons:
            continue
        seed = int(config["seed"])
        rows = [
            row
            for row in read_csv(path / "metrics.csv")
            if int(row["round"]) < int(horizons[scenario])
        ]
        if not rows:
            raise RuntimeError(
                f"No metrics inside horizon for {path}"
            )
        selected = sorted(
            rows,
            key=lambda row: (
                -float(row["mean_val_macro_f1"]),
                int(row["round"]),
            ),
        )[0]
        key = (scenario, seed)
        if key in result:
            raise RuntimeError(
                f"Duplicate {expected_method} run for {key}"
            )
        result[key] = {
            "run_dir": str(path),
            "scenario": scenario,
            "seed": seed,
            "selected_round": int(selected["round"]),
            "selected_val_macro_f1": float(
                selected["mean_val_macro_f1"]
            ),
            "test_macro_f1_diagnostic": float(
                selected["mean_test_macro_f1"]
            ),
            "worst_test_macro_f1_diagnostic": float(
                selected["worst_test_macro_f1"]
            ),
            "gate_accept_rate": float(
                selected.get("gate_accept_rate", 0.0)
            ),
            "task_active": float(
                selected.get("task_active", 0.0)
            ),
            "median_task_jsd": float(
                selected.get("median_task_jsd", 0.0)
            ),
            "mean_route_l1_from_structure": float(
                selected.get(
                    "mean_route_l1_from_structure",
                    0.0,
                )
            ),
            "false_accept_rate_diagnostic": float(
                selected.get(
                    "false_accept_rate_diagnostic",
                    0.0,
                )
            ),
        }
    if not result:
        raise RuntimeError(
            f"No runs found for method={expected_method}"
        )
    return result


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2", nargs="+", required=True)
    parser.add_argument("--v1", nargs="+", required=True)
    parser.add_argument("--fedsla", nargs="+", required=True)
    parser.add_argument(
        "--horizons",
        default="mix6=80,mix10=120",
    )
    parser.add_argument(
        "--minimum-meaningful-gain",
        type=float,
        default=0.005,
    )
    parser.add_argument(
        "--maximum-other-scenario-harm",
        type=float,
        default=0.005,
    )
    parser.add_argument(
        "--minimum-route-l1",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--minimum-gate-accept-rate",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--maximum-gate-accept-rate",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--output-dir",
        default="results/fedsla_scr_v2_fast_screen_analysis",
    )
    arguments = parser.parse_args()

    horizons = parse_horizons(arguments.horizons)
    groups = {
        "v2": load_group(
            arguments.v2,
            expected_method=EXPECTED_METHODS["v2"],
            horizons=horizons,
        ),
        "v1": load_group(
            arguments.v1,
            expected_method=EXPECTED_METHODS["v1"],
            horizons=horizons,
        ),
        "fedsla": load_group(
            arguments.fedsla,
            expected_method=EXPECTED_METHODS["fedsla"],
            horizons=horizons,
        ),
    }

    # Fast-screen v2 intentionally uses only seeds 0/1/2, while the frozen
    # Mix6 baselines may contain seeds 0..4. Require every v2 key to exist in
    # each baseline, but ignore additional baseline seeds.
    keys = set(groups["v2"])
    for label in ("v1", "fedsla"):
        index = groups[label]
        missing = sorted(keys - set(index))
        if missing:
            raise RuntimeError(
                f"{label} is missing matched runs: {missing}"
            )
        groups[label] = {key: index[key] for key in keys}

    seed_rows: List[Dict[str, object]] = []
    by_scenario: Dict[str, List[Dict[str, object]]] = (
        defaultdict(list)
    )

    for key in sorted(keys):
        v2 = groups["v2"][key]
        v1 = groups["v1"][key]
        fedsla = groups["fedsla"][key]
        row = {
            "scenario": key[0],
            "seed": key[1],
            "horizon": horizons[key[0]],
            "v2_selected_round": v2["selected_round"],
            "v1_selected_round": v1["selected_round"],
            "fedsla_selected_round": fedsla[
                "selected_round"
            ],
            "v2_selected_val_macro_f1": v2[
                "selected_val_macro_f1"
            ],
            "v1_selected_val_macro_f1": v1[
                "selected_val_macro_f1"
            ],
            "fedsla_selected_val_macro_f1": fedsla[
                "selected_val_macro_f1"
            ],
            "v2_minus_v1_val_gain": (
                float(v2["selected_val_macro_f1"])
                - float(v1["selected_val_macro_f1"])
            ),
            "v2_minus_fedsla_val_gain": (
                float(v2["selected_val_macro_f1"])
                - float(fedsla["selected_val_macro_f1"])
            ),
            "v2_test_macro_f1_diagnostic": v2[
                "test_macro_f1_diagnostic"
            ],
            "v1_test_macro_f1_diagnostic": v1[
                "test_macro_f1_diagnostic"
            ],
            "fedsla_test_macro_f1_diagnostic": fedsla[
                "test_macro_f1_diagnostic"
            ],
            "gate_accept_rate": v2["gate_accept_rate"],
            "task_active": v2["task_active"],
            "median_task_jsd": v2["median_task_jsd"],
            "mean_route_l1_from_structure": v2[
                "mean_route_l1_from_structure"
            ],
            "false_accept_rate_diagnostic": v2[
                "false_accept_rate_diagnostic"
            ],
        }
        seed_rows.append(row)
        by_scenario[key[0]].append(row)

    summary_rows: List[Dict[str, object]] = []
    scenario_passes: Dict[str, bool] = {}
    scenario_nonharm: Dict[str, bool] = {}

    for scenario, rows in sorted(by_scenario.items()):
        v1_gains = [
            float(row["v2_minus_v1_val_gain"])
            for row in rows
        ]
        fedsla_gains = [
            float(row["v2_minus_fedsla_val_gain"])
            for row in rows
        ]
        mean_v1_gain = mean(v1_gains)
        mean_fedsla_gain = mean(fedsla_gains)
        positive_v1 = sum(value > 0.0 for value in v1_gains)
        positive_fedsla = sum(
            value > 0.0 for value in fedsla_gains
        )
        mean_route_l1 = mean(
            float(row["mean_route_l1_from_structure"])
            for row in rows
        )
        mean_accept = mean(
            float(row["gate_accept_rate"])
            for row in rows
        )
        task_active_rate = mean(
            float(row["task_active"])
            for row in rows
        )

        passed = bool(
            mean_v1_gain
            >= arguments.minimum_meaningful_gain
            and mean_fedsla_gain
            >= arguments.minimum_meaningful_gain
            and positive_v1 >= 2
            and positive_fedsla >= 2
            and task_active_rate >= 2.0 / 3.0
            and mean_route_l1
            >= arguments.minimum_route_l1
            and mean_accept
            >= arguments.minimum_gate_accept_rate
            and mean_accept
            <= arguments.maximum_gate_accept_rate
        )
        nonharm = bool(
            mean_v1_gain
            >= -arguments.maximum_other_scenario_harm
            and mean_fedsla_gain
            >= -arguments.maximum_other_scenario_harm
        )
        scenario_passes[scenario] = passed
        scenario_nonharm[scenario] = nonharm

        summary_rows.append(
            {
                "scenario": scenario,
                "seed_count": len(rows),
                "horizon": horizons[scenario],
                "mean_v2_minus_v1_val_gain": mean_v1_gain,
                "std_v2_minus_v1_val_gain": safe_std(
                    v1_gains
                ),
                "positive_v1_seed_count": positive_v1,
                "mean_v2_minus_fedsla_val_gain": (
                    mean_fedsla_gain
                ),
                "std_v2_minus_fedsla_val_gain": safe_std(
                    fedsla_gains
                ),
                "positive_fedsla_seed_count": (
                    positive_fedsla
                ),
                "mean_gate_accept_rate": mean_accept,
                "mean_task_active_rate": task_active_rate,
                "mean_median_task_jsd": mean(
                    float(row["median_task_jsd"])
                    for row in rows
                ),
                "mean_route_l1_from_structure": (
                    mean_route_l1
                ),
                "mean_false_accept_rate_diagnostic": mean(
                    float(
                        row[
                            "false_accept_rate_diagnostic"
                        ]
                    )
                    for row in rows
                ),
                "scenario_pass": int(passed),
                "scenario_nonharm": int(nonharm),
            }
        )

    overall_go = bool(
        any(scenario_passes.values())
        and all(scenario_nonharm.values())
    )
    decision = {
        "decision": "GO_FINAL200" if overall_go else "NO_GO_SWITCH",
        "decision_uses_validation_only": True,
        "test_is_diagnostic_only": True,
        "minimum_meaningful_gain": (
            arguments.minimum_meaningful_gain
        ),
        "maximum_other_scenario_harm": (
            arguments.maximum_other_scenario_harm
        ),
        "minimum_route_l1": arguments.minimum_route_l1,
        "minimum_gate_accept_rate": (
            arguments.minimum_gate_accept_rate
        ),
        "maximum_gate_accept_rate": (
            arguments.maximum_gate_accept_rate
        ),
        "scenario_passes": scenario_passes,
        "scenario_nonharm": scenario_nonharm,
        "next_action": (
            "Run 8 final 200-round v2 runs."
            if overall_go
            else (
                "Stop SCR-v2 immediately and switch to "
                "proximal-stabilized FedSLA-XN."
            )
        ),
    }

    output = Path(arguments.output_dir)
    write_csv(
        output / "fedsla_scr_v2_fast_screen_seed.csv",
        seed_rows,
    )
    write_csv(
        output / "fedsla_scr_v2_fast_screen_summary.csv",
        summary_rows,
    )
    (output / "fedsla_scr_v2_go_no_go.json").write_text(
        json.dumps(
            decision,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print("\n=== FEDSLA-SCR-V2 FAST SCREEN ===")
    for row in summary_rows:
        print(
            f"{row['scenario']:8s} "
            f"v2-v1(val)="
            f"{float(row['mean_v2_minus_v1_val_gain']):+.6f} "
            f"v2-xn(val)="
            f"{float(row['mean_v2_minus_fedsla_val_gain']):+.6f} "
            f"positive="
            f"{int(row['positive_v1_seed_count'])}/"
            f"{int(row['seed_count'])} "
            f"route_l1="
            f"{float(row['mean_route_l1_from_structure']):.3f} "
            f"gate="
            f"{float(row['mean_gate_accept_rate']):.3f} "
            f"pass={int(row['scenario_pass'])}"
        )
    print(f"\nDECISION: {decision['decision']}")
    print(f"NEXT: {decision['next_action']}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
