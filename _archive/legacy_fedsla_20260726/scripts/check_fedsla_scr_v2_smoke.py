#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    arguments = parser.parse_args()

    run_dir = Path(arguments.run_dir)
    required = [
        "config.json",
        "split_manifest.json",
        "spectral_summaries.csv",
        "task_demand_summaries.csv",
        "joint_spectral_routes.csv",
        "gate_decisions.csv",
        "client_metrics.csv",
        "metrics.csv",
        "run_complete.json",
    ]
    missing = [
        name
        for name in required
        if not (run_dir / name).is_file()
    ]
    if missing:
        raise RuntimeError(f"Missing files: {missing}")

    config = json.loads(
        (run_dir / "config.json").read_text(
            encoding="utf-8"
        )
    )
    metrics = pd.read_csv(run_dir / "metrics.csv")
    clients = pd.read_csv(run_dir / "client_metrics.csv")
    tasks = pd.read_csv(
        run_dir / "task_demand_summaries.csv"
    )
    routes = pd.read_csv(
        run_dir / "joint_spectral_routes.csv"
    )
    gates = pd.read_csv(run_dir / "gate_decisions.csv")

    assert config["method"] == "fedsla_scr_v2"
    assert int(config["adapter_rank"]) == 1
    assert (clients["effective_adapter_params"] == 138).all()
    assert (clients["shared_core_params"] == 8330).all()
    assert (
        clients["task_summary_upload_floats"]
        == 2 * int(config["order_count"])
    ).all()

    parsed_lengths = tasks["task_summary"].map(
        lambda raw: len(json.loads(raw))
    )
    assert (
        parsed_lengths
        == 2 * int(config["order_count"])
    ).all()
    assert tasks["informative"].between(0, 1).all()
    assert np.isfinite(tasks["raw_energy"]).all()

    route_sums = routes.groupby(
        ["route_built_round", "target_client_id"]
    )["joint_route_weight"].sum()
    max_route_sum_error = float(
        (route_sums - 1.0).abs().max()
    )
    assert max_route_sum_error <= arguments.tolerance
    assert (
        routes["joint_route_weight"]
        >= -arguments.tolerance
    ).all()
    assert routes["task_compatibility"].between(
        -arguments.tolerance,
        1.0 + arguments.tolerance,
    ).all()

    assert metrics["task_active"].between(0, 1).all()
    assert np.isfinite(metrics["median_task_jsd"]).all()
    assert np.isfinite(
        metrics["mean_route_l1_from_structure"]
    ).all()
    assert gates["accepted"].between(0, 1).all()

    print("[FEDSLA-SCR-V2 SMOKE PASS]")
    print(f"run_dir={run_dir}")
    print(f"rounds={len(metrics)}")
    print(f"clients={clients['client_id'].nunique()}")
    print("adapter_params=138")
    print("shared_core_params=8330")
    print(
        "task_summary_upload_floats="
        f"{int(clients['task_summary_upload_floats'].iloc[0])}"
    )
    print(
        "task_active_rate="
        f"{metrics['task_active'].mean():.4f}"
    )
    print(
        "median_task_jsd_last="
        f"{metrics['median_task_jsd'].iloc[-1]:.8f}"
    )
    print(
        "route_l1_from_structure_last="
        f"{metrics['mean_route_l1_from_structure'].iloc[-1]:.6f}"
    )
    print(
        "gate_accept_rate="
        f"{metrics['gate_accept_rate'].mean():.4f}"
    )
    print(
        "max_route_sum_error="
        f"{max_route_sum_error:.9g}"
    )


if __name__ == "__main__":
    main()
