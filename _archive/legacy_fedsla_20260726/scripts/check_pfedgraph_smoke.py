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
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    required = [
        run_dir / "config.json",
        run_dir / "metrics.csv",
        run_dir / "client_metrics.csv",
        run_dir / "collaboration_graph.csv",
        run_dir / "run_complete.json",
    ]
    missing = [
        path.name for path in required if not path.is_file()
    ]
    if missing:
        raise RuntimeError(f"Missing files: {missing}")

    config = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )
    clients = pd.read_csv(run_dir / "client_metrics.csv")
    routes = pd.read_csv(
        run_dir / "collaboration_graph.csv"
    )
    metrics = pd.read_csv(run_dir / "metrics.csv")

    assert config["method"] == "pfedgraph"
    assert (clients["upload_params"] == clients["shared_core_params"]).all()
    assert (clients["download_params"] == clients["shared_core_params"]).all()
    assert (clients["effective_adapter_params"] == 0).all()
    assert (
        clients["personalized_core_params"]
        == clients["shared_core_params"]
    ).all()
    assert (routes["weight"] >= -args.tolerance).all()
    assert (routes["weight"] <= 1.0 + args.tolerance).all()
    assert routes["similarity"].between(
        -1.0 - args.tolerance,
        1.0 + args.tolerance,
    ).all()

    sums = routes.groupby(
        ["round", "target_client_id"]
    )["weight"].sum()
    max_sum_error = float((sums - 1.0).abs().max())
    assert max_sum_error <= args.tolerance

    client_count = clients["client_id"].nunique()
    expected_edges = (
        metrics.shape[0] * client_count * client_count
    )
    assert len(routes) == expected_edges

    later = clients[clients["round"] > 0]
    if float(config["graph_lambda"]) > 0.0 and not later.empty:
        assert later["mean_train_task_loss"].notna().all()
        assert later["mean_train_core_cosine"].notna().all()
        assert later["mean_train_similarity_reward"].notna().all()
        assert later["mean_train_total_loss"].notna().all()
        assert later["mean_train_core_cosine"].between(
            -1.0 - args.tolerance,
            1.0 + args.tolerance,
        ).all()

        expected_reward = (
            0.5
            * float(config["graph_lambda"])
            * later["mean_train_core_cosine"]
        )
        reward_error = float(
            (
                later["mean_train_similarity_reward"]
                - expected_reward
            )
            .abs()
            .max()
        )
        loss_error = float(
            (
                later["mean_train_total_loss"]
                - later["mean_train_task_loss"]
                + later["mean_train_similarity_reward"]
            )
            .abs()
            .max()
        )
        assert reward_error <= args.tolerance
        assert loss_error <= args.tolerance
    else:
        reward_error = 0.0
        loss_error = 0.0

    assert np.isfinite(
        metrics["mean_val_macro_f1"]
    ).all()
    assert np.isfinite(
        metrics["mean_test_macro_f1"]
    ).all()
    assert np.isfinite(
        metrics["mean_effective_neighbors"]
    ).all()

    print("[PFEDGRAPH SMOKE PASS]")
    print(f"run_dir={run_dir}")
    print(f"rounds={metrics.shape[0]} clients={client_count}")
    print(
        f"shared_core_params="
        f"{int(clients['shared_core_params'].iloc[0])}"
    )
    print(f"max_route_sum_error={max_sum_error:.9g}")
    print(f"max_reward_identity_error={reward_error:.9g}")
    print(f"max_loss_identity_error={loss_error:.9g}")
    print(
        "mean_self_weight="
        f"{metrics['mean_self_weight'].mean():.6f}"
    )
    print(
        "mean_effective_neighbors="
        f"{metrics['mean_effective_neighbors'].mean():.6f}"
    )


if __name__ == "__main__":
    main()
