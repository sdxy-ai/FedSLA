#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    root = Path(args.run_dir)
    required = ["config.json", "metrics.csv", "client_metrics.csv", "collaboration_graph.csv", "run_complete.json"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing files: {missing}")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    clients = pd.read_csv(root / "client_metrics.csv")
    metrics = pd.read_csv(root / "metrics.csv")
    routes = pd.read_csv(root / "collaboration_graph.csv")
    assert config["method"] == "fedsla_xn_graph"
    assert (clients["upload_params"] == 8330).all()
    assert (clients["download_params"] == 8330).all()
    assert (clients["shared_core_params"] == 8330).all()
    if int(config["adapter_enabled"]) == 1:
        assert (clients["effective_adapter_params"] == 138).all()
        assert (clients["selected_rank"] == 1).all()
    else:
        assert (clients["effective_adapter_params"] == 0).all()
        assert (clients["selected_rank"] == 0).all()
    sums = routes.groupby(["round", "target_client_id"])["weight"].sum()
    route_error = float((sums - 1.0).abs().max())
    assert route_error <= args.tolerance
    assert (routes["weight"] >= -args.tolerance).all()
    assert routes["similarity"].between(-1.0-args.tolerance, 1.0+args.tolerance).all()
    later = clients[clients["round"] > 0]
    reward_error = loss_error = 0.0
    if float(config["graph_lambda"]) > 0 and not later.empty:
        expected = 0.5 * float(config["graph_lambda"]) * later["mean_train_core_cosine"]
        reward_error = float((later["mean_train_similarity_reward"] - expected).abs().max())
        loss_error = float((later["mean_train_total_loss"] - later["mean_train_task_loss"] + later["mean_train_similarity_reward"]).abs().max())
        assert reward_error <= args.tolerance
        assert loss_error <= args.tolerance
    assert np.isfinite(metrics["mean_val_macro_f1"]).all()
    assert np.isfinite(metrics["mean_test_macro_f1"]).all()
    print("[FEDSLA-XN-GRAPH SMOKE PASS]")
    print(f"run_dir={root}")
    print(f"rounds={len(metrics)} adapter_params={int(clients['effective_adapter_params'].iloc[0])} core=8330")
    print(f"max_route_sum_error={route_error:.9g}")
    print(f"max_reward_error={reward_error:.9g}")
    print(f"max_loss_error={loss_error:.9g}")
    print(f"mean_self_weight={metrics['mean_self_weight'].mean():.6f}")
    print(f"mean_effective_neighbors={metrics['mean_effective_neighbors'].mean():.6f}")


if __name__ == "__main__":
    main()
