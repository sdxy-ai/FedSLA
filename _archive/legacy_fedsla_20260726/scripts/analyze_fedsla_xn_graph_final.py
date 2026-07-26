#!/usr/bin/env python3
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from fedsla_xn_graph_analysis_utils import (
    METHOD_LABELS, cluster_bootstrap, discover, index_runs, load_run, safe_std, write_csv
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", nargs="+", required=True)
    ap.add_argument("--fedsla", nargs="+", required=True)
    ap.add_argument("--pfedgraph", nargs="+", required=True)
    ap.add_argument("--shared", nargs="+", required=True)
    ap.add_argument("--output-dir", default="results/fedsla_xn_graph_final_analysis")
    ap.add_argument("--bootstrap-samples", type=int, default=20000)
    ap.add_argument("--bootstrap-seed", type=int, default=20260724)
    args = ap.parse_args()
    expected = {"joint":"fedsla_xn_graph", "fedsla":"always", "pfedgraph":"pfedgraph", "shared":"shared"}
    patterns = {"joint":args.joint, "fedsla":args.fedsla, "pfedgraph":args.pfedgraph, "shared":args.shared}
    indices = {}
    all_runs = {}
    for label, pats in patterns.items():
        runs = [load_run(p) for p in discover(pats)]
        runs = [r for r in runs if r["method"] == expected[label]]
        if not runs: raise RuntimeError(f"No {label} runs")
        all_runs[label] = runs; indices[label] = index_runs(runs, label)
    keys = set(indices["joint"])
    for label, index in indices.items():
        if set(index) != keys: raise RuntimeError(f"{label} scenario/seed keys differ")
    core_by_scenario = {r["scenario"]: r["shared_core_params"] for r in all_runs["joint"]}
    for runs in all_runs.values():
        for r in runs:
            if int(r["shared_core_params"]) <= 0: r["shared_core_params"] = core_by_scenario[r["scenario"]]

    endpoints = []
    for label, runs in all_runs.items():
        for r in runs:
            endpoints.append({
                "scenario": r["scenario"], "method": METHOD_LABELS[r["method"]], "seed": r["seed"],
                "selected_round": r["selected_round"], "selected_val_macro_f1": r["selected_val_macro_f1"],
                "endpoint_test_macro_f1": r["endpoint_test_macro_f1"], "worst_test_macro_f1": r["worst_test_macro_f1"],
                "private_adapter_params": r["private_adapter_params"], "personalized_core_params": r["personalized_core_params"],
                "shared_core_params": r["shared_core_params"], "graph_alpha": r["graph_alpha"], "graph_lambda": r["graph_lambda"],
                "run_dir": r["run_dir"],
            })
    groups = defaultdict(list)
    for row in endpoints: groups[(row["scenario"], row["method"])].append(row)
    summary = []
    for key, rows in sorted(groups.items()):
        values = [r["endpoint_test_macro_f1"] for r in rows]; worst = [r["worst_test_macro_f1"] for r in rows]
        summary.append({
            "scenario": key[0], "method": key[1], "seed_count": len(rows),
            "mean_endpoint_test_macro_f1": mean(values), "std_endpoint_test_macro_f1": safe_std(values),
            "mean_worst_test_macro_f1": mean(worst), "std_worst_test_macro_f1": safe_std(worst),
            "mean_selected_round": mean(r["selected_round"] for r in rows),
            "private_adapter_params": int(rows[0]["private_adapter_params"]),
            "personalized_core_params": int(rows[0]["personalized_core_params"]),
            "shared_core_params": int(rows[0]["shared_core_params"]),
        })

    seed_rows, client_rows, comparisons = [], [], []
    for baseline in ["fedsla", "pfedgraph", "shared"]:
        client_pair_rows, seed_pair_rows = [], []
        for key in sorted(keys):
            joint = indices["joint"][key]; base_run = indices[baseline][key]
            seed_record = {
                "scenario": key[0], "seed": key[1], "comparison": f"FedSLA-XN+Graph - {METHOD_LABELS[base_run['method']]}",
                "joint_endpoint_test_macro_f1": joint["endpoint_test_macro_f1"],
                "baseline_endpoint_test_macro_f1": base_run["endpoint_test_macro_f1"],
                "endpoint_gain": joint["endpoint_test_macro_f1"] - base_run["endpoint_test_macro_f1"],
                "joint_worst_test_macro_f1": joint["worst_test_macro_f1"],
                "baseline_worst_test_macro_f1": base_run["worst_test_macro_f1"],
                "worst_client_macro_f1_gain": joint["worst_test_macro_f1"] - base_run["worst_test_macro_f1"],
            }
            seed_rows.append(seed_record); seed_pair_rows.append(seed_record)
            left = {int(r["client_id"]): r for r in joint["clients"]}; right = {int(r["client_id"]): r for r in base_run["clients"]}
            if set(left) != set(right): raise RuntimeError(f"Client mismatch: {key}")
            for cid in sorted(left):
                a = float(left[cid]["test_macro_f1"]); b = float(right[cid]["test_macro_f1"])
                rec = {"scenario": key[0], "seed": key[1], "client_id": cid, "dataset": left[cid]["dataset"],
                       "comparison": seed_record["comparison"], "joint_test_macro_f1": a, "baseline_test_macro_f1": b, "gain": a-b}
                client_rows.append(rec); client_pair_rows.append(rec)
        by_scenario_clients = defaultdict(list); by_scenario_seeds = defaultdict(list)
        for r in client_pair_rows: by_scenario_clients[r["scenario"]].append(r)
        for r in seed_pair_rows: by_scenario_seeds[r["scenario"]].append(r)
        for scenario, rows in sorted(by_scenario_clients.items()):
            gains = [r["gain"] for r in rows]; seeds = by_scenario_seeds[scenario]
            low, high = cluster_bootstrap(rows, args.bootstrap_samples, args.bootstrap_seed)
            endpoint_gains = [r["endpoint_gain"] for r in seeds]; worst_gains = [r["worst_client_macro_f1_gain"] for r in seeds]
            comparisons.append({
                "scenario": scenario, "comparison": rows[0]["comparison"], "observation_count": len(rows), "seed_count": len(seeds),
                "mean_gain": mean(gains), "median_gain": median(gains),
                "positive_client_seed_rate": mean(1.0 if x>0 else 0.0 for x in gains),
                "positive_seed_count": sum(x>0 for x in endpoint_gains),
                "cluster_bootstrap_ci95_low": low, "cluster_bootstrap_ci95_high": high,
                "mean_seed_endpoint_gain": mean(endpoint_gains), "std_seed_endpoint_gain": safe_std(endpoint_gains),
                "mean_worst_client_macro_f1_gain": mean(worst_gains), "std_worst_client_macro_f1_gain": safe_std(worst_gains),
                "positive_worst_client_seed_count": sum(x>0 for x in worst_gains), "minimum_client_seed_gain": min(gains),
            })
    out = Path(args.output_dir)
    write_csv(out/"fedsla_xn_graph_run_endpoints.csv", endpoints)
    write_csv(out/"fedsla_xn_graph_method_summary.csv", summary)
    write_csv(out/"fedsla_xn_graph_seed_paired.csv", seed_rows)
    write_csv(out/"fedsla_xn_graph_client_paired.csv", client_rows)
    write_csv(out/"fedsla_xn_graph_paired_comparison.csv", comparisons)
    print("\n=== METHOD SUMMARY ===")
    for r in summary:
        print(f"{r['scenario']:8s} {r['method']:18s} n={r['seed_count']} endpoint={r['mean_endpoint_test_macro_f1']:.6f} worst={r['mean_worst_test_macro_f1']:.6f} adapter={r['private_adapter_params']}")
    print("\n=== JOINT PAIRED COMPARISONS ===")
    for r in comparisons:
        print(f"{r['scenario']:8s} {r['comparison']:38s} mean={r['mean_gain']:+.6f} worst={r['mean_worst_client_macro_f1_gain']:+.6f} CI95=[{r['cluster_bootstrap_ci95_low']:+.6f}, {r['cluster_bootstrap_ci95_high']:+.6f}]")
    print(f"\nSaved to: {out}")


if __name__ == "__main__": main()
