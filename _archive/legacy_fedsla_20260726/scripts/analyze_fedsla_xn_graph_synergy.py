#!/usr/bin/env python3
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from fedsla_xn_graph_analysis_utils import (
    bootstrap_values, discover, index_runs, load_run, safe_std, write_csv
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", nargs="+", required=True)
    ap.add_argument("--fedsla", nargs="+", required=True)
    ap.add_argument("--pfedgraph", nargs="+", required=True)
    ap.add_argument("--shared", nargs="+", required=True)
    ap.add_argument("--output-dir", default="results/fedsla_xn_graph_synergy")
    ap.add_argument("--bootstrap-samples", type=int, default=20000)
    ap.add_argument("--bootstrap-seed", type=int, default=20260724)
    args = ap.parse_args()
    specs = {
        "joint": (args.joint, "fedsla_xn_graph"),
        "fedsla": (args.fedsla, "always"),
        "pfedgraph": (args.pfedgraph, "pfedgraph"),
        "shared": (args.shared, "shared"),
    }
    indices = {}
    for label, (patterns, method) in specs.items():
        runs = [load_run(p) for p in discover(patterns)]
        runs = [r for r in runs if r["method"] == method]
        if not runs: raise RuntimeError(f"No {label} runs")
        indices[label] = index_runs(runs, label)
    keys = set(indices["joint"])
    for label, index in indices.items():
        if set(index) != keys: raise RuntimeError(f"{label} keys differ")
    seed_rows = []
    for key in sorted(keys):
        j = indices["joint"][key]; a = indices["fedsla"][key]; g = indices["pfedgraph"][key]; s = indices["shared"][key]
        interaction = j["endpoint_test_macro_f1"] - a["endpoint_test_macro_f1"] - g["endpoint_test_macro_f1"] + s["endpoint_test_macro_f1"]
        worst_interaction = j["worst_test_macro_f1"] - a["worst_test_macro_f1"] - g["worst_test_macro_f1"] + s["worst_test_macro_f1"]
        seed_rows.append({
            "scenario": key[0], "seed": key[1],
            "joint_test_macro_f1": j["endpoint_test_macro_f1"],
            "fedsla_test_macro_f1": a["endpoint_test_macro_f1"],
            "pfedgraph_test_macro_f1": g["endpoint_test_macro_f1"],
            "shared_test_macro_f1": s["endpoint_test_macro_f1"],
            "joint_minus_fedsla": j["endpoint_test_macro_f1"] - a["endpoint_test_macro_f1"],
            "pfedgraph_minus_shared": g["endpoint_test_macro_f1"] - s["endpoint_test_macro_f1"],
            "interaction_gain": interaction,
            "worst_client_interaction_gain": worst_interaction,
        })
    grouped = defaultdict(list)
    for row in seed_rows: grouped[row["scenario"]].append(row)
    summary = []
    for scenario, rows in sorted(grouped.items()):
        interactions = [r["interaction_gain"] for r in rows]
        low, high = bootstrap_values(interactions, args.bootstrap_samples, args.bootstrap_seed)
        summary.append({
            "scenario": scenario, "seed_count": len(rows),
            "mean_joint_minus_fedsla": mean(r["joint_minus_fedsla"] for r in rows),
            "mean_pfedgraph_minus_shared": mean(r["pfedgraph_minus_shared"] for r in rows),
            "mean_interaction_gain": mean(interactions), "std_interaction_gain": safe_std(interactions),
            "interaction_ci95_low": low, "interaction_ci95_high": high,
            "positive_interaction_seed_count": sum(x>0 for x in interactions),
            "mean_worst_client_interaction_gain": mean(r["worst_client_interaction_gain"] for r in rows),
        })
    out = Path(args.output_dir)
    write_csv(out/"fedsla_xn_graph_synergy_seed.csv", seed_rows)
    write_csv(out/"fedsla_xn_graph_synergy_summary.csv", summary)
    print("\n=== ADAPTER × COLLABORATION INTERACTION ===")
    for r in summary:
        print(f"{r['scenario']:8s} joint-vs-fedsla={r['mean_joint_minus_fedsla']:+.6f} interaction={r['mean_interaction_gain']:+.6f} CI95=[{r['interaction_ci95_low']:+.6f}, {r['interaction_ci95_high']:+.6f}]")
    print(f"\nSaved to: {out}")


if __name__ == "__main__": main()
