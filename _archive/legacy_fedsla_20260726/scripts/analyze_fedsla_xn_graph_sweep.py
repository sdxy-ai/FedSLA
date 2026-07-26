#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, glob, json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def discover(patterns):
    out = set()
    for pattern in patterns:
        for raw in glob.glob(pattern, recursive=True):
            p = Path(raw)
            if p.is_dir() and (p/"config.json").is_file() and (p/"metrics.csv").is_file() and (p/"run_complete.json").is_file():
                out.add(p.resolve())
    return sorted(out)


def safe_std(values):
    return float(stdev(values)) if len(values) >= 2 else 0.0


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: raise RuntimeError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--output-dir", default="results/fedsla_xn_graph_sweep_analysis")
    args = ap.parse_args()
    runs, seen = [], set()
    for root in discover(args.patterns):
        cfg = json.loads((root/"config.json").read_text(encoding="utf-8"))
        if cfg.get("method") != "fedsla_xn_graph": continue
        key = (str(cfg["scenario"]), int(cfg["seed"]), float(cfg["graph_alpha"]), float(cfg["graph_lambda"]), float(cfg["adapter_gamma"]), int(cfg["adapter_rank"]))
        if key in seen: raise RuntimeError(f"Duplicate run: {key}")
        seen.add(key)
        metrics = read_csv(root/"metrics.csv")
        best = sorted(metrics, key=lambda r: (-float(r["mean_val_macro_f1"]), int(r["round"])))[0]
        runs.append({
            "run_dir": str(root), "scenario": key[0], "seed": key[1],
            "graph_alpha": key[2], "graph_lambda": key[3], "adapter_gamma": key[4], "adapter_rank": key[5],
            "selected_round": int(best["round"]),
            "selected_val_macro_f1": float(best["mean_val_macro_f1"]),
            "endpoint_test_macro_f1_diagnostic": float(best["mean_test_macro_f1"]),
            "worst_test_macro_f1_diagnostic": float(best["worst_test_macro_f1"]),
            "mean_client_adapter_gain_diagnostic": float(best["mean_client_test_gain"]),
            "negative_transfer_rate_diagnostic": float(best["negative_transfer_rate"]),
            "mean_self_weight_at_selected": float(best["mean_self_weight"]),
            "mean_effective_neighbors_at_selected": float(best["mean_effective_neighbors"]),
            "mean_route_entropy_at_selected": float(best["mean_route_entropy"]),
            "mean_route_l1_change_at_selected": float(best["mean_route_l1_change"]),
        })
    if not runs: raise SystemExit("No complete FedSLA-XN+Graph runs found")
    grouped = defaultdict(list)
    for row in runs:
        grouped[(row["scenario"], row["graph_alpha"], row["graph_lambda"], row["adapter_gamma"], row["adapter_rank"])].append(row)
    summary = []
    for key, rows in sorted(grouped.items()):
        vals = [r["selected_val_macro_f1"] for r in rows]
        tests = [r["endpoint_test_macro_f1_diagnostic"] for r in rows]
        summary.append({
            "scenario": key[0], "graph_alpha": key[1], "graph_lambda": key[2], "adapter_gamma": key[3], "adapter_rank": key[4],
            "seed_count": len(rows), "mean_selected_val_macro_f1": mean(vals), "std_selected_val_macro_f1": safe_std(vals),
            "mean_endpoint_test_macro_f1_diagnostic": mean(tests), "std_endpoint_test_macro_f1_diagnostic": safe_std(tests),
            "mean_selected_round": mean(r["selected_round"] for r in rows),
            "mean_worst_test_macro_f1_diagnostic": mean(r["worst_test_macro_f1_diagnostic"] for r in rows),
            "mean_client_adapter_gain_diagnostic": mean(r["mean_client_adapter_gain_diagnostic"] for r in rows),
            "mean_negative_transfer_rate_diagnostic": mean(r["negative_transfer_rate_diagnostic"] for r in rows),
            "mean_self_weight_at_selected": mean(r["mean_self_weight_at_selected"] for r in rows),
            "mean_effective_neighbors_at_selected": mean(r["mean_effective_neighbors_at_selected"] for r in rows),
            "mean_route_entropy_at_selected": mean(r["mean_route_entropy_at_selected"] for r in rows),
        })
    selected = []
    scenarios = sorted(set(r["scenario"] for r in summary))
    for scenario in scenarios:
        rows = [r for r in summary if r["scenario"] == scenario]
        nondeg = [r for r in rows if r["graph_alpha"] > 0 or r["graph_lambda"] > 0]
        route = [r for r in rows if r["graph_alpha"] > 0]
        if not nondeg or not route: raise RuntimeError(f"{scenario} lacks nondegenerate/route candidates")
        rank = lambda xs: sorted(xs, key=lambda r: (-r["mean_selected_val_macro_f1"], r["graph_lambda"], r["graph_alpha"]))
        first = rank(nondeg)[0]
        route_best = rank(route)[0]
        choices = [first]
        if (route_best["graph_alpha"], route_best["graph_lambda"]) != (first["graph_alpha"], first["graph_lambda"]):
            choices.append(route_best)
        else:
            rest = [r for r in rank(nondeg) if (r["graph_alpha"], r["graph_lambda"]) != (first["graph_alpha"], first["graph_lambda"])]
            if rest: choices.append(rest[0])
        for i, row in enumerate(choices[:2], 1):
            selected.append({
                "scenario": scenario, "candidate": i, "graph_alpha": row["graph_alpha"], "graph_lambda": row["graph_lambda"],
                "adapter_gamma": row["adapter_gamma"], "adapter_rank": row["adapter_rank"],
                "mean_selected_val_macro_f1": row["mean_selected_val_macro_f1"], "seed_count": row["seed_count"],
                "selection_rule": "best_non_degenerate" if i == 1 else "best_distinct_or_genuine_route",
            })
    out = Path(args.output_dir)
    write_csv(out/"fedsla_xn_graph_sweep_runs.csv", runs)
    write_csv(out/"fedsla_xn_graph_sweep_summary.csv", summary)
    write_csv(out/"fedsla_xn_graph_selected.csv", selected)
    selected_keys = {(r["scenario"], r["graph_alpha"], r["graph_lambda"]) for r in selected}
    print("\n=== FEDSLA-XN+GRAPH SWEEP ===")
    for r in summary:
        marker = "  <-- final candidate" if (r["scenario"], r["graph_alpha"], r["graph_lambda"]) in selected_keys else ""
        print(f"{r['scenario']:8s} alpha={r['graph_alpha']:.6g} lambda={r['graph_lambda']:.6g} n={r['seed_count']} val={r['mean_selected_val_macro_f1']:.6f} test(diag)={r['mean_endpoint_test_macro_f1_diagnostic']:.6f} self={r['mean_self_weight_at_selected']:.3f} neff={r['mean_effective_neighbors_at_selected']:.2f}{marker}")
    print(f"\nSaved to: {out}")


if __name__ == "__main__": main()
