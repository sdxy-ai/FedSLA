from __future__ import annotations
import csv, glob, json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Mapping, Sequence, Tuple
import numpy as np

METHOD_LABELS = {
    "fedsla_xn_graph": "FedSLA-XN+Graph",
    "always": "FedSLA-XN",
    "pfedgraph": "pFedGraph-Core",
    "shared": "Shared-Cheb",
}


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def discover(patterns: Sequence[str]) -> List[Path]:
    out = set()
    for pattern in patterns:
        for raw in glob.glob(pattern, recursive=True):
            p = Path(raw)
            if p.is_dir() and (p/"config.json").is_file() and (p/"metrics.csv").is_file() and (p/"client_metrics.csv").is_file():
                out.add(p.resolve())
    return sorted(out)


def positive_int(row: Mapping[str, str], *fields: str) -> int:
    for field in fields:
        try:
            value = int(float(row.get(field, "")))
        except (TypeError, ValueError):
            continue
        if value > 0: return value
    return 0


def load_run(path: Path) -> Dict[str, object]:
    cfg = json.loads((path/"config.json").read_text(encoding="utf-8"))
    method = str(cfg.get("method", ""))
    if method not in METHOD_LABELS: raise RuntimeError(f"Unsupported method={method}: {path}")
    metrics = read_csv(path/"metrics.csv")
    clients = read_csv(path/"client_metrics.csv")
    best = sorted(metrics, key=lambda r: (-float(r["mean_val_macro_f1"]), int(r["round"])))[0]
    selected_round = int(best["round"])
    endpoint = [r for r in clients if int(r["round"]) == selected_round]
    if not endpoint: raise RuntimeError(f"No endpoint clients: {path}")
    return {
        "run_dir": str(path), "scenario": str(cfg["scenario"]), "seed": int(cfg["seed"]), "method": method,
        "selected_round": selected_round, "selected_val_macro_f1": float(best["mean_val_macro_f1"]),
        "endpoint_test_macro_f1": mean(float(r["test_macro_f1"]) for r in endpoint),
        "worst_test_macro_f1": min(float(r["test_macro_f1"]) for r in endpoint),
        "private_adapter_params": positive_int(endpoint[0], "private_trainable_adapter_params", "effective_adapter_params"),
        "personalized_core_params": positive_int(endpoint[0], "personalized_core_params"),
        "shared_core_params": positive_int(endpoint[0], "shared_core_params", "upload_params"),
        "graph_alpha": cfg.get("graph_alpha", ""), "graph_lambda": cfg.get("graph_lambda", ""),
        "clients": endpoint,
    }


def index_runs(runs, label):
    out = {}
    for run in runs:
        key = (str(run["scenario"]), int(run["seed"]))
        if key in out: raise RuntimeError(f"Duplicate {label}: {key}")
        out[key] = run
    return out


def safe_std(values):
    return float(stdev(values)) if len(values) >= 2 else 0.0


def cluster_bootstrap(rows, samples=20000, seed=20260724):
    groups = defaultdict(list)
    for row in rows: groups[int(row["seed"])].append(float(row["gain"]))
    ids = sorted(groups); rng = np.random.default_rng(seed); estimates = np.empty(samples)
    for i in range(samples):
        selected = rng.choice(ids, size=len(ids), replace=True)
        vals = []
        for group_id in selected: vals.extend(groups[int(group_id)])
        estimates[i] = np.mean(vals)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def bootstrap_values(values, samples=20000, seed=20260724):
    arr = np.asarray(values, dtype=float); rng = np.random.default_rng(seed); estimates = np.empty(samples)
    for i in range(samples): estimates[i] = rng.choice(arr, size=len(arr), replace=True).mean()
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: raise RuntimeError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
