#!/usr/bin/env python3
import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd

METHODS = [
    ("FedAvg-GIN", "strictv2_bpn_fedavg_gin_seed{seed}"),
    ("FedProx-GIN", "strictv2_bpn_fedprox_gin_mu1e3_seed{seed}"),
    ("FedSSP-official-strict", "strictv2_bpn_fedssp_official_seed{seed}"),
    ("Global-Cheb", "strictv2_bpn_global_cheb_k7_seed{seed}"),
    ("FedSLA-alpha0", "strictv2_bpn_fedsla_alpha0_k7_r1_seed{seed}"),
    ("FedSLA-SUPA-v2", "strictv2_bpn_fedsla_supa_v2_center_adapt_beta01_tau05_seed{seed}"),
]
CLIENT_NAMES = {0: "BZR", 1: "PROTEINS", 2: "NCI1"}
CANDIDATES = {
    "round": ["current_round", "curr_round", "round"],
    "best_round": ["best_round"],
    "best_acc": ["best_test_accuracy", "best_acc"],
    "best_macro_f1": ["best_test_macro_f1", "best_macro_f1"],
    "best_worst_acc": ["best_worst_test_accuracy", "best_worst_acc"],
    "best_worst_macro_f1": ["best_worst_test_macro_f1", "best_worst_macro_f1"],
    "best_std_acc": ["best_std_test_accuracy", "best_std_acc"],
    "final_acc": ["current_test_accuracy", "curr_test_accuracy", "current_acc"],
    "final_macro_f1": ["current_test_macro_f1", "curr_test_macro_f1", "current_macro_f1"],
    "upload": ["current_upload_params", "upload_params", "upload"],
    "download": ["current_download_params", "download_params", "download"],
    "total_comm": ["current_total_comm_params", "total_comm_params"],
    "adapter_params": ["current_adapter_params_avg", "adapter_params_avg"],
}


def find_col(df, names):
    return next((n for n in names if n in df.columns), None)


def value(last, df, key):
    col = find_col(df, CANDIDATES[key])
    return float(last[col]) if col else np.nan


def fmt(values, digits=4):
    s = pd.Series(values, dtype=float).dropna()
    if s.empty:
        return "-"
    if len(s) == 1:
        return f"{s.iloc[0]:.{digits}f}"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}"


def safe_markdown(df):
    try:
        return df.to_markdown(index=False)
    except Exception:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
        return "\n".join(lines)


def read_run(root, method, template, seed, expected_rounds):
    exp = template.format(seed=seed)
    result_dir = root / f"{exp}_seed_{seed}"
    metrics_path = result_dir / "metrics.csv"
    if not metrics_path.is_file():
        return None, f"missing {metrics_path}"
    df = pd.read_csv(metrics_path)
    if df.empty:
        return None, f"empty {metrics_path}"
    round_col = find_col(df, CANDIDATES["round"])
    if round_col is None:
        return None, f"no round column in {metrics_path}"
    last_round = int(float(df.iloc[-1][round_col]))
    if len(df) < expected_rounds or last_round < expected_rounds - 1:
        return None, f"incomplete {metrics_path}: rows={len(df)}, last_round={last_round}"
    last = df.iloc[-1]
    row = {
        "method": method,
        "seed": seed,
        "result_dir": str(result_dir),
        "rows": len(df),
        "last_round": last_round,
    }
    for key in CANDIDATES:
        if key != "round":
            row[key] = value(last, df, key)

    if method == "FedSLA-SUPA-v2":
        active_col = find_col(df, ["current_supa_active", "supa_active"])
        if active_col is None or pd.to_numeric(df[active_col], errors="coerce").fillna(0).max() < 0.5:
            return None, f"SUPA inactive in {metrics_path}; check --spectral_update_agg 1"
        post = df[pd.to_numeric(df[round_col], errors="coerce") >= 1]
        for out_name, candidates in {
            "supa_active_rate": ["current_supa_active"],
            "supa_beta_mean": ["current_supa_beta_mean", "current_supa_beta"],
            "supa_beta_min": ["current_supa_beta_min"],
            "supa_beta_max": ["current_supa_beta_max"],
            "supa_entropy_mean": ["current_supa_entropy_mean"],
            "supa_self_weight_mean": ["current_supa_self_weight_mean"],
            "supa_active_client_ratio": ["current_supa_active_client_ratio"],
            "supa_fingerprint_dim": ["current_supa_fingerprint_dim"],
        }.items():
            col = find_col(post, candidates)
            row[out_name] = float(pd.to_numeric(post[col], errors="coerce").mean()) if col else np.nan
    return (row, df), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results")
    p.add_argument("--out_dir", default="paper_tables/strictv2")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--allow_missing", action="store_true")
    args = p.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.replace(" ", ",").split(",") if x != ""]

    run_rows, dfs, errors = [], {}, []
    for method, template in METHODS:
        for seed in seeds:
            result, err = read_run(root, method, template, seed, args.rounds)
            if err:
                errors.append(err)
                continue
            row, df = result
            run_rows.append(row)
            dfs[(method, seed)] = df

    if errors and not args.allow_missing:
        raise RuntimeError("Strict-v2 results are incomplete:\n- " + "\n- ".join(errors))
    if not run_rows:
        raise RuntimeError("No complete strict-v2 runs found")

    runs = pd.DataFrame(run_rows)
    runs.to_csv(out_dir / "bpn_strict_v2_run_level.csv", index=False)

    summary_rows = []
    for method, _ in METHODS:
        sub = runs[runs.method == method]
        summary_rows.append({
            "Method": method,
            "Runs": len(sub),
            "Seeds": ",".join(map(str, sorted(sub.seed.astype(int).tolist()))) if len(sub) else "-",
            "Best Acc": fmt(sub.best_acc),
            "Best Macro-F1": fmt(sub.best_macro_f1),
            "Worst-client Acc": fmt(sub.best_worst_acc),
            "Worst-client Macro-F1": fmt(sub.best_worst_macro_f1),
            "Client Acc Std": fmt(sub.best_std_acc),
            "Upload params/round": fmt(sub.upload, 0),
            "Download params/round": fmt(sub.download, 0),
            "Local private params": fmt(sub.adapter_params, 0),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "table_bpn_strict_v2_all.csv", index=False)
    (out_dir / "table_bpn_strict_v2_all.md").write_text(safe_markdown(summary), encoding="utf-8")

    # Paired per-seed deltas.
    metrics = ["best_acc", "best_macro_f1", "best_worst_acc", "best_worst_macro_f1"]
    pairs = [
        ("FedSLA-SUPA-v2", "FedSLA-alpha0", "SUPA - alpha0"),
        ("FedSLA-SUPA-v2", "Global-Cheb", "SUPA - Global-Cheb"),
        ("FedSLA-SUPA-v2", "FedSSP-official-strict", "SUPA - FedSSP"),
    ]
    delta_rows = []
    for lhs, rhs, label in pairs:
        a = runs[runs.method == lhs].set_index("seed")
        b = runs[runs.method == rhs].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        for metric in metrics:
            vals = [float(a.loc[s, metric] - b.loc[s, metric]) for s in common]
            delta_rows.append({
                "Comparison": label,
                "Metric": metric,
                "Seeds": ",".join(map(str, common)),
                "Mean delta": float(np.mean(vals)) if vals else np.nan,
                "Std delta": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                "Wins": int(sum(v > 0 for v in vals)),
                "Ties": int(sum(abs(v) <= 1e-12 for v in vals)),
                "Losses": int(sum(v < 0 for v in vals)),
            })
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(out_dir / "table_bpn_strict_v2_paired_deltas.csv", index=False)
    (out_dir / "table_bpn_strict_v2_paired_deltas.md").write_text(safe_markdown(deltas), encoding="utf-8")

    # Client-level metrics at each seed's validation-selected best round.
    client_rows = []
    for _, run in runs.iterrows():
        method, seed = run.method, int(run.seed)
        client_path = Path(run.result_dir) / "client_metrics.csv"
        if not client_path.is_file() or not math.isfinite(run.best_round):
            continue
        cdf = pd.read_csv(client_path)
        round_col = find_col(cdf, ["round", "current_round"])
        client_col = find_col(cdf, ["client_id", "client"])
        acc_col = find_col(cdf, ["test_accuracy", "accuracy_test", "test_acc"])
        f1_col = find_col(cdf, ["test_macro_f1", "macro_f1_test"])
        if not all([round_col, client_col, acc_col, f1_col]):
            continue
        selected = cdf[pd.to_numeric(cdf[round_col], errors="coerce") == int(run.best_round)]
        for _, r in selected.iterrows():
            cid = int(r[client_col])
            client_rows.append({
                "method": method,
                "seed": seed,
                "best_round": int(run.best_round),
                "client_id": cid,
                "dataset": CLIENT_NAMES.get(cid, str(cid)),
                "test_acc": float(r[acc_col]),
                "test_macro_f1": float(r[f1_col]),
            })
    clients = pd.DataFrame(client_rows)
    if not clients.empty:
        clients.to_csv(out_dir / "bpn_strict_v2_client_level.csv", index=False)
        client_summary = (
            clients.groupby(["method", "client_id", "dataset"], sort=False)
            .agg(
                acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std"),
                f1_mean=("test_macro_f1", "mean"), f1_std=("test_macro_f1", "std"),
                runs=("seed", "count"),
            ).reset_index()
        )
        client_summary["Accuracy"] = client_summary.apply(
            lambda r: f"{r.acc_mean:.4f} ± {0.0 if pd.isna(r.acc_std) else r.acc_std:.4f}", axis=1)
        client_summary["Macro-F1"] = client_summary.apply(
            lambda r: f"{r.f1_mean:.4f} ± {0.0 if pd.isna(r.f1_std) else r.f1_std:.4f}", axis=1)
        display = client_summary[["method", "dataset", "runs", "Accuracy", "Macro-F1"]]
        display.to_csv(out_dir / "table_bpn_strict_v2_clients.csv", index=False)
        (out_dir / "table_bpn_strict_v2_clients.md").write_text(safe_markdown(display), encoding="utf-8")

    supa = runs[runs.method == "FedSLA-SUPA-v2"].copy()
    diag_cols = [c for c in [
        "seed", "supa_active_rate", "supa_beta_mean", "supa_beta_min", "supa_beta_max",
        "supa_entropy_mean", "supa_self_weight_mean", "supa_active_client_ratio", "supa_fingerprint_dim"
    ] if c in supa.columns]
    if len(diag_cols) > 1:
        supa[diag_cols].to_csv(out_dir / "bpn_strict_v2_supa_diagnostics.csv", index=False)
        (out_dir / "bpn_strict_v2_supa_diagnostics.md").write_text(
            safe_markdown(supa[diag_cols]), encoding="utf-8")

    print(safe_markdown(summary))
    print(f"\nSaved analysis to: {out_dir}")
    if errors:
        print("\nSkipped incomplete runs:")
        for err in errors:
            print(f"- {err}")


if __name__ == "__main__":
    main()