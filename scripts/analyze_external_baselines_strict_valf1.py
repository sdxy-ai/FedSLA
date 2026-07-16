#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PATTERNS = {
    "alpha0": (
        "topo10_hytg_sp_gin_v20_alpha0_100r_"
        "{dataset}_hytg_sp_gin_100r_seed_{seed}"
    ),
    "v20_graph_spectral": (
        "topo10_hytg_sp_gin_v20_graph_spectral_readout_100r_"
        "{dataset}_hytg_sp_gin_100r_seed_{seed}"
    ),
    "gcfl_plus": (
        "topo10_{prefix}_{dataset}_gcfl_plus_100r_seed_{seed}"
    ),
    "fedstar": (
        "topo10_{prefix}_{dataset}_fedstar_100r_seed_{seed}"
    ),
    "fedssp": (
        "topo10_{prefix}_{dataset}_fedssp_100r_seed_{seed}"
    ),
}

ALIASES = {
    "round": ["current_round", "curr_round", "round"],
    "val_f1": [
        "current_val_macro_f1", "curr_val_macro_f1",
        "val_macro_f1", "macro_f1_val",
    ],
    "val_acc": [
        "current_val_accuracy", "curr_val_accuracy",
        "val_accuracy", "accuracy_val", "val_acc",
    ],
    "test_f1": [
        "current_test_macro_f1", "curr_test_macro_f1",
        "test_macro_f1", "macro_f1_test",
    ],
    "test_acc": [
        "current_test_accuracy", "curr_test_accuracy",
        "test_accuracy", "accuracy_test", "test_acc",
    ],
    "worst_f1": [
        "current_worst_test_macro_f1", "curr_worst_test_macro_f1",
        "worst_test_macro_f1",
    ],
    "worst_acc": [
        "current_worst_test_accuracy", "curr_worst_test_accuracy",
        "worst_test_accuracy", "worst_test_acc",
    ],
    "upload": [
        "current_upload_params", "curr_upload_params", "upload_params",
    ],
    "download": [
        "current_download_params", "curr_download_params", "download_params",
    ],
}

METRICS = [
    "val_f1", "test_f1", "worst_f1",
    "last20_val_f1", "last20_test_f1", "last20_worst_f1",
    "val_auc",
]


def find_col(df: pd.DataFrame, key: str, required: bool = True):
    for name in ALIASES[key]:
        if name in df.columns:
            return name
    if required:
        raise KeyError(f"Missing {key}; available={df.columns.tolist()}")
    return None


def read_run(directory: Path, dataset: str, method: str, seed: int, rounds: int):
    mp = directory / "metrics.csv"
    cp = directory / "client_metrics.csv"
    if not mp.is_file() or not cp.is_file():
        raise FileNotFoundError(f"Missing strict result files in {directory}")

    df = pd.read_csv(mp)
    clients = pd.read_csv(cp)
    cols = {k: find_col(df, k, required=(k not in {"upload", "download"}))
            for k in ALIASES}

    rv = pd.to_numeric(df[cols["round"]], errors="raise").astype(int)
    if len(df) != rounds or rv.nunique() != rounds:
        raise RuntimeError(
            f"{directory}: metrics rows={len(df)}, unique rounds={rv.nunique()}"
        )
    if len(clients) != rounds * 10:
        raise RuntimeError(
            f"{directory}: client rows={len(clients)}, expected={rounds*10}"
        )

    # Unified rule for every method: maximum validation Macro-F1,
    # earliest round when tied.
    selected = (
        df.assign(_round=rv)
        .sort_values([cols["val_f1"], "_round"],
                     ascending=[False, True], kind="mergesort")
        .iloc[0]
    )

    def value(key):
        return float(selected[cols[key]])

    def mean(key, tail=None):
        source = df if tail is None else df.tail(tail)
        return float(pd.to_numeric(source[cols[key]], errors="raise").mean())

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "selected_round": int(selected["_round"]),
        "val_f1": value("val_f1"),
        "val_acc": value("val_acc"),
        "test_f1": value("test_f1"),
        "test_acc": value("test_acc"),
        "worst_f1": value("worst_f1"),
        "worst_acc": value("worst_acc"),
        "last20_val_f1": mean("val_f1", 20),
        "last20_test_f1": mean("test_f1", 20),
        "last20_worst_f1": mean("worst_f1", 20),
        "val_auc": mean("val_f1"),
        "upload": (
            float(pd.to_numeric(df[cols["upload"]], errors="coerce").median())
            if cols["upload"] else math.nan
        ),
        "download": (
            float(pd.to_numeric(df[cols["download"]], errors="coerce").median())
            if cols["download"] else math.nan
        ),
        "result_dir": str(directory),
    }


def summarize(raw: pd.DataFrame):
    rows = []
    for (dataset, method), group in raw.groupby(["dataset", "method"], sort=True):
        row = {"dataset": dataset, "method": method, "n": len(group)}
        for metric in METRICS:
            v = group[metric].to_numpy(float) * 100
            row[f"{metric}_mean"] = float(v.mean())
            row[f"{metric}_std"] = float(v.std(ddof=1))
        row["upload_mean"] = float(group["upload"].mean())
        row["download_mean"] = float(group["download"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def gaps(raw: pd.DataFrame):
    pivot = raw.pivot(index=["dataset", "seed"], columns="method", values=METRICS)
    rows = []
    baselines = ["fedstar", "fedssp", "v20_graph_spectral", "alpha0"]
    for dataset in sorted(raw.dataset.unique()):
        idx = [i for i in pivot.index if i[0] == dataset]
        for other in baselines:
            for metric in METRICS:
                delta = (
                    pivot.loc[idx, (metric, other)]
                    - pivot.loc[idx, (metric, "gcfl_plus")]
                ) * 100
                delta.index = [i[1] for i in delta.index]
                rows.append({
                    "dataset": dataset,
                    "comparison": f"{other}-minus-gcfl_plus",
                    "metric": metric,
                    "delta_mean_pp": float(delta.mean()),
                    "delta_std_pp": float(delta.std(ddof=1)),
                    "wins": int((delta > 1e-10).sum()),
                    "ties": int(np.isclose(delta, 0, atol=1e-10).sum()),
                    "losses": int((delta < -1e-10).sum()),
                    **{f"seed{s}_delta_pp": float(delta.loc[s])
                       for s in sorted(delta.index)},
                })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result-root", type=Path, default=Path("results"))
    p.add_argument("--datasets", nargs="+", default=["PROTEINS", "NCI1", "DD"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--prefix", default="decisionv1")
    args = p.parse_args()

    out = args.result_root / "analysis_external_baselines_strict_valf1"
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for dataset_name in args.datasets:
        dataset = dataset_name.lower()
        for method, pattern in PATTERNS.items():
            for seed in args.seeds:
                directory = args.result_root / pattern.format(
                    dataset=dataset, prefix=args.prefix, seed=seed
                )
                rows.append(read_run(
                    directory, dataset_name, method, seed, args.rounds
                ))

    raw = pd.DataFrame(rows)
    meanstd = summarize(raw)
    paired = gaps(raw)

    raw.to_csv(out / "per_seed_results.csv", index=False)
    meanstd.to_csv(out / "mean_std.csv", index=False)
    paired.to_csv(out / "paired_vs_gcfl_plus.csv", index=False)

    lines = [
        "=" * 140,
        "STRICT EXTERNAL BASELINE COMPARISON",
        "Selection: earliest maximum validation Macro-F1 for every method.",
        "=" * 140,
    ]
    show = raw[
        ["dataset", "method", "seed", "selected_round",
         "val_f1", "test_f1", "worst_f1",
         "last20_test_f1", "last20_worst_f1",
         "upload", "download"]
    ].copy()
    for c in ["val_f1", "test_f1", "worst_f1",
              "last20_test_f1", "last20_worst_f1"]:
        show[c] *= 100
    lines += ["\nPER-SEED", show.to_string(index=False, float_format=lambda x: f"{x:.4f}")]

    lines.append("\nMEAN ± STD")
    for _, r in meanstd.iterrows():
        lines.append(
            f"{r.dataset:10s} {r.method:22s} "
            f"TestF1={r.test_f1_mean:.2f}±{r.test_f1_std:.2f}, "
            f"WorstF1={r.worst_f1_mean:.2f}±{r.worst_f1_std:.2f}, "
            f"Last20Test={r.last20_test_f1_mean:.2f}±{r.last20_test_f1_std:.2f}, "
            f"Upload={r.upload_mean:.0f}, Download={r.download_mean:.0f}"
        )

    lines.append("\nPAIRED GAPS VS GCFL+")
    for _, r in paired.iterrows():
        lines.append(
            f"{r.dataset:10s} {r.comparison:36s} {r.metric:20s}: "
            f"{r.delta_mean_pp:+.2f} pp, "
            f"W/T/L={int(r.wins)}/{int(r.ties)}/{int(r.losses)}, "
            f"seeds={[round(r.get(f'seed{s}_delta_pp', float('nan')), 2) for s in args.seeds]}"
        )

    report = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(report, encoding="utf-8")
    print(report)

    bundle = args.result_root / "external_baselines_strict_valf1_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out.parent))
    print("Upload bundle:", bundle)


if __name__ == "__main__":
    main()
