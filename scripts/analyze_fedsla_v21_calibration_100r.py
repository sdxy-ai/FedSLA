#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = ("alpha0", "hard_v20", "v21_full")
METRICS = (
    "val_f1",
    "test_f1",
    "worst_f1",
    "last20_val_f1",
    "last20_test_f1",
    "last20_worst_f1",
    "val_auc",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["PROTEINS", "NCI1", "DD"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument(
        "--prefix",
        default="topo10_fedsla_v21_full_100r",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260715)
    return parser.parse_args()


def resolve(frame, names, required=True):
    for name in names:
        if name in frame.columns:
            return name
    if required:
        raise KeyError(f"Missing {names}; available={frame.columns.tolist()}")
    return None


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value: {value}")
    return value


def directory(root, dataset, method, seed, rounds, prefix):
    lower = dataset.lower()
    if method == "alpha0":
        name = (
            f"topo10_hytg_sp_gin_v20_alpha0_{rounds}r_"
            f"{lower}_hytg_sp_gin_{rounds}r_seed_{seed}"
        )
    elif method == "hard_v20":
        name = (
            "topo10_hytg_sp_gin_v20_graph_spectral_readout_"
            f"{rounds}r_{lower}_hytg_sp_gin_{rounds}r_seed_{seed}"
        )
    elif method == "v21_full":
        name = (
            f"{prefix}_{lower}_hytg_sp_gin_soft_v21_"
            f"{rounds}r_seed_{seed}"
        )
    else:
        raise ValueError(method)
    return root / name


def load_run(dataset, method, seed, path, rounds):
    frame = pd.read_csv(path / "metrics.csv")
    round_col = resolve(frame, ("current_round", "curr_round", "round"))
    frame[round_col] = pd.to_numeric(frame[round_col], errors="raise").astype(int)
    frame = (
        frame[(frame[round_col] >= 0) & (frame[round_col] < rounds)]
        .sort_values(round_col)
        .drop_duplicates(round_col, keep="last")
        .reset_index(drop=True)
    )
    if frame[round_col].nunique() != rounds:
        raise RuntimeError(
            f"{path}: expected {rounds} rounds, "
            f"found {frame[round_col].nunique()}"
        )

    val_col = resolve(frame, ("current_val_macro_f1", "val_macro_f1"))
    test_col = resolve(frame, ("current_test_macro_f1", "test_macro_f1"))
    worst_col = resolve(
        frame,
        ("current_worst_test_macro_f1", "worst_test_macro_f1"),
    )
    upload_col = resolve(
        frame,
        ("current_upload_params", "upload_params"),
        required=False,
    )
    download_col = resolve(
        frame,
        ("current_download_params", "download_params"),
        required=False,
    )

    val_values = pd.to_numeric(frame[val_col], errors="raise").astype(float)
    best = float(val_values.max())
    selected = (
        frame[
            np.isclose(
                val_values.to_numpy(float),
                best,
                atol=1e-15,
                rtol=0.0,
            )
        ]
        .sort_values(round_col)
        .iloc[0]
    )

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "result_dir": str(path),
        "selected_round": int(selected[round_col]),
        "val_f1": finite(selected[val_col]),
        "test_f1": finite(selected[test_col]),
        "worst_f1": finite(selected[worst_col]),
        "last20_val_f1": finite(frame[val_col].tail(20).mean()),
        "last20_test_f1": finite(frame[test_col].tail(20).mean()),
        "last20_worst_f1": finite(frame[worst_col].tail(20).mean()),
        "val_auc": finite(frame[val_col].mean()),
        "upload": finite(selected[upload_col]) if upload_col else 0.0,
        "download": finite(selected[download_col]) if download_col else 0.0,
    }


def load_mechanism(dataset, seed, path, rounds, clients):
    audit = path / "soft_gate_audit.jsonl"
    frame = pd.DataFrame(
        [
            json.loads(line)
            for line in audit.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    )
    frame["round"] = pd.to_numeric(frame["round"], errors="raise").astype(int)
    frame["client_id"] = pd.to_numeric(
        frame["client_id"], errors="raise"
    ).astype(int)
    frame = (
        frame[(frame["round"] >= 0) & (frame["round"] < rounds)]
        .sort_values(["round", "client_id"])
        .drop_duplicates(["round", "client_id"], keep="last")
        .reset_index(drop=True)
    )
    expected = rounds * clients
    if len(frame) != expected:
        raise RuntimeError(f"{audit}: expected {expected} rows, got {len(frame)}")

    gamma = pd.to_numeric(frame["selected_gamma"], errors="raise").astype(float)
    cap = pd.to_numeric(frame["gamma_cap"], errors="raise").astype(float)
    score = pd.to_numeric(frame["soft_score"], errors="raise").astype(float)
    ratio = np.divide(
        gamma.to_numpy(float),
        cap.to_numpy(float),
        out=np.zeros(len(frame), dtype=float),
        where=cap.to_numpy(float) > 1e-12,
    )
    variation = []
    for _, group in frame.groupby("client_id"):
        values = (
            group.sort_values("round")["selected_gamma"].to_numpy(float)
        )
        variation.append(float(np.abs(np.diff(values)).sum()))

    params = sorted(
        {int(v) for v in frame["spectral_parameter_count"].tolist()}
    )

    return {
        "dataset": dataset,
        "seed": seed,
        "audit_rows": len(frame),
        "exact_nonzero_rate": float((gamma > 1e-12).mean()),
        "positive_score_rate": float((score > 0.0).mean()),
        "effective_gate_rate_ratio_ge_0_10": float((ratio >= 0.10).mean()),
        "effective_gate_rate_ratio_ge_0_25": float((ratio >= 0.25).mean()),
        "gamma_mean": float(gamma.mean()),
        "gamma_ratio_mean": float(ratio.mean()),
        "gamma_total_variation_mean": float(np.mean(variation)),
        "step_clipped_rate": float(
            pd.to_numeric(frame["step_clipped"], errors="raise")
            .astype(float)
            .mean()
        ),
        "anchor_distance_after_mean": float(
            pd.to_numeric(
                frame["anchor_distance_after"], errors="raise"
            ).astype(float).mean()
        ),
        "private_param_values": ",".join(map(str, params)),
    }


def mean_std(raw):
    rows = []
    for (dataset, method), group in raw.groupby(
        ["dataset", "method"], sort=True
    ):
        row = {
            "dataset": dataset,
            "method": method,
            "n": len(group),
            "upload_mean": float(group["upload"].mean()),
            "download_mean": float(group["download"].mean()),
        }
        for metric in METRICS:
            values = group[metric].to_numpy(float) * 100.0
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(
                values.std(ddof=1) if len(values) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def paired(raw):
    rows = []
    comparisons = (
        ("hard_v20", "alpha0"),
        ("v21_full", "alpha0"),
        ("v21_full", "hard_v20"),
    )
    for dataset in sorted(raw["dataset"].unique()):
        pivot = raw[raw["dataset"] == dataset].pivot(
            index="seed",
            columns="method",
            values=list(METRICS),
        )
        for left, right in comparisons:
            for metric in METRICS:
                delta = (
                    pivot[(metric, left)] - pivot[(metric, right)]
                ) * 100.0
                row = {
                    "dataset": dataset,
                    "comparison": f"{left}-minus-{right}",
                    "metric": metric,
                    "delta_mean_pp": float(delta.mean()),
                    "delta_std_pp": float(
                        delta.std(ddof=1) if len(delta) > 1 else 0.0
                    ),
                    "wins": int((delta > 1e-10).sum()),
                    "ties": int(
                        np.isclose(delta, 0.0, atol=1e-10).sum()
                    ),
                    "losses": int((delta < -1e-10).sum()),
                }
                for seed, value in delta.items():
                    row[f"seed{int(seed)}_delta_pp"] = float(value)
                rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_ci(values, samples, seed):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    indices = rng.integers(
        0, len(values), size=(samples, len(values))
    )
    means = values[indices].mean(axis=1)
    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def cross(raw, left, right, samples, seed):
    pivot = raw.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=list(METRICS),
    )
    rows = []
    for metric in METRICS:
        delta = (
            pivot[(metric, left)] - pivot[(metric, right)]
        ).to_numpy(float) * 100.0
        low, high = bootstrap_ci(delta, samples, seed)
        std = float(delta.std(ddof=1))
        rows.append(
            {
                "comparison": f"{left}-minus-{right}",
                "metric": metric,
                "n_pairs": len(delta),
                "delta_mean_pp": float(delta.mean()),
                "delta_std_pp": std,
                "bootstrap_95ci_low_pp": low,
                "bootstrap_95ci_high_pp": high,
                "paired_cohen_dz": (
                    float(delta.mean() / std) if std > 0 else 0.0
                ),
                "wins": int((delta > 1e-10).sum()),
                "ties": int(
                    np.isclose(delta, 0.0, atol=1e-10).sum()
                ),
                "losses": int((delta < -1e-10).sum()),
            }
        )
    return pd.DataFrame(rows)


def make_decision(raw, mechanism):
    pivot = raw.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=list(METRICS),
    )
    test = (
        pivot[("test_f1", "v21_full")]
        - pivot[("test_f1", "alpha0")]
    ) * 100.0
    last20 = (
        pivot[("last20_test_f1", "v21_full")]
        - pivot[("last20_test_f1", "alpha0")]
    ) * 100.0
    worst = (
        pivot[("worst_f1", "v21_full")]
        - pivot[("worst_f1", "alpha0")]
    ) * 100.0
    hard = (
        pivot[("test_f1", "v21_full")]
        - pivot[("test_f1", "hard_v20")]
    ) * 100.0

    positive_rate = float(mechanism["positive_score_rate"].mean())
    effective_rate = float(
        mechanism["effective_gate_rate_ratio_ge_0_10"].mean()
    )
    private_values = sorted(
        set(mechanism["private_param_values"].tolist())
    )

    comm = raw.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=["upload", "download"],
    )
    comm_equal = bool(
        np.allclose(
            comm[("upload", "v21_full")],
            comm[("upload", "alpha0")],
            atol=0.0,
            rtol=0.0,
        )
        and np.allclose(
            comm[("download", "v21_full")],
            comm[("download", "alpha0")],
            atol=0.0,
            rtol=0.0,
        )
    )

    checks = {
        "test_mean_positive": float(test.mean()) > 0.0,
        "test_wins_ge_6": int((test > 1e-10).sum()) >= 6,
        "last20_test_mean_positive": float(last20.mean()) > 0.0,
        "worst_mean_not_negative": float(worst.mean()) >= 0.0,
        "full_vs_hard_not_below_minus_0_3": float(hard.mean()) >= -0.3,
        "positive_score_rate_20_to_80": 0.20 <= positive_rate <= 0.80,
        "communication_unchanged": comm_equal,
        "private_params_equal_136": private_values == ["136"],
    }
    passed = all(checks.values())

    return pd.DataFrame(
        [
            {
                "test_delta_mean_pp": float(test.mean()),
                "test_wins": int((test > 1e-10).sum()),
                "test_ties": int(
                    np.isclose(test, 0.0, atol=1e-10).sum()
                ),
                "test_losses": int((test < -1e-10).sum()),
                "last20_test_delta_mean_pp": float(last20.mean()),
                "worst_delta_mean_pp": float(worst.mean()),
                "full_minus_hard_test_mean_pp": float(hard.mean()),
                "positive_score_rate": positive_rate,
                "effective_gate_rate_ratio_ge_0_10": effective_rate,
                "communication_equal": int(comm_equal),
                "private_param_values": ",".join(private_values),
                **{k: int(v) for k, v in checks.items()},
                "decision": (
                    "V21_100R_MAIN_RESULT_PASS"
                    if passed
                    else "V21_100R_MAIN_RESULT_NEEDS_REVIEW"
                ),
            }
        ]
    )


def main():
    args = parse_args()
    output = args.result_root / "analysis_fedsla_v21_calibration_100r"
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    mech_rows = []

    for dataset in args.datasets:
        for method in METHODS:
            for seed in args.seeds:
                path = directory(
                    args.result_root,
                    dataset,
                    method,
                    seed,
                    args.rounds,
                    args.prefix,
                )
                rows.append(
                    load_run(dataset, method, seed, path, args.rounds)
                )
                if method == "v21_full":
                    mech_rows.append(
                        load_mechanism(
                            dataset,
                            seed,
                            path,
                            args.rounds,
                            args.clients,
                        )
                    )

    raw = pd.DataFrame(rows)
    mechanism = pd.DataFrame(mech_rows)
    summary = mean_std(raw)
    paired_frame = paired(raw)
    cross_alpha = cross(
        raw,
        "v21_full",
        "alpha0",
        args.bootstrap_samples,
        args.bootstrap_seed,
    )
    cross_hard = cross(
        raw,
        "v21_full",
        "hard_v20",
        args.bootstrap_samples,
        args.bootstrap_seed,
    )
    decision = make_decision(raw, mechanism)

    artifacts = {
        "per_seed_global.csv": raw,
        "mean_std.csv": summary,
        "paired_deltas.csv": paired_frame,
        "cross_full_vs_alpha0.csv": cross_alpha,
        "cross_full_vs_hard.csv": cross_hard,
        "mechanism.csv": mechanism,
        "decision.csv": decision,
    }
    for name, frame in artifacts.items():
        frame.to_csv(output / name, index=False)

    lines = [
        "=" * 150,
        "FedSLA v2.1 CALIBRATION 100-ROUND ANALYSIS",
        "=" * 150,
        "",
        "MEAN ± STD",
        "-" * 150,
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{row['dataset']:10s} {row['method']:10s} "
            f"Test={row['test_f1_mean']:.2f}±{row['test_f1_std']:.2f} "
            f"Worst={row['worst_f1_mean']:.2f}±{row['worst_f1_std']:.2f} "
            f"Last20={row['last20_test_f1_mean']:.2f}±"
            f"{row['last20_test_f1_std']:.2f} "
            f"ValAUC={row['val_auc_mean']:.2f}±{row['val_auc_std']:.2f}"
        )

    lines += [
        "",
        "CROSS FULL VS ALPHA0",
        "-" * 150,
        cross_alpha.to_string(index=False),
        "",
        "CROSS FULL VS HARD V2.0",
        "-" * 150,
        cross_hard.to_string(index=False),
        "",
        "MECHANISM",
        "-" * 150,
        mechanism.to_string(index=False),
        "",
        "DECISION",
        "-" * 150,
        decision.to_string(index=False),
        "",
    ]

    report = "\n".join(lines)
    print(report)
    (output / "summary.txt").write_text(report, encoding="utf-8")

    bundle = args.result_root / "fedsla_v21_calibration_100r_analysis_bundle.zip"
    with zipfile.ZipFile(
        bundle, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(output.parent),
                )

    print("Saved:", output)
    print("Saved:", bundle)


if __name__ == "__main__":
    main()
