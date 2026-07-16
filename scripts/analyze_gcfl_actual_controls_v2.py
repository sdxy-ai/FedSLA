#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

MODES = [
    "original",
    "no_rollback",
    "reset_shared_optim",
    "reset_all_optim",
    "no_rollback_reset_shared_optim",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--prefix", default="gcflactualv2")
    parser.add_argument("--pair-nosplit-prefix", default="pairv2nosplit")
    parser.add_argument("--pair-rounds", type=int, default=100)
    return parser.parse_args()


def resolve(frame: pd.DataFrame, candidates: Iterable[str]) -> str:
    for key in candidates:
        if key in frame.columns:
            return key
    raise KeyError(
        f"Missing {list(candidates)}; available={frame.columns.tolist()}"
    )


def load_metrics(path: Path, rounds: int):
    frame = pd.read_csv(path)
    round_col = resolve(frame, ["current_round", "curr_round", "round"])
    frame = frame.copy()
    frame[round_col] = pd.to_numeric(frame[round_col], errors="raise").astype(int)
    frame = (
        frame.sort_values(round_col)
        .drop_duplicates(round_col, keep="last")
        .iloc[:rounds]
        .reset_index(drop=True)
    )
    if frame[round_col].nunique() < rounds:
        raise RuntimeError(f"{path}: incomplete")
    columns = {
        "val_f1": resolve(frame, ["current_val_macro_f1"]),
        "test_f1": resolve(frame, ["current_test_macro_f1"]),
        "worst_f1": resolve(frame, ["current_worst_test_macro_f1"]),
        "val_acc": resolve(frame, ["current_val_accuracy"]),
        "test_acc": resolve(frame, ["current_test_accuracy"]),
        "worst_acc": resolve(frame, ["current_worst_test_accuracy"]),
    }
    return frame, round_col, columns


def summarize(method: str, seed: int, directory: Path, rounds: int):
    frame, round_col, columns = load_metrics(directory / "metrics.csv", rounds)
    val_values = pd.to_numeric(frame[columns["val_f1"]], errors="raise")
    maximum = float(val_values.max())
    candidates = frame[
        np.isclose(
            val_values.to_numpy(dtype=float),
            maximum,
            atol=1e-15,
            rtol=0.0,
        )
    ]
    selected = candidates.sort_values(round_col).iloc[0]

    row = {
        "method": method,
        "seed": int(seed),
        "result_dir": str(directory),
        "selected_round": int(selected[round_col]),
    }
    for metric, column in columns.items():
        value = float(selected[column])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {metric}")
        row[metric] = value
    row["last10_val_f1"] = float(frame[columns["val_f1"]].tail(10).mean())
    row["last10_test_f1"] = float(frame[columns["test_f1"]].tail(10).mean())
    row["last10_worst_f1"] = float(
        frame[columns["worst_f1"]].tail(10).mean()
    )
    row["val_auc"] = float(frame[columns["val_f1"]].mean())
    return row


def read_audit(directory: Path):
    path = directory / "gcfl_control_v2_audit.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    frame = pd.DataFrame(records)
    expected = frame["round"].nunique() * frame["client_id"].nunique()
    if len(frame) != expected:
        raise RuntimeError(f"{path}: duplicate or missing audit rows")
    return {
        "audit_rows": int(len(frame)),
        "audit_rounds": int(frame["round"].nunique()),
        "audit_clients": int(frame["client_id"].nunique()),
        "rollback_rate": float(frame["rollback_enabled"].mean()),
        "shared_update_norm_mean": float(frame["shared_update_norm"].mean()),
        "private_update_norm_mean": float(frame["private_update_norm"].mean()),
        "optimizer_state_before_mean": float(
            frame["optimizer_state_entries_before"].mean()
        ),
        "optimizer_shared_state_before_mean": float(
            frame["optimizer_shared_state_entries_before"].mean()
        ),
        "optimizer_state_after_reset_mean": float(
            frame["optimizer_state_entries_after_reset"].mean()
        ),
        "optimizer_shared_state_after_reset_mean": float(
            frame["optimizer_shared_state_entries_after_reset"].mean()
        ),
        "optimizer_state_after_train_mean": float(
            frame["optimizer_state_entries_after_train"].mean()
        ),
        "optimizer_shared_state_after_train_mean": float(
            frame["optimizer_shared_state_entries_after_train"].mean()
        ),
        "optimizer_classes": "|".join(
            sorted(frame["optimizer_class"].astype(str).unique())
        ),
    }


def identity_audit(control_dir: Path, pair_dir: Path, rounds: int):
    control, control_round, _ = load_metrics(control_dir / "metrics.csv", rounds)
    pair, pair_round, _ = load_metrics(pair_dir / "metrics.csv", rounds)
    control = control.rename(columns={control_round: "_round"})
    pair = pair.rename(columns={pair_round: "_round"})
    numeric = [
        column
        for column in control.columns
        if (
            column != "_round"
            and column in pair.columns
            and pd.api.types.is_numeric_dtype(control[column])
            and pd.api.types.is_numeric_dtype(pair[column])
        )
    ]
    merged = control[["_round", *numeric]].merge(
        pair[["_round", *numeric]],
        on="_round",
        suffixes=("_control", "_pair"),
        validate="one_to_one",
    )
    maximum = 0.0
    first_round = -1
    first_column = ""
    for _, record in merged.iterrows():
        for column in numeric:
            difference = abs(
                float(record[f"{column}_control"])
                - float(record[f"{column}_pair"])
            )
            maximum = max(maximum, difference)
            if first_round < 0 and difference > 1e-12:
                first_round = int(record["_round"])
                first_column = column
    return {
        "max_abs_difference": maximum,
        "first_difference_round": first_round,
        "first_difference_column": first_column,
        "status": (
            "PASS_EXACT"
            if maximum <= 1e-12
            else "PASS_NUMERIC"
            if maximum <= 1e-7
            else "FAIL"
        ),
    }


def aggregate_summary(raw):
    metrics = [
        "val_f1",
        "test_f1",
        "worst_f1",
        "last10_val_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    ]
    rows = []
    for method, group in raw.groupby("method", sort=True):
        row = {
            "method": method,
            "n": int(len(group)),
            "selected_round_mean": float(group["selected_round"].mean()),
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float) * 100.0
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(
                values.std(ddof=1) if len(values) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def paired_deltas(raw):
    metrics = [
        "test_f1",
        "worst_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    ]
    comparisons = [
        ("original", "alpha0"),
        ("no_rollback", "original"),
        ("reset_shared_optim", "original"),
        ("reset_all_optim", "original"),
        ("no_rollback_reset_shared_optim", "original"),
    ]
    pivot = raw.pivot(index="seed", columns="method", values=metrics)
    rows = []
    for left, right in comparisons:
        for metric in metrics:
            delta = (pivot[(metric, left)] - pivot[(metric, right)]) * 100.0
            rows.append(
                {
                    "comparison": f"{left}-minus-{right}",
                    "metric": metric,
                    "delta_mean_pp": float(delta.mean()),
                    "delta_std_pp": float(
                        delta.std(ddof=1) if len(delta) > 1 else 0.0
                    ),
                    "wins": int((delta > 1e-10).sum()),
                    "ties": int(np.isclose(delta, 0.0, atol=1e-10).sum()),
                    "losses": int((delta < -1e-10).sum()),
                    **{
                        f"seed{int(seed)}_delta_pp": float(value)
                        for seed, value in delta.items()
                    },
                }
            )
    return pd.DataFrame(rows)


def make_decision(summary, identity):
    means = summary.set_index("method")
    original_alpha = float(
        means.loc["original", "test_f1_mean"]
        - means.loc["alpha0", "test_f1_mean"]
    )
    no_rollback = float(
        means.loc["no_rollback", "test_f1_mean"]
        - means.loc["original", "test_f1_mean"]
    )
    reset_shared = float(
        means.loc["reset_shared_optim", "test_f1_mean"]
        - means.loc["original", "test_f1_mean"]
    )
    reset_all = float(
        means.loc["reset_all_optim", "test_f1_mean"]
        - means.loc["original", "test_f1_mean"]
    )
    identity_ok = bool(
        identity["status"].isin(["PASS_EXACT", "PASS_NUMERIC"]).all()
    )

    if not identity_ok:
        label = "INVALID_ORIGINAL_CONTROL"
        next_step = "FIX_CONTROL_BEFORE_INTERPRETATION"
    elif abs(no_rollback) >= 0.50:
        label = "ROLLBACK_EVALUATION_STATE_MATTERS"
        next_step = "ALIGN_EVALUATION_STATE_IN_ALPHA0_AND_GCFL"
    elif reset_shared <= -0.50:
        label = "SHARED_OPTIMIZER_MEMORY_BENEFICIAL"
        next_step = (
            "ADD_IDENTICAL_SHARED_OPTIMIZER_MEMORY_PROTOCOL_TO_"
            "STRONG_GLOBAL_BASE_AND_FEDSLA"
        )
    elif reset_all <= -0.50:
        label = "FULL_OPTIMIZER_MEMORY_BENEFICIAL"
        next_step = "ALIGN_FULL_OPTIMIZER_LIFECYCLE"
    else:
        label = "CONTROLLED_FACTORS_DO_NOT_EXPLAIN_GAP"
        next_step = "MODEL_CLASS_AND_DATALOADER_EQUIVALENCE_CONTROL"

    return pd.DataFrame(
        [
            {
                "identity_ok": identity_ok,
                "original_minus_alpha0_test_pp": original_alpha,
                "no_rollback_minus_original_test_pp": no_rollback,
                "reset_shared_optim_minus_original_test_pp": reset_shared,
                "reset_all_optim_minus_original_test_pp": reset_all,
                "decision": label,
                "next_step": next_step,
            }
        ]
    )


def main():
    args = parse_args()
    dataset = args.dataset.lower()
    output_dir = args.result_root / "analysis_gcfl_actual_path_controls_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows = []
    audit_rows = []
    identity_rows = []

    for seed in args.seeds:
        alpha_dir = args.result_root / (
            f"{args.prefix}_alpha0_{dataset}_hytg_sp_gin_"
            f"{args.rounds}r_seed_{seed}"
        )
        result_rows.append(summarize("alpha0", seed, alpha_dir, args.rounds))

        for mode in MODES:
            directory = args.result_root / (
                f"topo{args.clients}_{args.prefix}_{mode}_{dataset}_"
                f"gcfl_plus_control_v2_{args.rounds}r_seed_{seed}"
            )
            result_rows.append(summarize(mode, seed, directory, args.rounds))
            audit = read_audit(directory)
            audit.update(
                {
                    "method": mode,
                    "seed": int(seed),
                    "result_dir": str(directory),
                }
            )
            audit_rows.append(audit)

        original_dir = args.result_root / (
            f"topo{args.clients}_{args.prefix}_original_{dataset}_"
            f"gcfl_plus_control_v2_{args.rounds}r_seed_{seed}"
        )
        pair_dir = args.result_root / (
            f"topo{args.clients}_{args.pair_nosplit_prefix}_{dataset}_"
            f"gcfl_plus_{args.pair_rounds}r_seed_{seed}"
        )
        identity = identity_audit(original_dir, pair_dir, args.rounds)
        identity.update(
            {
                "seed": int(seed),
                "control_dir": str(original_dir),
                "pair_dir": str(pair_dir),
            }
        )
        identity_rows.append(identity)

    raw = pd.DataFrame(result_rows)
    audits = pd.DataFrame(audit_rows)
    identity = pd.DataFrame(identity_rows)
    summary = aggregate_summary(raw)
    deltas = paired_deltas(raw)
    decision = make_decision(summary, identity)

    raw.to_csv(output_dir / "per_seed_results.csv", index=False)
    summary.to_csv(output_dir / "mean_std.csv", index=False)
    deltas.to_csv(output_dir / "paired_deltas.csv", index=False)
    audits.to_csv(output_dir / "optimizer_runtime_audit.csv", index=False)
    identity.to_csv(output_dir / "original_identity.csv", index=False)
    decision.to_csv(output_dir / "decision.csv", index=False)

    lines = [
        "=" * 170,
        "GCFL+ ACTUAL-PATH FACTOR CONTROLS V2",
        "=" * 170,
        "",
        "MEAN ± STD",
        "-" * 170,
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{row['method']:36s} "
            f"Test={row['test_f1_mean']:.2f}±{row['test_f1_std']:.2f} "
            f"Worst={row['worst_f1_mean']:.2f}±{row['worst_f1_std']:.2f} "
            f"Last10Test={row['last10_test_f1_mean']:.2f}"
            f"±{row['last10_test_f1_std']:.2f}"
        )
    lines.extend(
        [
            "",
            "ORIGINAL IDENTITY",
            "-" * 170,
            identity.to_string(
                index=False,
                float_format=lambda value: f"{value:.12g}",
            ),
            "",
            "PAIRED DELTAS",
            "-" * 170,
            deltas.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            ),
            "",
            "OPTIMIZER RUNTIME AUDIT",
            "-" * 170,
            audits.to_string(
                index=False,
                float_format=lambda value: f"{value:.6g}",
            ),
            "",
            "DECISION",
            "-" * 170,
            decision.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            ),
            "",
        ]
    )
    text = "\n".join(lines)
    print(text)
    (output_dir / "summary.txt").write_text(text, encoding="utf-8")

    bundle = args.result_root / "gcfl_actual_path_controls_v2_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(output_dir.parent))
    print("Saved:", bundle)


if __name__ == "__main__":
    main()
