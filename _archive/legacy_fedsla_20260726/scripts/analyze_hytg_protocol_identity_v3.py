#!/usr/bin/env python3
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


MODES = [
    "endpoint_probe",
    "delta_probe",
    "endpoint_zero",
    "delta_zero",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument("--dataset", default="PROTEINS")
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--prefix", default="protocolv3")
    parser.add_argument(
        "--alpha-prefix",
        default="gcflactualv2_dev_alpha0",
    )
    parser.add_argument(
        "--gcfl-prefix",
        default="pairv2nosplit",
    )
    parser.add_argument("--gcfl-rounds", type=int, default=100)
    return parser.parse_args()


def resolve(frame: pd.DataFrame, names: Iterable[str]) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise KeyError(
        f"Missing {list(names)}; "
        f"available={frame.columns.tolist()}"
    )


def load_frame(
    path: Path,
    rounds: int,
    client_level: bool,
):
    frame = pd.read_csv(path)
    round_col = resolve(
        frame,
        ["current_round", "curr_round", "round"],
    )
    frame = frame.copy()
    frame[round_col] = pd.to_numeric(
        frame[round_col],
        errors="raise",
    ).astype(int)

    if client_level:
        client_col = resolve(
            frame,
            ["client_id", "client", "client_idx", "cid"],
        )
        frame = (
            frame.sort_values([round_col, client_col])
            .drop_duplicates(
                [round_col, client_col],
                keep="last",
            )
        )
        frame = frame[
            frame[round_col] < rounds
        ].reset_index(drop=True)
        return frame, round_col, client_col

    frame = (
        frame.sort_values(round_col)
        .drop_duplicates(round_col, keep="last")
    )
    frame = frame[
        frame[round_col] < rounds
    ].reset_index(drop=True)
    return frame, round_col, None


def compare_frames(
    left_path: Path,
    right_path: Path,
    rounds: int,
    client_level: bool,
):
    left, left_round, left_client = load_frame(
        left_path,
        rounds,
        client_level,
    )
    right, right_round, right_client = load_frame(
        right_path,
        rounds,
        client_level,
    )

    left = left.rename(
        columns={
            left_round: "_round",
            **(
                {left_client: "_client"}
                if client_level
                else {}
            ),
        }
    )
    right = right.rename(
        columns={
            right_round: "_round",
            **(
                {right_client: "_client"}
                if client_level
                else {}
            ),
        }
    )

    keys = (
        ["_round", "_client"]
        if client_level
        else ["_round"]
    )

    numeric = [
        column
        for column in left.columns
        if (
            column not in keys
            and column in right.columns
            and pd.api.types.is_numeric_dtype(left[column])
            and pd.api.types.is_numeric_dtype(right[column])
        )
    ]

    merged = left[[*keys, *numeric]].merge(
        right[[*keys, *numeric]],
        on=keys,
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )

    maximum = 0.0
    first_round = -1
    first_client = -1
    first_column = ""

    for _, row in merged.iterrows():
        for column in numeric:
            difference = abs(
                float(row[f"{column}_left"])
                - float(row[f"{column}_right"])
            )
            maximum = max(maximum, difference)
            if first_round < 0 and difference > 1e-12:
                first_round = int(row["_round"])
                first_client = (
                    int(row["_client"])
                    if client_level
                    else -1
                )
                first_column = column

    return {
        "rows_compared": int(len(merged)),
        "numeric_columns": int(len(numeric)),
        "max_abs_difference": float(maximum),
        "first_difference_round": int(first_round),
        "first_difference_client": int(first_client),
        "first_difference_column": first_column,
        "status": (
            "PASS_EXACT"
            if maximum <= 1e-12
            else "PASS_NUMERIC"
            if maximum <= 1e-7
            else "FAIL"
        ),
    }


def summarize(
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
):
    frame, round_col, _ = load_frame(
        directory / "metrics.csv",
        rounds,
        client_level=False,
    )

    val_col = resolve(
        frame,
        ["current_val_macro_f1"],
    )
    test_col = resolve(
        frame,
        ["current_test_macro_f1"],
    )
    worst_col = resolve(
        frame,
        ["current_worst_test_macro_f1"],
    )

    maximum = float(frame[val_col].max())
    selected = (
        frame[
            np.isclose(
                frame[val_col].to_numpy(float),
                maximum,
                atol=1e-15,
                rtol=0.0,
            )
        ]
        .sort_values(round_col)
        .iloc[0]
    )

    return {
        "method": method,
        "seed": int(seed),
        "result_dir": str(directory),
        "selected_round": int(selected[round_col]),
        "val_f1": float(selected[val_col]),
        "test_f1": float(selected[test_col]),
        "worst_f1": float(selected[worst_col]),
        "last10_test_f1": float(
            frame[test_col].tail(10).mean()
        ),
        "last10_worst_f1": float(
            frame[worst_col].tail(10).mean()
        ),
        "val_auc": float(frame[val_col].mean()),
    }


def mean_std(raw):
    metrics = [
        "test_f1",
        "worst_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    ]
    rows = []
    for method, group in raw.groupby("method", sort=True):
        row = {
            "method": method,
            "n": len(group),
        }
        for metric in metrics:
            values = group[metric].to_numpy(float) * 100.0
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def paired(raw):
    metrics = [
        "test_f1",
        "worst_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    ]
    comparisons = [
        ("delta_probe", "endpoint_probe"),
        ("endpoint_zero", "endpoint_probe"),
        ("delta_zero", "delta_probe"),
        ("delta_zero", "endpoint_zero"),
    ]
    pivot = raw.pivot(
        index="seed",
        columns="method",
        values=metrics,
    )
    rows = []
    for left, right in comparisons:
        for metric in metrics:
            delta = (
                pivot[(metric, left)]
                - pivot[(metric, right)]
            ) * 100.0
            rows.append({
                "comparison": f"{left}-minus-{right}",
                "metric": metric,
                "delta_mean_pp": float(delta.mean()),
                "delta_std_pp": float(
                    delta.std(ddof=1)
                    if len(delta) > 1
                    else 0.0
                ),
                "wins": int((delta > 1e-10).sum()),
                "ties": int(
                    np.isclose(
                        delta,
                        0.0,
                        atol=1e-10,
                    ).sum()
                ),
                "losses": int(
                    (delta < -1e-10).sum()
                ),
                **{
                    f"seed{int(seed)}_delta_pp": float(value)
                    for seed, value in delta.items()
                },
            })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    dataset = args.dataset.lower()
    output_dir = (
        args.result_root
        / "analysis_gcfl_alpha0_protocol_identity_v3"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows = []
    identity_rows = []

    for seed in args.seeds:
        mode_dirs = {}
        for mode in MODES:
            directory = args.result_root / (
                f"{args.prefix}_{mode}_{dataset}_"
                "hytg_sp_gin_protocol_v3_"
                f"{args.rounds}r_seed_{seed}"
            )
            mode_dirs[mode] = directory
            result_rows.append(
                summarize(
                    mode,
                    seed,
                    directory,
                    args.rounds,
                )
            )

        alpha_dir = args.result_root / (
            f"{args.alpha_prefix}_{dataset}_hytg_sp_gin_"
            f"{args.rounds}r_seed_{seed}"
        )
        gcfl_dir = args.result_root / (
            f"topo{args.clients}_{args.gcfl_prefix}_{dataset}_"
            f"gcfl_plus_{args.gcfl_rounds}r_seed_{seed}"
        )

        comparisons = [
            (
                "endpoint_probe_vs_alpha0",
                mode_dirs["endpoint_probe"],
                alpha_dir,
            ),
            (
                "delta_probe_vs_gcfl",
                mode_dirs["delta_probe"],
                gcfl_dir,
            ),
            (
                "delta_zero_vs_gcfl",
                mode_dirs["delta_zero"],
                gcfl_dir,
            ),
        ]

        for label, left, right in comparisons:
            for level, filename in [
                ("global", "metrics.csv"),
                ("client", "client_metrics.csv"),
            ]:
                row = compare_frames(
                    left / filename,
                    right / filename,
                    args.rounds,
                    client_level=(level == "client"),
                )
                row.update({
                    "comparison": label,
                    "level": level,
                    "seed": int(seed),
                    "left_dir": str(left),
                    "right_dir": str(right),
                })
                identity_rows.append(row)

    raw = pd.DataFrame(result_rows)
    identity = pd.DataFrame(identity_rows)
    summary = mean_std(raw)
    deltas = paired(raw)

    endpoint_identity = identity[
        identity["comparison"] == "endpoint_probe_vs_alpha0"
    ]["status"].isin(
        ["PASS_EXACT", "PASS_NUMERIC"]
    ).all()

    delta_gcfl_identity = identity[
        identity["comparison"] == "delta_probe_vs_gcfl"
    ]["status"].isin(
        ["PASS_EXACT", "PASS_NUMERIC"]
    ).all()

    delta_zero_gcfl_identity = identity[
        identity["comparison"] == "delta_zero_vs_gcfl"
    ]["status"].isin(
        ["PASS_EXACT", "PASS_NUMERIC"]
    ).all()

    if not endpoint_identity:
        decision = "INVALID_CONTROL_COPY"
        next_step = "FIX_ENDPOINT_PROBE_IDENTITY"
    elif delta_gcfl_identity:
        decision = (
            "AGGREGATION_ARITHMETIC_FULLY_EXPLAINS_PATH_GAP"
        )
        next_step = (
            "USE_ONE_AGGREGATION_FORMULA_FOR_ALL_"
            "GLOBAL_BASELINES_AND_FEDSLA"
        )
    elif delta_zero_gcfl_identity:
        decision = (
            "AGGREGATION_PLUS_PROBE_EXPLAINS_PATH_GAP"
        )
        next_step = (
            "DISABLE_PROBE_IN_ALPHA0_AND_ALIGN_DELTA_AGGREGATION"
        )
    else:
        decision = (
            "GAP_REMAINS_AFTER_AGGREGATION_AND_PROBE_CONTROLS"
        )
        next_step = (
            "ADD_PARAMETER_LEVEL_SERVER_AND_CLIENT_STATE_DIGEST_AUDIT"
        )

    decision_frame = pd.DataFrame([
        {
            "endpoint_probe_identity_ok": bool(endpoint_identity),
            "delta_probe_gcfl_identity_ok": bool(delta_gcfl_identity),
            "delta_zero_gcfl_identity_ok": bool(delta_zero_gcfl_identity),
            "decision": decision,
            "next_step": next_step,
        }
    ])

    raw.to_csv(
        output_dir / "per_seed_results.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "mean_std.csv",
        index=False,
    )
    deltas.to_csv(
        output_dir / "paired_deltas.csv",
        index=False,
    )
    identity.to_csv(
        output_dir / "identity_audit.csv",
        index=False,
    )
    decision_frame.to_csv(
        output_dir / "decision.csv",
        index=False,
    )

    lines = [
        "=" * 170,
        "GCFL+ / ALPHA0 PROTOCOL IDENTITY V3",
        "=" * 170,
        "",
        "MEAN ± STD",
        "-" * 170,
    ]

    for _, row in summary.iterrows():
        lines.append(
            f"{row['method']:20s} "
            f"Test={row['test_f1_mean']:.2f}"
            f"±{row['test_f1_std']:.2f} "
            f"Worst={row['worst_f1_mean']:.2f}"
            f"±{row['worst_f1_std']:.2f} "
            f"Last10Test="
            f"{row['last10_test_f1_mean']:.2f}"
            f"±{row['last10_test_f1_std']:.2f}"
        )

    lines.extend([
        "",
        "IDENTITY AUDIT",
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
        "DECISION",
        "-" * 170,
        decision_frame.to_string(index=False),
        "",
    ])

    text = "\n".join(lines)
    print(text)
    (output_dir / "summary.txt").write_text(
        text,
        encoding="utf-8",
    )

    bundle = (
        args.result_root
        / "gcfl_alpha0_protocol_identity_v3_bundle.zip"
    )
    with zipfile.ZipFile(
        bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(output_dir.parent),
                )

    print("Saved:", bundle)


if __name__ == "__main__":
    main()
