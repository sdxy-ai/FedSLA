#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


CONTROL_MODES = [
    "original",
    "local_init_endpoint",
    "common_init_forked",
    "common_init_consuming",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--dataset",
        default="PROTEINS",
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )
    parser.add_argument(
        "--prefix",
        default="gcflbasev1",
    )
    parser.add_argument(
        "--pair-nosplit-prefix",
        default="pairv2nosplit",
    )
    parser.add_argument(
        "--pair-rounds",
        type=int,
        default=100,
    )
    return parser.parse_args()


def resolve(
    frame: pd.DataFrame,
    candidates: Iterable[str],
) -> str:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise KeyError(
        f"Missing {list(candidates)}; "
        f"available={frame.columns.tolist()}"
    )


def finite(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite value {value}")
    return result


def load_metrics(
    path: Path,
    limit_rounds: int,
) -> tuple[pd.DataFrame, dict[str, str], str]:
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
    frame = (
        frame.sort_values(round_col)
        .drop_duplicates(round_col, keep="last")
        .iloc[:limit_rounds]
        .reset_index(drop=True)
    )
    if frame[round_col].nunique() < limit_rounds:
        raise RuntimeError(
            f"{path}: expected {limit_rounds} rounds, "
            f"found {frame[round_col].nunique()}"
        )
    columns = {
        "val_f1": resolve(
            frame,
            ["current_val_macro_f1"],
        ),
        "test_f1": resolve(
            frame,
            ["current_test_macro_f1"],
        ),
        "worst_f1": resolve(
            frame,
            ["current_worst_test_macro_f1"],
        ),
        "val_acc": resolve(
            frame,
            ["current_val_accuracy"],
        ),
        "test_acc": resolve(
            frame,
            ["current_test_accuracy"],
        ),
        "worst_acc": resolve(
            frame,
            ["current_worst_test_accuracy"],
        ),
    }
    return frame, columns, round_col


def summarize_run(
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
) -> dict[str, Any]:
    frame, columns, round_col = load_metrics(
        directory / "metrics.csv",
        rounds,
    )
    selected = (
        frame.sort_values(
            [columns["val_f1"], round_col],
            ascending=[False, True],
            kind="mergesort",
        )
        .iloc[0]
    )
    result = {
        "method": method,
        "seed": seed,
        "result_dir": str(directory),
        "selected_round": int(
            selected[round_col]
        ),
    }
    for key, column in columns.items():
        result[key] = finite(selected[column])
    result["last10_val_f1"] = float(
        frame[columns["val_f1"]].tail(10).mean()
    )
    result["last10_test_f1"] = float(
        frame[columns["test_f1"]].tail(10).mean()
    )
    result["last10_worst_f1"] = float(
        frame[columns["worst_f1"]].tail(10).mean()
    )
    result["val_auc"] = float(
        frame[columns["val_f1"]].mean()
    )
    return result


def read_audit(
    directory: Path,
) -> dict[str, Any]:
    path = (
        directory
        / "gcfl_base_control_state_audit.jsonl"
    )
    if not path.is_file():
        return {
            "audit_rounds": 0,
            "state_distance_mean": np.nan,
            "state_distance_max": np.nan,
            "all_equal_rate": np.nan,
            "first_round_distance": np.nan,
            "last_round_distance": np.nan,
        }
    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    distances = [
        float(
            record[
                "relative_state_distance_max"
            ]
        )
        for record in records
    ]
    return {
        "audit_rounds": len(records),
        "state_distance_mean": float(
            np.mean(distances)
        ),
        "state_distance_max": float(
            max(distances)
        ),
        "all_equal_rate": float(
            np.mean(
                [
                    bool(record["all_states_equal"])
                    for record in records
                ]
            )
        ),
        "first_round_distance": (
            distances[0] if distances else np.nan
        ),
        "last_round_distance": (
            distances[-1] if distances else np.nan
        ),
    }


def exact_identity_audit(
    control_dir: Path,
    pair_dir: Path,
    rounds: int,
) -> dict[str, Any]:
    control, _, control_round = load_metrics(
        control_dir / "metrics.csv",
        rounds,
    )
    pair, _, pair_round = load_metrics(
        pair_dir / "metrics.csv",
        rounds,
    )
    control = control.rename(
        columns={control_round: "_round"}
    )
    pair = pair.rename(
        columns={pair_round: "_round"}
    )
    common = [
        column
        for column in control.columns
        if (
            column in pair.columns
            and column != "_round"
            and pd.api.types.is_numeric_dtype(
                control[column]
            )
            and pd.api.types.is_numeric_dtype(
                pair[column]
            )
        )
    ]
    merged = control[
        ["_round", *common]
    ].merge(
        pair[["_round", *common]],
        on="_round",
        suffixes=("_control", "_pair"),
        validate="one_to_one",
    )

    maximum = 0.0
    first_round = -1
    first_column = ""
    for _, row in merged.iterrows():
        for column in common:
            difference = abs(
                float(row[f"{column}_control"])
                - float(row[f"{column}_pair"])
            )
            maximum = max(maximum, difference)
            if (
                first_round < 0
                and difference > 1e-12
            ):
                first_round = int(row["_round"])
                first_column = column

    return {
        "identity_max_abs_difference": maximum,
        "identity_first_difference_round": (
            first_round
        ),
        "identity_first_difference_column": (
            first_column
        ),
        "identity_status": (
            "PASS_EXACT"
            if maximum <= 1e-12
            else "PASS_NUMERIC"
            if maximum <= 1e-7
            else "FAIL"
        ),
    }


def mean_std(raw: pd.DataFrame) -> pd.DataFrame:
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
    for method, group in raw.groupby(
        "method",
        sort=True,
    ):
        row = {
            "method": method,
            "n": len(group),
            "selected_round_mean": float(
                group["selected_round"].mean()
            ),
        }
        for metric in metrics:
            values = (
                group[metric].to_numpy(dtype=float)
                * 100.0
            )
            row[f"{metric}_mean"] = float(
                values.mean()
            )
            row[f"{metric}_std"] = float(
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def paired_deltas(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "test_f1",
        "worst_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    ]
    comparisons = [
        ("original", "alpha0_current"),
        ("local_init_endpoint", "original"),
        ("common_init_forked", "original"),
        (
            "common_init_consuming",
            "common_init_forked",
        ),
        (
            "common_init_consuming",
            "alpha0_current",
        ),
    ]
    pivot = raw.pivot(
        index="seed",
        columns="method",
        values=metrics,
    )
    rows = []
    methods = set(raw["method"].unique())
    for method_a, method_b in comparisons:
        if (
            method_a not in methods
            or method_b not in methods
        ):
            continue
        for metric in metrics:
            delta = (
                pivot[(metric, method_a)]
                - pivot[(metric, method_b)]
            ) * 100.0
            rows.append({
                "comparison": (
                    f"{method_a}-minus-{method_b}"
                ),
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
                    f"seed{int(seed)}_delta_pp": float(
                        value
                    )
                    for seed, value in delta.items()
                },
            })
    return pd.DataFrame(rows)


def decide(
    raw: pd.DataFrame,
    audits: pd.DataFrame,
    identity: pd.DataFrame,
) -> pd.DataFrame:
    means = (
        raw.groupby("method")[
            ["test_f1", "worst_f1"]
        ]
        .mean()
        * 100.0
    )
    original_test = float(
        means.loc["original", "test_f1"]
    )
    endpoint_test = float(
        means.loc[
            "local_init_endpoint",
            "test_f1",
        ]
    )
    forked_test = float(
        means.loc[
            "common_init_forked",
            "test_f1",
        ]
    )
    consuming_test = float(
        means.loc[
            "common_init_consuming",
            "test_f1",
        ]
    )
    alpha_test = float(
        means.loc[
            "alpha0_current",
            "test_f1",
        ]
    )
    identity_ok = bool(
        identity["identity_status"]
        .isin(["PASS_EXACT", "PASS_NUMERIC"])
        .all()
    )
    original_offset = float(
        audits.loc[
            audits["method"] == "original",
            "state_distance_max",
        ].mean()
    )
    synced_offsets = float(
        audits.loc[
            audits["method"].isin(
                [
                    "local_init_endpoint",
                    "common_init_forked",
                    "common_init_consuming",
                ]
            ),
            "state_distance_max",
        ].max()
    )
    synchronization_delta = (
        endpoint_test - original_test
    )
    common_init_delta = (
        forked_test - original_test
    )
    rng_effect = (
        consuming_test - forked_test
    )
    residual_global_gain = (
        consuming_test - alpha_test
    )

    if not identity_ok:
        decision = (
            "INVALID_CONTROL_OR_CODE_PATH_MISMATCH"
        )
        next_step = (
            "FIX_ORIGINAL_CONTROL_IDENTITY"
        )
    elif (
        original_offset > 1e-6
        and synced_offsets <= 1e-7
        and synchronization_delta <= -0.50
    ):
        decision = (
            "CLIENT_BACKBONE_OFFSET_PRESERVATION_DOMINANT"
        )
        next_step = (
            "DO_NOT_CALL_NOSPLIT_A_GLOBAL_BASELINE_"
            "TEST_FEDSLA_ON_EXPLICIT_PERSONALIZED_BACKBONE"
        )
    elif residual_global_gain >= 0.50:
        decision = (
            "TRUE_GLOBAL_GCFL_PATH_REMAINS_STRONG"
        )
        next_step = (
            "INHERIT_COMMON_INIT_CONSUMING_BASE_PATH_"
            "INTO_FEDSLA_AND_TEST_SPECTRAL_INCREMENT"
        )
    elif abs(rng_effect) >= 0.50:
        decision = (
            "SERVER_RNG_AND_PRIVATE_HEAD_INITIALIZATION_DOMINANT"
        )
        next_step = (
            "ALIGN_INITIALIZATION_ORDER_BEFORE_FEDSLA_INHERITANCE"
        )
    else:
        decision = "NO_SINGLE_DOMINANT_FACTOR"
        next_step = (
            "AUDIT_OPTIMIZER_AND_DATALOADER_LIFECYCLE"
        )

    return pd.DataFrame([
        {
            "identity_ok": identity_ok,
            "original_state_offset_max_mean": (
                original_offset
            ),
            "synchronized_state_offset_max": (
                synced_offsets
            ),
            "local_endpoint_minus_original_test_pp": (
                synchronization_delta
            ),
            "common_forked_minus_original_test_pp": (
                common_init_delta
            ),
            "common_consuming_minus_forked_test_pp": (
                rng_effect
            ),
            "common_consuming_minus_alpha0_test_pp": (
                residual_global_gain
            ),
            "decision": decision,
            "next_step": next_step,
        }
    ])


def main() -> None:
    args = parse_args()
    dataset = args.dataset.lower()
    output_dir = (
        args.result_root
        / "analysis_gcfl_base_factorial_controls"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []
    audit_rows = []
    identity_rows = []

    for seed in args.seeds:
        alpha_dir = args.result_root / (
            f"{args.prefix}_alpha0_current_"
            f"{dataset}_hytg_sp_gin_"
            f"{args.rounds}r_seed_{seed}"
        )
        rows.append(
            summarize_run(
                "alpha0_current",
                seed,
                alpha_dir,
                args.rounds,
            )
        )

        for mode in CONTROL_MODES:
            directory = args.result_root / (
                f"topo{args.clients}_{args.prefix}_"
                f"{mode}_{dataset}_"
                f"gcfl_plus_control_"
                f"{args.rounds}r_seed_{seed}"
            )
            rows.append(
                summarize_run(
                    mode,
                    seed,
                    directory,
                    args.rounds,
                )
            )
            audit = read_audit(directory)
            audit.update({
                "method": mode,
                "seed": seed,
                "result_dir": str(directory),
            })
            audit_rows.append(audit)

        original_dir = args.result_root / (
            f"topo{args.clients}_{args.prefix}_"
            f"original_{dataset}_"
            f"gcfl_plus_control_"
            f"{args.rounds}r_seed_{seed}"
        )
        pair_dir = args.result_root / (
            f"topo{args.clients}_"
            f"{args.pair_nosplit_prefix}_"
            f"{dataset}_gcfl_plus_"
            f"{args.pair_rounds}r_seed_{seed}"
        )
        identity = exact_identity_audit(
            original_dir,
            pair_dir,
            args.rounds,
        )
        identity.update({
            "seed": seed,
            "control_dir": str(original_dir),
            "pair_dir": str(pair_dir),
        })
        identity_rows.append(identity)

    raw = pd.DataFrame(rows)
    audits = pd.DataFrame(audit_rows)
    identity = pd.DataFrame(identity_rows)
    summary = mean_std(raw)
    deltas = paired_deltas(raw)
    decision = decide(
        raw,
        audits,
        identity,
    )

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
    audits.to_csv(
        output_dir / "state_offset_audit.csv",
        index=False,
    )
    identity.to_csv(
        output_dir
        / "original_control_identity.csv",
        index=False,
    )
    decision.to_csv(
        output_dir / "decision.csv",
        index=False,
    )

    report = [
        "=" * 170,
        "GCFL+ SINGLE-CLUSTER BASE-PATH FACTORIAL CONTROL",
        "=" * 170,
        "",
        "MEAN ± STD",
        "-" * 170,
    ]
    for _, row in summary.iterrows():
        report.append(
            f"{row['method']:24s} "
            f"Test={row['test_f1_mean']:.2f}"
            f"±{row['test_f1_std']:.2f} "
            f"Worst={row['worst_f1_mean']:.2f}"
            f"±{row['worst_f1_std']:.2f} "
            f"Last10Test="
            f"{row['last10_test_f1_mean']:.2f}"
            f"±{row['last10_test_f1_std']:.2f} "
            f"ValAUC={row['val_auc_mean']:.2f}"
        )

    report.extend([
        "",
        "ORIGINAL CONTROL IDENTITY",
        "-" * 170,
        identity.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.12g}"
            ),
        ),
        "",
        "STATE OFFSET AUDIT",
        "-" * 170,
        audits.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.8g}"
            ),
        ),
        "",
        "PAIRED DELTAS",
        "-" * 170,
        deltas.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        ),
        "",
        "DECISION",
        "-" * 170,
        decision.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        ),
        "",
    ])
    text = "\n".join(report)
    print(text)
    (output_dir / "summary.txt").write_text(
        text,
        encoding="utf-8",
    )

    bundle = (
        args.result_root
        / "gcfl_base_factorial_controls_bundle.zip"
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
                    path.relative_to(
                        output_dir.parent
                    ),
                )
    print("Saved:", bundle)


if __name__ == "__main__":
    main()
