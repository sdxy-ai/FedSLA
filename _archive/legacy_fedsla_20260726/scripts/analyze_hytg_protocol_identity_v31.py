#!/usr/bin/env python3
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


MODES = (
    "endpoint_probe",
    "delta_probe",
    "endpoint_zero",
    "delta_zero",
)

PERFORMANCE_TOKENS = (
    "accuracy",
    "macro_f1",
    "loss",
)

ACCOUNTING_TOKENS = (
    "upload",
    "download",
    "comm",
    "params",
    "adapter",
)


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
        default="protocolv31_dev",
    )
    parser.add_argument(
        "--alpha-prefix",
        default="gcflactualv2_dev_alpha0",
    )
    parser.add_argument(
        "--gcfl-prefix",
        default="pairv2nosplit",
    )
    parser.add_argument(
        "--gcfl-rounds",
        type=int,
        default=100,
    )
    return parser.parse_args()


def resolve(
    frame: pd.DataFrame,
    names: Iterable[str],
) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise KeyError(
        f"Missing one of {list(names)}; "
        f"available={frame.columns.tolist()}"
    )


def load_frame(
    path: Path,
    rounds: int,
    client_level: bool,
) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(path)
    round_column = resolve(
        frame,
        (
            "current_round",
            "curr_round",
            "round",
        ),
    )

    rename = {
        round_column: "_round",
    }
    keys = ["_round"]

    if client_level:
        client_column = resolve(
            frame,
            (
                "client_id",
                "client",
                "client_idx",
                "cid",
            ),
        )
        rename[client_column] = "_client"
        keys.append("_client")

    frame = frame.rename(columns=rename)
    frame["_round"] = pd.to_numeric(
        frame["_round"],
        errors="raise",
    ).astype(int)
    frame = frame[
        frame["_round"] < rounds
    ]

    frame = (
        frame.sort_values(keys)
        .drop_duplicates(
            keys,
            keep="last",
        )
        .reset_index(drop=True)
    )

    expected_rows = (
        rounds
        if not client_level
        else None
    )
    if (
        expected_rows is not None
        and len(frame) != expected_rows
    ):
        raise RuntimeError(
            f"{path}: expected {expected_rows} rows, "
            f"found {len(frame)}"
        )

    return frame, keys


def classify_columns(
    frame: pd.DataFrame,
    keys: list[str],
) -> dict[str, list[str]]:
    numeric = [
        column
        for column in frame.columns
        if (
            column not in keys
            and pd.api.types.is_numeric_dtype(
                frame[column]
            )
        )
    ]

    performance = [
        column
        for column in numeric
        if any(
            token in column.lower()
            for token in PERFORMANCE_TOKENS
        )
    ]

    accounting = [
        column
        for column in numeric
        if any(
            token in column.lower()
            for token in ACCOUNTING_TOKENS
        )
    ]

    other = [
        column
        for column in numeric
        if (
            column not in performance
            and column not in accounting
        )
    ]

    return {
        "performance": performance,
        "accounting": accounting,
        "other_numeric": other,
        "all_numeric": numeric,
    }


def compare_category(
    left: pd.DataFrame,
    right: pd.DataFrame,
    keys: list[str],
    columns: list[str],
) -> dict:
    common = [
        column
        for column in columns
        if (
            column in left.columns
            and column in right.columns
            and pd.api.types.is_numeric_dtype(
                left[column]
            )
            and pd.api.types.is_numeric_dtype(
                right[column]
            )
        )
    ]

    merged = left[
        [*keys, *common]
    ].merge(
        right[[*keys, *common]],
        on=keys,
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )

    maximum = 0.0
    first_round = -1
    first_client = -1
    first_column = ""

    for _, row in merged.iterrows():
        for column in common:
            difference = abs(
                float(row[f"{column}_left"])
                - float(row[f"{column}_right"])
            )
            maximum = max(
                maximum,
                difference,
            )

            if (
                first_round < 0
                and difference > 1e-12
            ):
                first_round = int(
                    row["_round"]
                )
                first_client = (
                    int(row["_client"])
                    if "_client" in keys
                    else -1
                )
                first_column = column

    status = (
        "PASS_EXACT"
        if maximum <= 1e-12
        else "PASS_NUMERIC"
        if maximum <= 1e-7
        else "FAIL"
    )

    return {
        "rows_compared": int(len(merged)),
        "columns_compared": int(len(common)),
        "max_abs_difference": float(maximum),
        "first_difference_round": int(first_round),
        "first_difference_client": int(first_client),
        "first_difference_column": first_column,
        "status": status,
    }


def compare_files(
    left_path: Path,
    right_path: Path,
    rounds: int,
    client_level: bool,
) -> list[dict]:
    left, left_keys = load_frame(
        left_path,
        rounds,
        client_level,
    )
    right, right_keys = load_frame(
        right_path,
        rounds,
        client_level,
    )

    if left_keys != right_keys:
        raise RuntimeError(
            f"Key mismatch: {left_keys} vs {right_keys}"
        )

    categories = classify_columns(
        left,
        left_keys,
    )

    rows = []
    for category in (
        "performance",
        "accounting",
        "other_numeric",
        "all_numeric",
    ):
        result = compare_category(
            left,
            right,
            left_keys,
            categories[category],
        )
        result["category"] = category
        rows.append(result)

    return rows


def summarize_run(
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
) -> dict:
    frame, _ = load_frame(
        directory / "metrics.csv",
        rounds,
        client_level=False,
    )

    val_column = resolve(
        frame,
        ("current_val_macro_f1",),
    )
    test_column = resolve(
        frame,
        ("current_test_macro_f1",),
    )
    worst_column = resolve(
        frame,
        ("current_worst_test_macro_f1",),
    )

    best_val = float(
        frame[val_column].max()
    )
    selected = (
        frame[
            np.isclose(
                frame[val_column].to_numpy(float),
                best_val,
                atol=1e-15,
                rtol=0.0,
            )
        ]
        .sort_values("_round")
        .iloc[0]
    )

    return {
        "method": method,
        "seed": int(seed),
        "result_dir": str(directory),
        "selected_round": int(
            selected["_round"]
        ),
        "val_f1": float(
            selected[val_column]
        ),
        "test_f1": float(
            selected[test_column]
        ),
        "worst_f1": float(
            selected[worst_column]
        ),
        "last10_test_f1": float(
            frame[test_column]
            .tail(10)
            .mean()
        ),
        "last10_worst_f1": float(
            frame[worst_column]
            .tail(10)
            .mean()
        ),
        "val_auc": float(
            frame[val_column].mean()
        ),
    }


def mean_std(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    metrics = (
        "test_f1",
        "worst_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    )
    rows = []

    for method, group in raw.groupby(
        "method",
        sort=True,
    ):
        row = {
            "method": method,
            "n": int(len(group)),
        }

        for metric in metrics:
            values = (
                group[metric]
                .to_numpy(float)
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
    metrics = (
        "test_f1",
        "worst_f1",
        "last10_test_f1",
        "last10_worst_f1",
        "val_auc",
    )
    comparisons = (
        ("delta_probe", "endpoint_probe"),
        ("endpoint_zero", "endpoint_probe"),
        ("delta_zero", "delta_probe"),
        ("delta_zero", "endpoint_zero"),
    )

    pivot = raw.pivot(
        index="seed",
        columns="method",
        values=list(metrics),
    )
    rows = []

    for left, right in comparisons:
        for metric in metrics:
            delta = (
                pivot[(metric, left)]
                - pivot[(metric, right)]
            ) * 100.0

            rows.append({
                "comparison": (
                    f"{left}-minus-{right}"
                ),
                "metric": metric,
                "delta_mean_pp": float(
                    delta.mean()
                ),
                "delta_std_pp": float(
                    delta.std(ddof=1)
                    if len(delta) > 1
                    else 0.0
                ),
                "wins": int(
                    (delta > 1e-10).sum()
                ),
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
                    for seed, value
                    in delta.items()
                },
            })

    return pd.DataFrame(rows)


def identity_pass(
    identity: pd.DataFrame,
    comparison: str,
    category: str = "performance",
) -> bool:
    subset = identity[
        (
            identity["comparison"]
            == comparison
        )
        & (
            identity["category"]
            == category
        )
    ]

    return bool(
        not subset.empty
        and subset["status"].isin(
            (
                "PASS_EXACT",
                "PASS_NUMERIC",
            )
        ).all()
    )


def main() -> None:
    args = parse_args()
    dataset = args.dataset.lower()
    output_dir = (
        args.result_root
        / "analysis_gcfl_alpha0_protocol_identity_v31"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_rows = []
    identity_rows = []

    for seed in args.seeds:
        mode_directories = {}

        for mode in MODES:
            directory = args.result_root / (
                f"{args.prefix}_{mode}_{dataset}_"
                "hytg_sp_gin_protocol_v3_"
                f"{args.rounds}r_seed_{seed}"
            )
            mode_directories[mode] = directory
            result_rows.append(
                summarize_run(
                    mode,
                    seed,
                    directory,
                    args.rounds,
                )
            )

        alpha_directory = (
            args.result_root
            / (
                f"{args.alpha_prefix}_{dataset}_"
                f"hytg_sp_gin_{args.rounds}r_seed_{seed}"
            )
        )
        gcfl_directory = (
            args.result_root
            / (
                f"topo{args.clients}_{args.gcfl_prefix}_"
                f"{dataset}_gcfl_plus_"
                f"{args.gcfl_rounds}r_seed_{seed}"
            )
        )

        comparisons = (
            (
                "endpoint_probe_vs_alpha0",
                mode_directories["endpoint_probe"],
                alpha_directory,
            ),
            (
                "delta_probe_vs_gcfl",
                mode_directories["delta_probe"],
                gcfl_directory,
            ),
            (
                "endpoint_zero_vs_endpoint_probe",
                mode_directories["endpoint_zero"],
                mode_directories["endpoint_probe"],
            ),
            (
                "delta_zero_vs_delta_probe",
                mode_directories["delta_zero"],
                mode_directories["delta_probe"],
            ),
            (
                "delta_zero_vs_gcfl",
                mode_directories["delta_zero"],
                gcfl_directory,
            ),
        )

        for (
            comparison,
            left_directory,
            right_directory,
        ) in comparisons:
            for level, filename in (
                ("global", "metrics.csv"),
                ("client", "client_metrics.csv"),
            ):
                rows = compare_files(
                    left_directory / filename,
                    right_directory / filename,
                    args.rounds,
                    client_level=(
                        level == "client"
                    ),
                )

                for row in rows:
                    row.update({
                        "comparison": comparison,
                        "level": level,
                        "seed": int(seed),
                        "left_dir": str(
                            left_directory
                        ),
                        "right_dir": str(
                            right_directory
                        ),
                    })
                    identity_rows.append(row)

    raw = pd.DataFrame(result_rows)
    identity = pd.DataFrame(identity_rows)
    summary = mean_std(raw)
    deltas = paired_deltas(raw)

    endpoint_identity = identity_pass(
        identity,
        "endpoint_probe_vs_alpha0",
    )
    delta_gcfl_identity = identity_pass(
        identity,
        "delta_probe_vs_gcfl",
    )
    endpoint_probe_effect = identity_pass(
        identity,
        "endpoint_zero_vs_endpoint_probe",
    )
    delta_probe_effect = identity_pass(
        identity,
        "delta_zero_vs_delta_probe",
    )

    if not endpoint_identity:
        decision = (
            "INVALID_ENDPOINT_CONTROL_COPY"
        )
        next_step = (
            "FIX_ENDPOINT_PROBE_CONTROL_IDENTITY"
        )
    elif (
        delta_gcfl_identity
        and endpoint_probe_effect
        and delta_probe_effect
    ):
        decision = (
            "AGGREGATION_ARITHMETIC_FULLY_EXPLAINS_"
            "PERFORMANCE_PATH_GAP"
        )
        next_step = (
            "FREEZE_ONE_CANONICAL_AGGREGATION_FORMULA_"
            "AND_STOP_GCFL_BASE_PATH_AUDIT"
        )
    elif delta_gcfl_identity:
        decision = (
            "AGGREGATION_ARITHMETIC_EXPLAINS_PATH_GAP_"
            "BUT_PROBE_HAS_EFFECT"
        )
        next_step = (
            "DISABLE_PARAMETER_FREE_PROBE_IN_ALPHA0_BASELINE"
        )
    else:
        decision = (
            "PERFORMANCE_GAP_REMAINS_AFTER_PROTOCOL_CONTROLS"
        )
        next_step = (
            "ADD_PARAMETER_STATE_DIGEST_AUDIT"
        )

    decision_frame = pd.DataFrame([
        {
            "endpoint_probe_performance_identity": (
                endpoint_identity
            ),
            "delta_probe_gcfl_performance_identity": (
                delta_gcfl_identity
            ),
            "endpoint_probe_zero_effect_identity": (
                endpoint_probe_effect
            ),
            "delta_probe_zero_effect_identity": (
                delta_probe_effect
            ),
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

    performance_identity = identity[
        identity["category"]
        == "performance"
    ]
    accounting_identity = identity[
        identity["category"]
        == "accounting"
    ]

    lines = [
        "=" * 180,
        "GCFL+ / ALPHA0 PROTOCOL IDENTITY V3.1",
        "=" * 180,
        "",
        "MEAN ± STD",
        "-" * 180,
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
        "PERFORMANCE IDENTITY",
        "-" * 180,
        performance_identity.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.12g}"
            ),
        ),
        "",
        "ACCOUNTING IDENTITY",
        "-" * 180,
        accounting_identity.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.12g}"
            ),
        ),
        "",
        "PAIRED DELTAS",
        "-" * 180,
        deltas.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        ),
        "",
        "DECISION",
        "-" * 180,
        decision_frame.to_string(
            index=False,
        ),
        "",
    ])

    text = "\n".join(lines)
    print(text)
    (
        output_dir / "summary.txt"
    ).write_text(
        text,
        encoding="utf-8",
    )

    bundle = (
        args.result_root
        / "gcfl_alpha0_protocol_identity_v31_bundle.zip"
    )
    with zipfile.ZipFile(
        bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for artifact in sorted(
            output_dir.rglob("*")
        ):
            if artifact.is_file():
                archive.write(
                    artifact,
                    artifact.relative_to(
                        output_dir.parent
                    ),
                )

    print("Saved:", bundle)


if __name__ == "__main__":
    main()