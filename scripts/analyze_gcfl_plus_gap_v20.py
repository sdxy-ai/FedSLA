from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


METHODS = {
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
}

METRICS = [
    "val_f1",
    "test_f1",
    "worst_f1",
    "last10_val_f1",
    "last20_val_f1",
    "val_auc",
    "last10_test_f1",
    "last20_test_f1",
    "last10_worst_f1",
    "last20_worst_f1",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["PROTEINS", "NCI1", "DD"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="decisionv1",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=100,
    )
    return parser.parse_args()


def resolve_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    if required:
        raise KeyError(
            f"Missing columns {list(candidates)}; "
            f"available={frame.columns.tolist()}"
        )

    return None


def finite_float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite value: {value}")
    return result


def mean_metric(
    frame: pd.DataFrame,
    column: str,
    tail: int | None = None,
) -> float:
    source = frame if tail is None else frame.tail(tail)
    return float(
        pd.to_numeric(
            source[column],
            errors="raise",
        ).mean()
    )


def read_metrics(
    dataset: str,
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
) -> dict[str, Any]:
    path = directory / "metrics.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    round_col = resolve_column(
        frame,
        ["current_round", "curr_round", "round"],
    )
    round_values = pd.to_numeric(
        frame[round_col],
        errors="raise",
    ).astype(int)

    if round_values.nunique() < rounds:
        raise RuntimeError(
            f"{path}: only {round_values.nunique()} unique rounds"
        )

    val_f1_col = resolve_column(
        frame,
        ["current_val_macro_f1"],
    )
    test_f1_col = resolve_column(
        frame,
        ["current_test_macro_f1"],
    )
    worst_f1_col = resolve_column(
        frame,
        ["current_worst_test_macro_f1"],
    )
    val_acc_col = resolve_column(
        frame,
        ["current_val_accuracy"],
    )
    test_acc_col = resolve_column(
        frame,
        ["current_test_accuracy"],
    )
    worst_acc_col = resolve_column(
        frame,
        ["current_worst_test_accuracy"],
    )
    upload_col = resolve_column(
        frame,
        ["current_upload_params", "upload_params"],
        required=False,
    )
    download_col = resolve_column(
        frame,
        ["current_download_params", "download_params"],
        required=False,
    )

    # One selection rule for every method:
    # highest validation Macro-F1; earliest round on ties.
    selected = (
        frame.sort_values(
            [val_f1_col, round_col],
            ascending=[False, True],
            kind="mergesort",
        )
        .iloc[0]
    )

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "result_dir": str(directory),
        "selected_round": int(selected[round_col]),
        "val_f1": finite_float(selected[val_f1_col]),
        "test_f1": finite_float(selected[test_f1_col]),
        "worst_f1": finite_float(selected[worst_f1_col]),
        "val_acc": finite_float(selected[val_acc_col]),
        "test_acc": finite_float(selected[test_acc_col]),
        "worst_acc": finite_float(selected[worst_acc_col]),
        "last10_val_f1": mean_metric(
            frame, val_f1_col, tail=10
        ),
        "last20_val_f1": mean_metric(
            frame, val_f1_col, tail=20
        ),
        "val_auc": mean_metric(
            frame, val_f1_col
        ),
        "last10_test_f1": mean_metric(
            frame, test_f1_col, tail=10
        ),
        "last20_test_f1": mean_metric(
            frame, test_f1_col, tail=20
        ),
        "last10_worst_f1": mean_metric(
            frame, worst_f1_col, tail=10
        ),
        "last20_worst_f1": mean_metric(
            frame, worst_f1_col, tail=20
        ),
        "upload": (
            finite_float(selected[upload_col])
            if upload_col
            else 0.0
        ),
        "download": (
            finite_float(selected[download_col])
            if download_col
            else 0.0
        ),
    }


def extract_clusters(record: dict[str, Any]) -> list[list[int]]:
    candidates = [
        record.get("cluster_indices"),
        record.get("clusters"),
        record.get("cluster_members"),
        record.get("final_clusters"),
    ]

    for candidate in candidates:
        if isinstance(candidate, list):
            resolved = []
            valid = True

            for group in candidate:
                if not isinstance(group, (list, tuple)):
                    valid = False
                    break
                resolved.append(
                    [int(value) for value in group]
                )

            if valid:
                return resolved

    return []


def read_gcfl_mechanism(
    dataset: str,
    seed: int,
    directory: Path,
) -> dict[str, Any]:
    path = directory / "gcfl_clusters.jsonl"

    if not path.is_file():
        return {
            "dataset": dataset,
            "seed": seed,
            "snapshot_count": 0,
            "ever_split": 0,
            "split_rounds": "",
            "max_cluster_count": 1,
            "final_cluster_count": 1,
            "mean_cluster_count": 1.0,
            "multi_cluster_round_rate": 0.0,
            "final_clusters": "",
        }

    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    counts = []
    rounds = []
    clusters_by_round = []
    explicit_split_rounds = set()

    for index, record in enumerate(records):
        round_id = int(
            record.get(
                "round",
                record.get(
                    "current_round",
                    index,
                ),
            )
        )
        clusters = extract_clusters(record)
        count = len(clusters) if clusters else 1

        counts.append(count)
        rounds.append(round_id)
        clusters_by_round.append(clusters)

        events = record.get("split_events", [])
        if isinstance(events, list) and events:
            explicit_split_rounds.add(round_id)

    inferred_split_rounds = set()
    previous = 1

    for round_id, count in zip(rounds, counts):
        if count > previous:
            inferred_split_rounds.add(round_id)
        previous = count

    split_rounds = sorted(
        explicit_split_rounds
        | inferred_split_rounds
    )
    final_clusters = (
        clusters_by_round[-1]
        if clusters_by_round
        else []
    )

    return {
        "dataset": dataset,
        "seed": seed,
        "snapshot_count": len(records),
        "ever_split": int(max(counts, default=1) > 1),
        "split_rounds": ",".join(
            str(value) for value in split_rounds
        ),
        "max_cluster_count": int(max(counts, default=1)),
        "final_cluster_count": int(counts[-1] if counts else 1),
        "mean_cluster_count": float(np.mean(counts) if counts else 1.0),
        "multi_cluster_round_rate": float(
            np.mean(np.asarray(counts) > 1)
            if counts
            else 0.0
        ),
        "final_clusters": json.dumps(
            final_clusters,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }


def mean_std(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (dataset, method), group in raw.groupby(
        ["dataset", "method"],
        sort=True,
    ):
        row = {
            "dataset": dataset,
            "method": method,
            "n": int(len(group)),
        }

        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float) * 100.0
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(
                values.std(ddof=1)
                if len(values) > 1
                else 0.0
            )

        row["upload_mean"] = float(group["upload"].mean())
        row["download_mean"] = float(group["download"].mean())
        rows.append(row)

    return pd.DataFrame(rows)


def pairwise_gaps(raw: pd.DataFrame) -> pd.DataFrame:
    pivot = raw.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=METRICS,
    )
    comparisons = [
        ("v20_graph_spectral", "gcfl_plus"),
        ("alpha0", "gcfl_plus"),
        ("v20_graph_spectral", "alpha0"),
    ]
    rows = []

    for dataset in sorted(raw["dataset"].unique()):
        dataset_index = [
            index
            for index in pivot.index
            if index[0] == dataset
        ]

        for method_a, method_b in comparisons:
            for metric in METRICS:
                delta = (
                    pivot.loc[
                        dataset_index,
                        (metric, method_a),
                    ]
                    - pivot.loc[
                        dataset_index,
                        (metric, method_b),
                    ]
                ) * 100.0
                delta.index = [
                    int(index[1])
                    for index in delta.index
                ]

                rows.append({
                    "dataset": dataset,
                    "comparison": f"{method_a}-minus-{method_b}",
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
                    "losses": int((delta < -1e-10).sum()),
                    **{
                        f"seed{seed}_delta_pp": float(
                            delta.loc[seed]
                        )
                        for seed in sorted(delta.index)
                    },
                })

    return pd.DataFrame(rows)


def cross_dataset_gap(raw: pd.DataFrame) -> pd.DataFrame:
    pivot = raw.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=METRICS,
    )
    rows = []

    for method_a, method_b in [
        ("v20_graph_spectral", "gcfl_plus"),
        ("alpha0", "gcfl_plus"),
    ]:
        for metric in METRICS:
            delta = (
                pivot[(metric, method_a)]
                - pivot[(metric, method_b)]
            ) * 100.0
            values = delta.to_numpy(dtype=float)

            rows.append({
                "comparison": f"{method_a}-minus-{method_b}",
                "metric": metric,
                "n_pairs": int(len(values)),
                "delta_mean_pp": float(values.mean()),
                "delta_std_pp": float(
                    values.std(ddof=1)
                    if len(values) > 1
                    else 0.0
                ),
                "wins": int((values > 1e-10).sum()),
                "ties": int(
                    np.isclose(
                        values,
                        0.0,
                        atol=1e-10,
                    ).sum()
                ),
                "losses": int((values < -1e-10).sum()),
                "max_negative_pp": float(values.min()),
                "max_positive_pp": float(values.max()),
            })

    return pd.DataFrame(rows)


def decisions(gaps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    selected = gaps[
        gaps["comparison"]
        == "v20_graph_spectral-minus-gcfl_plus"
    ]

    for dataset, frame in selected.groupby("dataset"):
        indexed = frame.set_index("metric")
        test_gap = float(
            indexed.loc["test_f1", "delta_mean_pp"]
        )
        worst_gap = float(
            indexed.loc["worst_f1", "delta_mean_pp"]
        )
        last20_gap = float(
            indexed.loc["last20_test_f1", "delta_mean_pp"]
        )
        test_losses = int(
            indexed.loc["test_f1", "losses"]
        )

        if (
            test_gap > 0.0
            and worst_gap >= 0.0
            and test_losses == 0
        ):
            decision = "V20_SURPASSES_GCFL_PLUS"
        elif (
            test_gap >= -0.50
            and worst_gap >= -1.00
            and last20_gap >= -0.50
        ):
            decision = "CLOSE_TO_GCFL_PLUS"
        else:
            decision = "GCFL_PLUS_STILL_AHEAD"

        rows.append({
            "dataset": dataset,
            "v20_minus_gcfl_test_f1_pp": test_gap,
            "v20_minus_gcfl_worst_f1_pp": worst_gap,
            "v20_minus_gcfl_last20_test_f1_pp": last20_gap,
            "v20_test_negative_seeds": test_losses,
            "decision": decision,
        })

    return pd.DataFrame(rows)


def format_report(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    gaps: pd.DataFrame,
    cross: pd.DataFrame,
    mechanism: pd.DataFrame,
    decision_frame: pd.DataFrame,
) -> str:
    lines = [
        "=" * 160,
        "STRICT GCFL+ GAP ANALYSIS",
        "Selection: earliest round attaining maximum validation Macro-F1 for every method.",
        "=" * 160,
    ]

    display = raw[
        [
            "dataset",
            "method",
            "seed",
            "selected_round",
            "val_f1",
            "test_f1",
            "worst_f1",
            "last20_val_f1",
            "val_auc",
            "last20_test_f1",
            "last20_worst_f1",
            "upload",
            "download",
        ]
    ].copy()

    for column in [
        "val_f1",
        "test_f1",
        "worst_f1",
        "last20_val_f1",
        "val_auc",
        "last20_test_f1",
        "last20_worst_f1",
    ]:
        display[column] *= 100.0

    lines.extend([
        "\nPER-SEED RESULTS",
        "-" * 160,
        display.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
        "\nMEAN ± STD",
        "-" * 160,
    ])

    for _, row in summary.iterrows():
        lines.append(
            f"\n{row['dataset']} | {row['method']}"
        )
        for metric in METRICS:
            lines.append(
                f"  {metric:22s}: "
                f"{row[f'{metric}_mean']:.2f} "
                f"± {row[f'{metric}_std']:.2f}"
            )
        lines.append(
            f"  upload                : {row['upload_mean']:.0f}"
        )
        lines.append(
            f"  download              : {row['download_mean']:.0f}"
        )

    lines.extend([
        "\nDATASET-LEVEL PAIRED GAPS",
        "-" * 160,
    ])

    for _, row in gaps.iterrows():
        seed_values = [
            row.get(f"seed{seed}_delta_pp", np.nan)
            for seed in [0, 1, 2]
        ]
        lines.append(
            f"{row['dataset']:10s} "
            f"{row['comparison']:42s} "
            f"{row['metric']:22s}: "
            f"mean={row['delta_mean_pp']:+.2f} pp, "
            f"W/T/L={int(row['wins'])}/"
            f"{int(row['ties'])}/"
            f"{int(row['losses'])}, "
            f"per-seed="
            f"{[round(float(v), 2) for v in seed_values]}"
        )

    lines.extend([
        "\nCROSS-DATASET GAPS",
        "-" * 160,
        cross.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
        "\nGCFL+ CLUSTER MECHANISM",
        "-" * 160,
        mechanism.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        ),
        "\nTARGET DECISIONS",
        "-" * 160,
        decision_frame.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
    ])

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    output_dir = (
        args.result_root
        / "analysis_gcfl_plus_gap_v20_strict"
    )
    bundle_path = (
        args.result_root
        / "gcfl_plus_gap_v20_strict_analysis_bundle.zip"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []
    mechanism_rows = []

    for dataset_name in args.datasets:
        dataset = dataset_name.lower()

        for method, pattern in METHODS.items():
            for seed in args.seeds:
                directory = (
                    args.result_root
                    / pattern.format(
                        dataset=dataset,
                        seed=seed,
                        prefix=args.prefix,
                    )
                )
                rows.append(
                    read_metrics(
                        dataset=dataset_name,
                        method=method,
                        seed=seed,
                        directory=directory,
                        rounds=args.rounds,
                    )
                )

                if method == "gcfl_plus":
                    mechanism_rows.append(
                        read_gcfl_mechanism(
                            dataset=dataset_name,
                            seed=seed,
                            directory=directory,
                        )
                    )

    raw = pd.DataFrame(rows)
    mechanism = pd.DataFrame(
        mechanism_rows
    )
    summary = mean_std(raw)
    gaps = pairwise_gaps(raw)
    cross = cross_dataset_gap(raw)
    decision_frame = decisions(gaps)

    raw.to_csv(
        output_dir / "per_seed_results.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "mean_std.csv",
        index=False,
    )
    gaps.to_csv(
        output_dir / "paired_gaps_by_dataset.csv",
        index=False,
    )
    cross.to_csv(
        output_dir / "cross_dataset_gaps.csv",
        index=False,
    )
    mechanism.to_csv(
        output_dir / "gcfl_cluster_mechanism.csv",
        index=False,
    )
    decision_frame.to_csv(
        output_dir / "target_decisions.csv",
        index=False,
    )

    report = format_report(
        raw=raw,
        summary=summary,
        gaps=gaps,
        cross=cross,
        mechanism=mechanism,
        decision_frame=decision_frame,
    )
    (output_dir / "summary.txt").write_text(
        report,
        encoding="utf-8",
    )
    print(report)

    with zipfile.ZipFile(
        bundle_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(
            output_dir.rglob("*")
        ):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(
                        output_dir.parent
                    ),
                )

    print("=" * 160)
    print("Saved:", output_dir)
    print("Upload bundle:", bundle_path)


if __name__ == "__main__":
    main()
