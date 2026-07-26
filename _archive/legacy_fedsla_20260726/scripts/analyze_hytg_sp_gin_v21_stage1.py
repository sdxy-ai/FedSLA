
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


METHODS = {
    "alpha0": (
        "topo10_hytg_sp_gin_v20_alpha0_100r_"
        "{dataset}_hytg_sp_gin_100r_seed_{seed}"
    ),
    "v20-official-val": (
        "topo10_hytg_sp_gin_v20_graph_spectral_readout_100r_"
        "{dataset}_hytg_sp_gin_100r_seed_{seed}"
    ),
    "v21-calibration": (
        "topo10_hytg_sp_gin_v21_calibration_30r_"
        "{dataset}_hytg_sp_gin_{rounds}r_seed_{seed}"
    ),
}

METRICS = [
    "val_f1",
    "test_f1",
    "worst_f1",
    "last10_val_f1",
    "val_auc",
    "last10_test_f1",
    "last10_worst_f1",
]


def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["NCI1", "DD"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=30,
    )
    return parser.parse_args()


def column(
    frame: pd.DataFrame,
    names: list[str],
) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise KeyError(
        f"Missing columns {names}; "
        f"available={frame.columns.tolist()}"
    )


def first_n_rounds(
    frame: pd.DataFrame,
    round_col: str,
    count: int,
) -> pd.DataFrame:
    values = pd.to_numeric(
        frame[round_col],
        errors="raise",
    ).astype(int)
    unique = sorted(values.unique())

    if len(unique) < count:
        raise RuntimeError(
            f"Only {len(unique)} rounds, "
            f"expected at least {count}"
        )

    selected_rounds = set(
        unique[:count]
    )

    return (
        frame[
            values.isin(selected_rounds)
        ]
        .sort_values(round_col)
        .reset_index(drop=True)
    )


def global_metrics(
    dataset: str,
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
) -> dict[str, Any]:
    path = directory / "metrics.csv"
    frame = pd.read_csv(path)
    round_col = column(
        frame,
        ["current_round", "round"],
    )
    frame = first_n_rounds(
        frame,
        round_col,
        rounds,
    )

    val_col = column(
        frame,
        ["current_val_macro_f1"],
    )
    test_col = column(
        frame,
        ["current_test_macro_f1"],
    )
    worst_col = column(
        frame,
        ["current_worst_test_macro_f1"],
    )

    best = (
        frame.sort_values(
            [val_col, round_col],
            ascending=[False, True],
            kind="mergesort",
        )
        .iloc[0]
    )

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "selected_round": int(
            best[round_col]
        ),
        "val_f1": float(
            best[val_col]
        ),
        "test_f1": float(
            best[test_col]
        ),
        "worst_f1": float(
            best[worst_col]
        ),
        "last10_val_f1": float(
            frame.tail(10)[val_col].mean()
        ),
        "val_auc": float(
            frame[val_col].mean()
        ),
        "last10_test_f1": float(
            frame.tail(10)[test_col].mean()
        ),
        "last10_worst_f1": float(
            frame.tail(10)[worst_col].mean()
        ),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def mechanism(
    dataset: str,
    method: str,
    seed: int,
    directory: Path,
    rounds: int,
) -> dict[str, Any]:
    records = read_jsonl(
        directory / "hytg_clusters.jsonl"
    )[:rounds]
    rows = []

    for record in records:
        for item in record.get(
            "spectral_readouts",
            [],
        ):
            rows.append({
                "accepted": int(
                    item.get("accepted", 0)
                ),
                "gamma": float(
                    item.get(
                        "selected_gamma",
                        0.0,
                    )
                ),
                "reason": str(
                    item.get(
                        "accept_reason",
                        "",
                    )
                ),
                "calibration_gain": float(
                    item.get(
                        "calibration_macro_f1_gain",
                        item.get(
                            "val_macro_f1_gain",
                            0.0,
                        ),
                    )
                ),
                "loss_gain": float(
                    item.get(
                        "calibration_loss_relative_gain",
                        item.get(
                            "val_loss_relative_gain",
                            0.0,
                        ),
                    )
                ),
                "train_count": int(
                    item.get(
                        "spectral_train_graph_count",
                        0,
                    )
                ),
                "calibration_count": int(
                    item.get(
                        "calibration_graph_count",
                        0,
                    )
                ),
                "eval_source": str(
                    item.get(
                        "gate_eval_source",
                        record.get(
                            "spectral_gate_eval_source",
                            "",
                        ),
                    )
                ),
                "digest": str(
                    item.get(
                        "calibration_split_digest",
                        "",
                    )
                ),
            })

    if not rows:
        return {
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "snapshot_count": len(records),
            "acceptance_rate": 0.0,
            "nonzero_gate_rate": 0.0,
            "selected_gamma_mean": 0.0,
            "macro_f1_accept_count": 0,
            "loss_accept_count": 0,
            "spectral_train_graphs_mean": 0.0,
            "calibration_graphs_mean": 0.0,
            "eval_source": "",
            "split_digest_count": 0,
        }

    frame = pd.DataFrame(rows)
    nonzero = frame["gamma"] > 1e-12

    return {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "snapshot_count": len(records),
        "acceptance_rate": float(
            frame["accepted"].mean()
        ),
        "nonzero_gate_rate": float(
            nonzero.mean()
        ),
        "selected_gamma_mean": float(
            frame["gamma"].mean()
        ),
        "macro_f1_accept_count": int(
            (
                frame["reason"]
                == "macro_f1"
            ).sum()
        ),
        "loss_accept_count": int(
            (
                frame["reason"]
                == "loss_with_non_degrading_f1"
            ).sum()
        ),
        "spectral_train_graphs_mean": float(
            frame["train_count"].mean()
        ),
        "calibration_graphs_mean": float(
            frame["calibration_count"].mean()
        ),
        "eval_source": ",".join(
            sorted(
                value
                for value in
                frame["eval_source"].unique()
                if value
            )
        ),
        "split_digest_count": int(
            frame.loc[
                frame["digest"] != "",
                "digest",
            ].nunique()
        ),
    }


def mean_std(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (
        dataset,
        method,
    ), group in raw.groupby(
        ["dataset", "method"]
    ):
        row = {
            "dataset": dataset,
            "method": method,
        }

        for metric in METRICS:
            values = (
                group[metric].to_numpy()
                * 100.0
            )
            row[f"{metric}_mean"] = float(
                values.mean()
            )
            row[f"{metric}_std"] = float(
                values.std(ddof=1)
            )

        rows.append(row)

    return pd.DataFrame(rows)


def paired(
    raw: pd.DataFrame,
    left: str,
    right: str,
) -> pd.DataFrame:
    pivot = raw.pivot(
        index=["dataset", "seed"],
        columns="method",
        values=METRICS,
    )
    rows = []

    for dataset in sorted(
        raw["dataset"].unique()
    ):
        for metric in METRICS:
            left_values = pivot.loc[
                dataset,
                (metric, left),
            ]
            right_values = pivot.loc[
                dataset,
                (metric, right),
            ]
            delta = (
                left_values
                - right_values
            ) * 100.0

            rows.append({
                "comparison": (
                    f"{left}-minus-{right}"
                ),
                "dataset": dataset,
                "metric": metric,
                "delta_mean_pp": float(
                    delta.mean()
                ),
                "delta_std_pp": float(
                    delta.std(ddof=1)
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


def report(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    pair_v20: pd.DataFrame,
    pair_alpha: pd.DataFrame,
    mechanisms: pd.DataFrame,
) -> str:
    lines = []
    lines.append("=" * 155)
    lines.append(
        "HYTG-SP-GIN v2.1 INDEPENDENT CALIBRATION — 30 ROUND ANALYSIS"
    )
    lines.append("=" * 155)

    display = raw.copy()
    for metric in METRICS:
        display[metric] *= 100.0

    lines.append("\nPER-SEED RESULTS")
    lines.append("-" * 155)
    lines.append(
        display.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    lines.append("\nMEAN ± STD")
    lines.append("-" * 155)

    for _, row in summary.iterrows():
        lines.append(
            f"\n{row['dataset']} | {row['method']}"
        )
        for metric in METRICS:
            lines.append(
                f"  {metric:20s}: "
                f"{row[f'{metric}_mean']:.2f} "
                f"± {row[f'{metric}_std']:.2f}"
            )

    for title, frame in [
        (
            "V2.1 CALIBRATION MINUS V2.0 OFFICIAL-VAL",
            pair_v20,
        ),
        (
            "V2.1 CALIBRATION MINUS ALPHA0",
            pair_alpha,
        ),
    ]:
        lines.append(f"\n{title}")
        lines.append("-" * 155)

        for _, row in frame.iterrows():
            seeds = [
                row.get(
                    f"seed{seed}_delta_pp",
                    np.nan,
                )
                for seed in [0, 1, 2]
            ]
            lines.append(
                f"{row['dataset']:8s} "
                f"{row['metric']:20s}: "
                f"mean={row['delta_mean_pp']:+.2f} pp, "
                f"W/T/L={int(row['wins'])}/"
                f"{int(row['ties'])}/"
                f"{int(row['losses'])}, "
                f"per-seed="
                f"{[round(float(x), 2) for x in seeds]}"
            )

    lines.append("\nMECHANISM")
    lines.append("-" * 155)
    lines.append(
        mechanisms.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    indexed = pair_alpha.set_index(
        ["dataset", "metric"]
    )
    lines.append("\nAUTOMATIC CHECK")
    lines.append("-" * 155)

    for dataset in sorted(
        raw["dataset"].unique()
    ):
        test_delta = float(
            indexed.loc[
                (dataset, "test_f1"),
                "delta_mean_pp",
            ]
        )
        worst_delta = float(
            indexed.loc[
                (dataset, "worst_f1"),
                "delta_mean_pp",
            ]
        )
        val_auc_delta = float(
            indexed.loc[
                (dataset, "val_auc"),
                "delta_mean_pp",
            ]
        )
        test_losses = int(
            indexed.loc[
                (dataset, "test_f1"),
                "losses",
            ]
        )

        if (
            test_delta >= 0.0
            and worst_delta >= 0.0
            and val_auc_delta >= 0.0
            and test_losses == 0
        ):
            decision = "PASS"
        elif (
            test_delta >= -0.5
            and worst_delta >= -0.5
            and test_losses <= 1
        ):
            decision = "BORDERLINE"
        else:
            decision = "FAIL"

        lines.append(
            f"{dataset}: {decision} | "
            f"Test={test_delta:+.2f} pp | "
            f"Worst={worst_delta:+.2f} pp | "
            f"ValAUC={val_auc_delta:+.2f} pp | "
            f"negative Test seeds={test_losses}"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    args = args_parser()
    output = (
        args.result_root
        / "analysis_hytg_sp_gin_v21_stage1_30r"
    )
    output.mkdir(
        parents=True,
        exist_ok=True,
    )
    bundle = (
        args.result_root
        / "hytg_sp_gin_v21_stage1_30r_analysis_bundle.zip"
    )

    rows = []
    mechanism_rows = []

    for dataset in args.datasets:
        dataset_lower = dataset.lower()

        for method, pattern in METHODS.items():
            for seed in args.seeds:
                directory = (
                    args.result_root
                    / pattern.format(
                        dataset=dataset_lower,
                        seed=seed,
                        rounds=args.rounds,
                    )
                )

                if not directory.is_dir():
                    raise FileNotFoundError(
                        directory
                    )

                rows.append(
                    global_metrics(
                        dataset,
                        method,
                        seed,
                        directory,
                        args.rounds,
                    )
                )
                mechanism_rows.append(
                    mechanism(
                        dataset,
                        method,
                        seed,
                        directory,
                        args.rounds,
                    )
                )

    raw = pd.DataFrame(rows)
    mechanisms = pd.DataFrame(
        mechanism_rows
    )
    summary = mean_std(raw)
    pair_v20 = paired(
        raw,
        "v21-calibration",
        "v20-official-val",
    )
    pair_alpha = paired(
        raw,
        "v21-calibration",
        "alpha0",
    )

    raw.to_csv(
        output / "per_seed_results.csv",
        index=False,
    )
    summary.to_csv(
        output / "mean_std.csv",
        index=False,
    )
    pair_v20.to_csv(
        output / "v21_minus_v20.csv",
        index=False,
    )
    pair_alpha.to_csv(
        output / "v21_minus_alpha0.csv",
        index=False,
    )
    mechanisms.to_csv(
        output / "mechanism.csv",
        index=False,
    )

    text = report(
        raw,
        summary,
        pair_v20,
        pair_alpha,
        mechanisms,
    )
    (output / "summary.txt").write_text(
        text,
        encoding="utf-8",
    )
    print(text)

    with zipfile.ZipFile(
        bundle,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(
            output.rglob("*")
        ):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(
                        output.parent
                    ),
                )

    print("Saved:", bundle)


if __name__ == "__main__":
    main()
