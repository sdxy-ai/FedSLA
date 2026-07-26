from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RESULT_ROOT = Path("results")
OUTPUT_DIR = RESULT_ROOT / "analysis_hytg_sp_gin_v20_100r"
BUNDLE_PATH = RESULT_ROOT / "hytg_sp_gin_v20_100r_analysis_bundle.zip"

SEEDS = [0, 1, 2]

METHODS = {
    "v20-alpha0": (
        "topo10_hytg_sp_gin_v20_alpha0_100r_proteins_"
        "hytg_sp_gin_100r_seed_{seed}"
    ),
    "v20-graph-spectral": (
        "topo10_hytg_sp_gin_v20_graph_spectral_readout_100r_"
        "proteins_hytg_sp_gin_100r_seed_{seed}"
    ),
}

PRIMARY_METRICS = [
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


def resolve_column(
    frame: pd.DataFrame,
    candidates: list[str],
    required: bool = True,
) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    if required:
        raise KeyError(
            "None of the candidate columns exists: "
            f"{candidates}. Available columns: "
            f"{frame.columns.tolist()}"
        )

    return None


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)

    if not math.isfinite(result):
        return float(default)

    return result


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []

    records: list[dict[str, Any]] = []

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        records.append(json.loads(line))

    return records


def metric_mean(
    frame: pd.DataFrame,
    column: str,
    tail: int | None = None,
) -> float:
    source = frame if tail is None else frame.tail(tail)

    return float(
        pd.to_numeric(
            source[column],
            errors="coerce",
        ).mean()
    )


def selected_row(
    frame: pd.DataFrame,
    round_col: str,
    val_f1_col: str,
) -> pd.Series:
    # Select by validation Macro-F1 only.
    # Earlier round wins when validation scores tie.
    return (
        frame.sort_values(
            [val_f1_col, round_col],
            ascending=[False, True],
            kind="mergesort",
        )
        .iloc[0]
    )


def analyze_global_metrics(
    method: str,
    seed: int,
    result_dir: Path,
) -> dict[str, Any]:
    metrics_path = result_dir / "metrics.csv"

    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)

    frame = pd.read_csv(metrics_path)

    if frame.empty:
        raise RuntimeError(
            f"{metrics_path} is empty"
        )

    round_col = resolve_column(
        frame,
        ["current_round", "round"],
    )

    round_values = pd.to_numeric(
        frame[round_col],
        errors="coerce",
    )

    if round_values.isna().any():
        raise RuntimeError(
            f"{metrics_path} contains invalid round values"
        )

    unique_rounds = sorted(
        set(
            round_values
            .astype(int)
            .tolist()
        )
    )

    # Some trainer versions save one initial evaluation row,
    # while others save exactly one row per communication round.
    # Therefore a 100-round experiment may contain either
    # 100 or 101 unique metric rows.
    if len(unique_rounds) < 100:
        raise RuntimeError(
            f"{metrics_path} appears incomplete: "
            f"only {len(unique_rounds)} unique rounds, "
            f"row_count={len(frame)}, "
            f"round_min={min(unique_rounds)}, "
            f"round_max={max(unique_rounds)}"
        )

    if len(unique_rounds) > 101:
        print(
            f"[WARNING] {metrics_path} has "
            f"{len(unique_rounds)} unique rounds; "
            "continuing with all available rows."
        )

    if len(frame) != len(unique_rounds):
        print(
            f"[WARNING] {metrics_path} has duplicate "
            f"round records: rows={len(frame)}, "
            f"unique_rounds={len(unique_rounds)}"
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

    selected = selected_row(
        frame,
        round_col,
        val_f1_col,
    )

    upload_col = resolve_column(
        frame,
        [
            "current_upload_params",
            "upload_params",
        ],
        required=False,
    )
    download_col = resolve_column(
        frame,
        [
            "current_download_params",
            "download_params",
        ],
        required=False,
    )

    return {
        "method": method,
        "seed": seed,
        "result_dir": str(result_dir),
        "round_count": int(len(unique_rounds)),
        "selected_round": int(
            selected[round_col]
        ),
        "val_f1": finite_float(
            selected[val_f1_col]
        ),
        "test_f1": finite_float(
            selected[test_f1_col]
        ),
        "worst_f1": finite_float(
            selected[worst_f1_col]
        ),
        "val_acc": finite_float(
            selected[val_acc_col]
        ),
        "test_acc": finite_float(
            selected[test_acc_col]
        ),
        "worst_acc": finite_float(
            selected[worst_acc_col]
        ),
        "last10_val_f1": metric_mean(
            frame,
            val_f1_col,
            tail=10,
        ),
        "last20_val_f1": metric_mean(
            frame,
            val_f1_col,
            tail=20,
        ),
        "val_auc": metric_mean(
            frame,
            val_f1_col,
        ),
        "last10_test_f1": metric_mean(
            frame,
            test_f1_col,
            tail=10,
        ),
        "last20_test_f1": metric_mean(
            frame,
            test_f1_col,
            tail=20,
        ),
        "last10_worst_f1": metric_mean(
            frame,
            worst_f1_col,
            tail=10,
        ),
        "last20_worst_f1": metric_mean(
            frame,
            worst_f1_col,
            tail=20,
        ),
        "upload": (
            finite_float(selected[upload_col])
            if upload_col is not None
            else 0.0
        ),
        "download": (
            finite_float(selected[download_col])
            if download_col is not None
            else 0.0
        ),
    }


def analyze_spectral_mechanism(
    method: str,
    seed: int,
    result_dir: Path,
) -> dict[str, Any]:
    records = read_jsonl(
        result_dir / "hytg_clusters.jsonl"
    )

    if not records:
        return {
            "method": method,
            "seed": seed,
            "snapshot_count": 0,
            "cluster_count_unique": "",
            "acceptance_rate": 0.0,
            "nonzero_gate_rate": 0.0,
            "selected_gamma_mean": 0.0,
            "selected_gamma_nonzero_mean": 0.0,
            "gamma_cap_mean": 0.0,
            "macro_f1_accept_count": 0,
            "loss_accept_count": 0,
            "parameter_count_unique": "",
            "response_norm_last_mean": 0.0,
        }

    rows: list[dict[str, Any]] = []
    cluster_counts: list[int] = []

    for record in records:
        cluster_counts.append(
            len(record.get("cluster_indices", []))
        )
        round_id = int(record.get("round", -1))

        items = record.get(
            "spectral_readouts",
            [],
        )

        # Alpha0 may have only compatibility records.
        if not items:
            items = record.get(
                "adapter_gates",
                [],
            )

        for item in items:
            selected_gamma = finite_float(
                item.get(
                    "selected_gamma",
                    item.get(
                        "applied_gate",
                        0.0,
                    ),
                )
            )
            gamma_cap = finite_float(
                item.get(
                    "gamma_cap",
                    item.get(
                        "candidate_gate",
                        0.0,
                    ),
                )
            )
            accepted = int(
                item.get(
                    "accepted",
                    selected_gamma > 0.0,
                )
            )

            rows.append({
                "round": round_id,
                "client_id": int(
                    item.get("client_id", -1)
                ),
                "selected_gamma": selected_gamma,
                "gamma_cap": gamma_cap,
                "accepted": accepted,
                "accept_reason": str(
                    item.get(
                        "accept_reason",
                        "",
                    )
                ),
                "val_macro_f1_gain": finite_float(
                    item.get(
                        "val_macro_f1_gain",
                        item.get(
                            "val_macro_f1_gain",
                            0.0,
                        ),
                    )
                ),
                "val_loss_gain": finite_float(
                    item.get(
                        "val_loss_relative_gain",
                        item.get(
                            "val_relative_gain",
                            0.0,
                        ),
                    )
                ),
                "parameter_count": int(
                    item.get(
                        "parameter_count",
                        item.get(
                            "adapter_parameter_count",
                            0,
                        ),
                    )
                ),
                "response_norm": finite_float(
                    item.get(
                        "response_norm",
                        0.0,
                    )
                ),
            })

    if not rows:
        frame = pd.DataFrame()
    else:
        frame = pd.DataFrame(rows)

    if frame.empty:
        accepted_mean = 0.0
        nonzero_rate = 0.0
        selected_mean = 0.0
        nonzero_mean = 0.0
        cap_mean = 0.0
        macro_count = 0
        loss_count = 0
        parameter_counts: list[int] = []
        response_last = 0.0
    else:
        accepted_mean = float(
            frame["accepted"].mean()
        )
        nonzero_mask = (
            frame["selected_gamma"] > 1e-12
        )
        nonzero_rate = float(
            nonzero_mask.mean()
        )
        selected_mean = float(
            frame["selected_gamma"].mean()
        )
        nonzero_mean = (
            float(
                frame.loc[
                    nonzero_mask,
                    "selected_gamma",
                ].mean()
            )
            if nonzero_mask.any()
            else 0.0
        )
        cap_mean = float(
            frame["gamma_cap"].mean()
        )
        macro_count = int(
            (
                frame["accept_reason"]
                == "macro_f1"
            ).sum()
        )
        loss_count = int(
            (
                frame["accept_reason"]
                == "loss_with_non_degrading_f1"
            ).sum()
        )
        parameter_counts = sorted(
            {
                int(value)
                for value in frame[
                    "parameter_count"
                ].tolist()
            }
        )

        last_round = int(
            frame["round"].max()
        )
        response_last = float(
            frame.loc[
                frame["round"] == last_round,
                "response_norm",
            ].mean()
        )

    return {
        "method": method,
        "seed": seed,
        "snapshot_count": len(records),
        "cluster_count_unique": ",".join(
            str(value)
            for value in sorted(
                set(cluster_counts)
            )
        ),
        "acceptance_rate": accepted_mean,
        "nonzero_gate_rate": nonzero_rate,
        "selected_gamma_mean": selected_mean,
        "selected_gamma_nonzero_mean": (
            nonzero_mean
        ),
        "gamma_cap_mean": cap_mean,
        "macro_f1_accept_count": macro_count,
        "loss_accept_count": loss_count,
        "parameter_count_unique": ",".join(
            str(value)
            for value in parameter_counts
        ),
        "response_norm_last_mean": (
            response_last
        ),
    }


def analyze_per_client_selected_round(
    method: str,
    seed: int,
    result_dir: Path,
    selected_round_value: int,
) -> pd.DataFrame:
    path = result_dir / "client_metrics.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    round_col = resolve_column(
        frame,
        ["current_round", "round"],
    )
    client_col = resolve_column(
        frame,
        ["client_id", "client"],
    )

    test_f1_col = resolve_column(
        frame,
        [
            "test_macro_f1",
            "current_test_macro_f1",
            "macro_f1_test",
        ],
    )
    test_acc_col = resolve_column(
        frame,
        [
            "test_accuracy",
            "current_test_accuracy",
            "accuracy_test",
        ],
        required=False,
    )

    selected = frame[
        frame[round_col]
        == selected_round_value
    ].copy()

    output = pd.DataFrame({
        "method": method,
        "seed": seed,
        "selected_round": (
            selected_round_value
        ),
        "client_id": selected[
            client_col
        ].astype(int),
        "test_f1": pd.to_numeric(
            selected[test_f1_col],
            errors="coerce",
        ),
    })

    if test_acc_col is not None:
        output["test_acc"] = pd.to_numeric(
            selected[test_acc_col],
            errors="coerce",
        )
    else:
        output["test_acc"] = np.nan

    return output


def mean_std_table(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for method, group in raw.groupby(
        "method"
    ):
        row: dict[str, Any] = {
            "method": method,
            "seed_count": len(group),
        }

        for metric in PRIMARY_METRICS:
            values = (
                group[metric]
                .to_numpy(dtype=float)
                * 100.0
            )
            row[f"{metric}_mean"] = float(
                values.mean()
            )
            row[f"{metric}_std"] = float(
                values.std(ddof=1)
            )

        row["upload_mean"] = float(
            group["upload"].mean()
        )
        row["download_mean"] = float(
            group["download"].mean()
        )
        rows.append(row)

    return pd.DataFrame(rows)


def paired_table(
    raw: pd.DataFrame,
) -> pd.DataFrame:
    pivot = raw.pivot(
        index="seed",
        columns="method",
        values=PRIMARY_METRICS,
    )

    rows: list[dict[str, Any]] = []

    for metric in PRIMARY_METRICS:
        method_values = pivot[
            (
                metric,
                "v20-graph-spectral",
            )
        ]
        control_values = pivot[
            (
                metric,
                "v20-alpha0",
            )
        ]

        delta = (
            method_values - control_values
        ) * 100.0

        rows.append({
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
            "seed0_delta_pp": float(
                delta.loc[0]
            ),
            "seed1_delta_pp": float(
                delta.loc[1]
            ),
            "seed2_delta_pp": float(
                delta.loc[2]
            ),
        })

    return pd.DataFrame(rows)


def paired_client_table(
    client_frame: pd.DataFrame,
) -> pd.DataFrame:
    pivot = client_frame.pivot_table(
        index=["seed", "client_id"],
        columns="method",
        values="test_f1",
        aggfunc="first",
    ).reset_index()

    pivot["delta_test_f1_pp"] = 100.0 * (
        pivot["v20-graph-spectral"]
        - pivot["v20-alpha0"]
    )

    return pivot.sort_values(
        ["seed", "delta_test_f1_pp"],
        ascending=[True, True],
    )


def format_summary(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    mechanism: pd.DataFrame,
    client_paired: pd.DataFrame,
) -> str:
    lines: list[str] = []

    lines.append("=" * 150)
    lines.append(
        "HYTG-SP-GIN v2.0 — 100-ROUND ANALYSIS"
    )
    lines.append("=" * 150)

    display = raw[
        [
            "method",
            "seed",
            "selected_round",
            "val_f1",
            "test_f1",
            "worst_f1",
            "last10_val_f1",
            "last20_val_f1",
            "val_auc",
            "last10_test_f1",
            "last10_worst_f1",
            "upload",
            "download",
        ]
    ].copy()

    percentage_columns = [
        "val_f1",
        "test_f1",
        "worst_f1",
        "last10_val_f1",
        "last20_val_f1",
        "val_auc",
        "last10_test_f1",
        "last10_worst_f1",
    ]

    for column in percentage_columns:
        display[column] *= 100.0

    lines.append("\nPER-SEED RESULTS")
    lines.append("-" * 150)
    lines.append(
        display.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    lines.append("\nMEAN ± STD")
    lines.append("-" * 150)

    for _, row in summary.iterrows():
        lines.append(f"\n{row['method']}")

        for metric in PRIMARY_METRICS:
            lines.append(
                f"  {metric:22s}: "
                f"{row[f'{metric}_mean']:.2f} "
                f"± {row[f'{metric}_std']:.2f}"
            )

        lines.append(
            f"  upload                : "
            f"{row['upload_mean']:.0f}"
        )
        lines.append(
            f"  download              : "
            f"{row['download_mean']:.0f}"
        )

    lines.append(
        "\nPAIRED: GRAPH SPECTRAL MINUS ALPHA0"
    )
    lines.append("-" * 150)

    for _, row in paired.iterrows():
        lines.append(
            f"{row['metric']:22s}: "
            f"mean={row['delta_mean_pp']:+.2f} pp, "
            f"std={row['delta_std_pp']:.2f}, "
            f"W/T/L="
            f"{int(row['wins'])}/"
            f"{int(row['ties'])}/"
            f"{int(row['losses'])}, "
            f"per-seed=["
            f"{row['seed0_delta_pp']:+.2f}, "
            f"{row['seed1_delta_pp']:+.2f}, "
            f"{row['seed2_delta_pp']:+.2f}]"
        )

    lines.append("\nSPECTRAL MECHANISM")
    lines.append("-" * 150)
    lines.append(
        mechanism.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    lines.append(
        "\nCLIENT-LEVEL SELECTED-ROUND DELTAS"
    )
    lines.append("-" * 150)

    for seed in SEEDS:
        subset = client_paired[
            client_paired["seed"] == seed
        ]

        lines.append(f"\nseed={seed}")
        lines.append(
            subset.to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.6f}"
                ),
            )
        )

    # Automatic decision.
    paired_index = paired.set_index("metric")

    test_delta = float(
        paired_index.loc[
            "test_f1",
            "delta_mean_pp",
        ]
    )
    worst_delta = float(
        paired_index.loc[
            "worst_f1",
            "delta_mean_pp",
        ]
    )
    last10_delta = float(
        paired_index.loc[
            "last10_val_f1",
            "delta_mean_pp",
        ]
    )
    last20_delta = float(
        paired_index.loc[
            "last20_val_f1",
            "delta_mean_pp",
        ]
    )
    auc_delta = float(
        paired_index.loc[
            "val_auc",
            "delta_mean_pp",
        ]
    )

    test_losses = int(
        paired_index.loc[
            "test_f1",
            "losses",
        ]
    )
    worst_losses = int(
        paired_index.loc[
            "worst_f1",
            "losses",
        ]
    )

    pass_main = bool(
        test_delta >= 0.30
        and worst_delta >= 1.00
        and (
            last10_delta > 0.0
            or last20_delta > 0.0
        )
        and auc_delta > 0.0
        and test_losses == 0
        and worst_losses == 0
    )

    pass_safe = bool(
        test_delta >= 0.0
        and worst_delta >= 0.0
        and last10_delta >= 0.0
        and auc_delta >= 0.0
        and test_losses <= 1
        and worst_losses <= 1
    )

    lines.append("\nAUTOMATIC DECISION")
    lines.append("-" * 150)
    lines.append(
        f"mean Test F1 delta       : "
        f"{test_delta:+.2f} pp"
    )
    lines.append(
        f"mean Worst F1 delta      : "
        f"{worst_delta:+.2f} pp"
    )
    lines.append(
        f"mean Last-10 Val delta   : "
        f"{last10_delta:+.2f} pp"
    )
    lines.append(
        f"mean Last-20 Val delta   : "
        f"{last20_delta:+.2f} pp"
    )
    lines.append(
        f"mean Val AUC delta       : "
        f"{auc_delta:+.2f} pp"
    )
    lines.append(
        f"Test negative seeds      : "
        f"{test_losses}"
    )
    lines.append(
        f"Worst negative seeds     : "
        f"{worst_losses}"
    )

    if pass_main:
        decision = (
            "PASS_MAIN_METHOD_CANDIDATE"
        )
    elif pass_safe:
        decision = (
            "PASS_SAFE_BUT_GAIN_MODEST"
        )
    else:
        decision = (
            "FAIL_OR_REQUIRES_REDESIGN"
        )

    lines.append(f"\nDECISION: {decision}")

    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    global_rows: list[dict[str, Any]] = []
    mechanism_rows: list[dict[str, Any]] = []
    client_frames: list[pd.DataFrame] = []

    for method, pattern in METHODS.items():
        for seed in SEEDS:
            result_dir = (
                RESULT_ROOT
                / pattern.format(seed=seed)
            )

            if not result_dir.is_dir():
                raise FileNotFoundError(
                    result_dir
                )

            global_row = analyze_global_metrics(
                method,
                seed,
                result_dir,
            )
            global_rows.append(global_row)

            mechanism_rows.append(
                analyze_spectral_mechanism(
                    method,
                    seed,
                    result_dir,
                )
            )

            client_frames.append(
                analyze_per_client_selected_round(
                    method=method,
                    seed=seed,
                    result_dir=result_dir,
                    selected_round_value=int(
                        global_row[
                            "selected_round"
                        ]
                    ),
                )
            )

    raw = pd.DataFrame(global_rows)
    mechanism = pd.DataFrame(
        mechanism_rows
    )
    client_frame = pd.concat(
        client_frames,
        ignore_index=True,
    )

    summary = mean_std_table(raw)
    paired = paired_table(raw)
    client_paired = paired_client_table(
        client_frame
    )

    raw.to_csv(
        OUTPUT_DIR
        / "per_seed_global_results.csv",
        index=False,
    )
    summary.to_csv(
        OUTPUT_DIR
        / "mean_std_results.csv",
        index=False,
    )
    paired.to_csv(
        OUTPUT_DIR
        / "paired_global_deltas.csv",
        index=False,
    )
    mechanism.to_csv(
        OUTPUT_DIR
        / "spectral_mechanism_summary.csv",
        index=False,
    )
    client_frame.to_csv(
        OUTPUT_DIR
        / "per_client_selected_round.csv",
        index=False,
    )
    client_paired.to_csv(
        OUTPUT_DIR
        / "paired_client_deltas.csv",
        index=False,
    )

    summary_text = format_summary(
        raw=raw,
        summary=summary,
        paired=paired,
        mechanism=mechanism,
        client_paired=client_paired,
    )

    summary_path = (
        OUTPUT_DIR / "summary.txt"
    )
    summary_path.write_text(
        summary_text,
        encoding="utf-8",
    )

    print(summary_text)

    with zipfile.ZipFile(
        BUNDLE_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(
            OUTPUT_DIR.rglob("*")
        ):
            if path.is_file():
                archive.write(
                    path,
                    path.relative_to(
                        OUTPUT_DIR.parent
                    ),
                )

    print("=" * 150)
    print("Saved analysis directory:")
    print(OUTPUT_DIR)
    print("\nSaved upload bundle:")
    print(BUNDLE_PATH)


if __name__ == "__main__":
    main()
