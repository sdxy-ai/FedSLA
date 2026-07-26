#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


CLIENT_CANDIDATES = {
    "round": ["round", "current_round", "curr_round", "round_idx"],
    "client": ["client_id", "client", "client_idx", "cid"],
    "val_acc": [
        "val_accuracy", "accuracy_val", "val_acc",
        "current_val_accuracy", "curr_val_accuracy",
    ],
    "val_f1": [
        "val_macro_f1", "macro_f1_val", "val_f1",
        "current_val_macro_f1", "curr_val_macro_f1",
    ],
    "val_loss": [
        "loss_val", "val_loss", "validation_loss",
        "current_val_loss", "curr_val_loss",
    ],
    "test_acc": [
        "test_accuracy", "accuracy_test", "test_acc",
    ],
    "test_f1": [
        "test_macro_f1", "macro_f1_test", "test_f1",
    ],
}


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    exact = {str(c).lower(): str(c) for c in frame.columns}
    normalized = {normalize(c): str(c) for c in frame.columns}

    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    for candidate in candidates:
        key = normalize(candidate)
        if key in normalized:
            return normalized[key]

    if required:
        raise KeyError(
            f"Missing one of {list(candidates)}; "
            f"available columns={list(frame.columns)}"
        )
    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def load_client_metrics(
    exp_dir: Path,
    label: str,
) -> pd.DataFrame:
    path = exp_dir / "client_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)

    source = pd.read_csv(path)
    columns = {
        key: find_column(
            source,
            candidates,
            required=key in {"round", "client", "val_acc", "val_f1"},
        )
        for key, candidates in CLIENT_CANDIDATES.items()
    }

    result = pd.DataFrame({
        "round": numeric(source[columns["round"]]),
        "client": numeric(source[columns["client"]]),
        f"val_acc_{label}": numeric(source[columns["val_acc"]]),
        f"val_f1_{label}": numeric(source[columns["val_f1"]]),
    })

    if columns["val_loss"] is not None:
        result[f"val_loss_{label}"] = numeric(
            source[columns["val_loss"]]
        )
    else:
        result[f"val_loss_{label}"] = np.nan

    for key in ["test_acc", "test_f1"]:
        column = columns[key]
        result[f"{key}_{label}"] = (
            numeric(source[column])
            if column is not None
            else np.nan
        )

    return (
        result.dropna(subset=["round", "client"])
        .drop_duplicates(["round", "client"], keep="last")
        .sort_values(["round", "client"])
        .reset_index(drop=True)
    )


def load_route_rows(route_dir: Path) -> pd.DataFrame:
    files = sorted(route_dir.glob("round_*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No round_*.npz files in {route_dir}"
        )

    rows: list[dict[str, float]] = []

    for path in files:
        data = np.load(path, allow_pickle=False)

        if "round" in data:
            route_round = int(np.asarray(data["round"]).item())
        else:
            route_round = int(path.stem.split("_")[-1])

        client_ids = (
            np.asarray(data["client_ids"], dtype=int)
            if "client_ids" in data
            else None
        )

        lambdas = np.asarray(
            data["band_lambdas"],
            dtype=np.float64,
        )
        retention = np.asarray(
            data["self_retention"],
            dtype=np.float64,
        )

        # Expected shape is [bands, clients]. If a local version stores
        # [clients, bands], orient by client_ids when possible.
        if lambdas.ndim == 1:
            lambdas = lambdas[None, :]
        if retention.ndim == 1:
            retention = retention[None, :]

        if client_ids is None:
            possible_clients = max(lambdas.shape)
            client_ids = np.arange(possible_clients, dtype=int)

        n_clients = len(client_ids)

        def orient(array: np.ndarray) -> np.ndarray:
            if array.ndim == 1:
                array = array[None, :]
            if array.shape[-1] == n_clients:
                return array
            if array.shape[0] == n_clients:
                return array.T
            raise ValueError(
                f"Cannot orient array shape={array.shape} "
                f"for {n_clients} clients in {path}"
            )

        lambdas = orient(lambdas)
        retention = orient(retention)

        optional: dict[str, np.ndarray] = {}
        for key in [
            "agreement",
            "raw_agreement",
            "agreement_gate",
            "peer_confidence",
            "stability",
            "effective_neighbors",
            "peer_gap",
        ]:
            if key in data:
                optional[key] = orient(
                    np.asarray(data[key], dtype=np.float64)
                )

        for index, client_id in enumerate(client_ids.tolist()):
            item: dict[str, float] = {
                "route_round": float(route_round),
                "client": float(client_id),
                "route_lambda": float(
                    lambdas[:, index].mean()
                ),
                "self_retention": float(
                    retention[:, index].mean()
                ),
                "effective_peer_strength": float(
                    (
                        lambdas[:, index]
                        * (1.0 - retention[:, index])
                    ).mean()
                ),
                "effective_self_strength": float(
                    (
                        lambdas[:, index]
                        * retention[:, index]
                    ).mean()
                ),
            }
            for key, array in optional.items():
                item[key] = float(array[:, index].mean())
            rows.append(item)

    return pd.DataFrame(rows).sort_values(
        ["route_round", "client"]
    ).reset_index(drop=True)


def safe_corr(
    frame: pd.DataFrame,
    x: str,
    y: str,
    method: str,
) -> float:
    pair = frame[[x, y]].dropna()
    if len(pair) < 3:
        return math.nan
    if pair[x].nunique() < 2 or pair[y].nunique() < 2:
        return math.nan
    return float(pair[x].corr(pair[y], method=method))


def summarize_delta(
    frame: pd.DataFrame,
    mask: pd.Series,
    name: str,
) -> dict[str, float | str]:
    selected = frame[mask].copy()
    result: dict[str, float | str] = {
        "window": name,
        "rows": float(len(selected)),
    }

    for metric in ["val_acc", "val_f1", "val_loss"]:
        delta = f"delta_{metric}"
        if delta not in selected:
            continue
        values = selected[delta].dropna().to_numpy(float)
        if values.size == 0:
            result[f"{metric}_mean_delta"] = math.nan
            result[f"{metric}_max_abs_delta"] = math.nan
            result[f"{metric}_exact_tie_rate"] = math.nan
            result[f"{metric}_hard_better_rate"] = math.nan
            result[f"{metric}_global_better_rate"] = math.nan
            continue

        # Positive means Hard is better for acc/F1.
        # For loss, negative means Hard is better.
        result[f"{metric}_mean_delta"] = float(values.mean())
        result[f"{metric}_max_abs_delta"] = float(
            np.max(np.abs(values))
        )
        result[f"{metric}_exact_tie_rate"] = float(
            np.isclose(values, 0.0, atol=1e-12, rtol=0.0).mean()
        )

        if metric == "val_loss":
            result[f"{metric}_hard_better_rate"] = float(
                (values < -1e-12).mean()
            )
            result[f"{metric}_global_better_rate"] = float(
                (values > 1e-12).mean()
            )
        else:
            result[f"{metric}_hard_better_rate"] = float(
                (values > 1e-12).mean()
            )
            result[f"{metric}_global_better_rate"] = float(
                (values < -1e-12).mean()
            )

    return result


def classify(
    summaries: list[dict[str, float | str]],
    correlations: dict[str, float],
    route: pd.DataFrame,
) -> tuple[str, list[str]]:
    active = next(
        item for item in summaries
        if item["window"] == "active_rounds"
    )
    last = next(
        item for item in summaries
        if item["window"] == "last_10_rounds"
    )

    tie_acc = float(active.get("val_acc_exact_tie_rate", math.nan))
    tie_f1 = float(active.get("val_f1_exact_tie_rate", math.nan))
    max_acc = float(active.get("val_acc_max_abs_delta", math.nan))
    max_f1 = float(active.get("val_f1_max_abs_delta", math.nan))
    loss_delta = float(
        last.get("val_loss_mean_delta", math.nan)
    )
    peer_strength = float(
        route["effective_peer_strength"].mean()
    )

    reasons = [
        f"Active-round Val Acc exact-tie rate: {tie_acc:.3f}",
        f"Active-round Val F1 exact-tie rate: {tie_f1:.3f}",
        f"Active-round max |Val Acc delta|: {max_acc:.6f}",
        f"Active-round max |Val F1 delta|: {max_f1:.6f}",
        f"Last-10 mean Hard-Global Val loss delta: {loss_delta:.8f}",
        f"Mean effective peer strength: {peer_strength:.6f}",
        (
            "Spearman(peer strength, next-round F1 delta): "
            f"{correlations.get('next_f1_spearman', math.nan):.4f}"
        ),
        (
            "Spearman(peer strength, next-round loss improvement): "
            f"{correlations.get('next_loss_improvement_spearman', math.nan):.4f}"
        ),
    ]

    # Nearly all predictions/metrics are identical and loss barely moves:
    # the current routed model is too close to the global model.
    if (
        tie_acc >= 0.90
        and tie_f1 >= 0.90
        and (
            not math.isfinite(loss_delta)
            or abs(loss_delta) <= 1e-4
        )
    ):
        return "ROUTING_INTERVENTION_TOO_WEAK", reasons

    next_f1 = correlations.get("next_f1_spearman", math.nan)
    next_loss = correlations.get(
        "next_loss_improvement_spearman",
        math.nan,
    )

    if (
        math.isfinite(next_f1)
        and next_f1 <= -0.10
    ) or (
        math.isfinite(next_loss)
        and next_loss <= -0.10
    ):
        return "ROUTE_STRENGTH_ASSOCIATED_WITH_HARM", reasons

    if (
        (math.isfinite(next_f1) and next_f1 >= 0.10)
        or (math.isfinite(next_loss) and next_loss >= 0.10)
    ):
        return "ROUTING_SIGNAL_PROMISING_RUN_SEED4", reasons

    return "ROUTING_SIGNAL_NOT_PREDICTIVE", reasons


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose whether Hard-BSCR meaningfully intervenes over "
            "Global-Cheb, and whether route strength predicts validation gain."
        )
    )
    parser.add_argument("--global-dir", type=Path, required=True)
    parser.add_argument("--hard-dir", type=Path, required=True)
    parser.add_argument(
        "--route-dir",
        type=Path,
        default=None,
        help=(
            "Defaults to HARD_DIR/bscr_routes."
        ),
    )
    parser.add_argument(
        "--active-start",
        type=int,
        default=3,
        help=(
            "First round evaluated after full Hard-BSCR routing starts."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    global_metrics = load_client_metrics(
        args.global_dir,
        "global",
    )
    hard_metrics = load_client_metrics(
        args.hard_dir,
        "hard",
    )

    merged = global_metrics.merge(
        hard_metrics,
        on=["round", "client"],
        how="inner",
        validate="one_to_one",
    )

    for metric in ["val_acc", "val_f1", "val_loss"]:
        merged[f"delta_{metric}"] = (
            merged[f"{metric}_hard"]
            - merged[f"{metric}_global"]
        )

    route_dir = (
        args.route_dir
        if args.route_dir is not None
        else args.hard_dir / "bscr_routes"
    )
    route = load_route_rows(route_dir)

    # Route from server round r affects the client evaluation at r+1.
    next_effect = route.copy()
    next_effect["round"] = next_effect["route_round"] + 1.0
    aligned_next = next_effect.merge(
        merged,
        on=["round", "client"],
        how="inner",
    )
    aligned_next["loss_improvement"] = (
        -aligned_next["delta_val_loss"]
    )

    # Also report same-round correlations to detect a local ordering mismatch.
    same_effect = route.rename(
        columns={"route_round": "round"}
    ).merge(
        merged,
        on=["round", "client"],
        how="inner",
    )
    same_effect["loss_improvement"] = (
        -same_effect["delta_val_loss"]
    )

    correlations = {
        "next_f1_pearson": safe_corr(
            aligned_next,
            "effective_peer_strength",
            "delta_val_f1",
            "pearson",
        ),
        "next_f1_spearman": safe_corr(
            aligned_next,
            "effective_peer_strength",
            "delta_val_f1",
            "spearman",
        ),
        "next_acc_spearman": safe_corr(
            aligned_next,
            "effective_peer_strength",
            "delta_val_acc",
            "spearman",
        ),
        "next_loss_improvement_spearman": safe_corr(
            aligned_next,
            "effective_peer_strength",
            "loss_improvement",
            "spearman",
        ),
        "next_agreement_f1_spearman": safe_corr(
            aligned_next,
            "agreement",
            "delta_val_f1",
            "spearman",
        ),
        "next_confidence_f1_spearman": safe_corr(
            aligned_next,
            "peer_confidence",
            "delta_val_f1",
            "spearman",
        ),
        "same_f1_spearman": safe_corr(
            same_effect,
            "effective_peer_strength",
            "delta_val_f1",
            "spearman",
        ),
        "same_loss_improvement_spearman": safe_corr(
            same_effect,
            "effective_peer_strength",
            "loss_improvement",
            "spearman",
        ),
    }

    max_round = int(merged["round"].max())
    summaries = [
        summarize_delta(
            merged,
            pd.Series(True, index=merged.index),
            "all_rounds",
        ),
        summarize_delta(
            merged,
            merged["round"] >= args.active_start,
            "active_rounds",
        ),
        summarize_delta(
            merged,
            merged["round"] >= max_round - 9,
            "last_10_rounds",
        ),
    ]

    decision, reasons = classify(
        summaries,
        correlations,
        route,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(
        args.output_dir / "hard_vs_global_client_deltas.csv",
        index=False,
    )
    route.to_csv(
        args.output_dir / "hard_bscr_route_strength_by_client.csv",
        index=False,
    )
    aligned_next.to_csv(
        args.output_dir / "route_to_next_round_effect.csv",
        index=False,
    )
    pd.DataFrame(summaries).to_csv(
        args.output_dir / "intervention_summary.csv",
        index=False,
    )

    report = {
        "decision": decision,
        "reasons": reasons,
        "correlations": correlations,
        "summaries": summaries,
        "route_summary": {
            "rows": int(len(route)),
            "mean_lambda": float(
                route["route_lambda"].mean()
            ),
            "mean_effective_peer_strength": float(
                route["effective_peer_strength"].mean()
            ),
            "mean_effective_self_strength": float(
                route["effective_self_strength"].mean()
            ),
            "mean_self_retention": float(
                route["self_retention"].mean()
            ),
        },
    }
    (
        args.output_dir / "intervention_decision.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    print("=" * 96)
    print("Hard-BSCR intervention diagnostic vs Global-Cheb")
    print("=" * 96)
    for summary in summaries:
        print(f"\n[{summary['window']}] rows={int(summary['rows'])}")
        for metric in ["val_acc", "val_f1", "val_loss"]:
            mean = float(
                summary.get(f"{metric}_mean_delta", math.nan)
            )
            max_abs = float(
                summary.get(f"{metric}_max_abs_delta", math.nan)
            )
            tie = float(
                summary.get(f"{metric}_exact_tie_rate", math.nan)
            )
            hard_better = float(
                summary.get(
                    f"{metric}_hard_better_rate",
                    math.nan,
                )
            )
            print(
                f"  {metric:8s}: "
                f"mean_delta={mean:+.8f} "
                f"max_abs={max_abs:.8f} "
                f"tie_rate={tie:.3f} "
                f"hard_better={hard_better:.3f}"
            )

    print("\n[route strength]")
    print(
        "  mean lambda              : "
        f"{route['route_lambda'].mean():.6f}"
    )
    print(
        "  mean effective peer      : "
        f"{route['effective_peer_strength'].mean():.6f}"
    )
    print(
        "  mean effective self      : "
        f"{route['effective_self_strength'].mean():.6f}"
    )
    print(
        "  mean self retention      : "
        f"{route['self_retention'].mean():.6f}"
    )

    print("\n[route → next-round validation effect]")
    for key, value in correlations.items():
        print(f"  {key:40s}: {value:.6f}")

    print("\n" + "-" * 96)
    print(f"DECISION: {decision}")
    for reason in reasons:
        print(f"- {reason}")
    print(f"\nSaved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())