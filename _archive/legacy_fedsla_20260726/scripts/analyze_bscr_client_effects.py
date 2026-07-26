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


CLIENT_COLUMNS = {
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
}


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[str]:
    exact = {str(c).lower(): str(c) for c in frame.columns}
    compact = {normalize(c): str(c) for c in frame.columns}

    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    for candidate in candidates:
        key = normalize(candidate)
        if key in compact:
            return compact[key]

    if required:
        raise KeyError(
            f"Missing one of {list(candidates)}; "
            f"available={list(frame.columns)}"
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
    round_col = find_column(source, CLIENT_COLUMNS["round"])
    client_col = find_column(source, CLIENT_COLUMNS["client"])
    acc_col = find_column(source, CLIENT_COLUMNS["val_acc"])
    f1_col = find_column(source, CLIENT_COLUMNS["val_f1"])

    return (
        pd.DataFrame({
            "round": numeric(source[round_col]),
            "client": numeric(source[client_col]),
            f"val_acc_{label}": numeric(source[acc_col]),
            f"val_f1_{label}": numeric(source[f1_col]),
        })
        .dropna(subset=["round", "client"])
        .drop_duplicates(["round", "client"], keep="last")
        .sort_values(["round", "client"])
        .reset_index(drop=True)
    )


def orient(
    array: np.ndarray,
    n_clients: int,
    path: Path,
) -> np.ndarray:
    if array.ndim == 1:
        array = array[None, :]
    if array.shape[-1] == n_clients:
        return array
    if array.shape[0] == n_clients:
        return array.T
    raise ValueError(
        f"Cannot orient shape={array.shape} "
        f"for {n_clients} clients in {path}"
    )


def load_routes(route_dir: Path) -> pd.DataFrame:
    files = sorted(route_dir.glob("round_*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No round_*.npz files under {route_dir}"
        )

    rows: list[dict[str, float]] = []
    for path in files:
        data = np.load(path, allow_pickle=False)
        route_round = (
            int(np.asarray(data["round"]).item())
            if "round" in data
            else int(path.stem.split("_")[-1])
        )

        if "client_ids" in data:
            client_ids = np.asarray(
                data["client_ids"],
                dtype=int,
            )
        else:
            reference = np.asarray(
                data["band_lambdas"],
            )
            n = int(max(reference.shape))
            client_ids = np.arange(n, dtype=int)

        n_clients = len(client_ids)

        arrays: dict[str, np.ndarray] = {}
        for key in [
            "band_lambdas",
            "lambda_self",
            "lambda_peer",
            "self_retention",
            "agreement",
            "raw_agreement",
            "peer_confidence",
            "stability",
            "effective_neighbors",
            "peer_gap",
        ]:
            if key in data:
                arrays[key] = orient(
                    np.asarray(data[key], dtype=float),
                    n_clients,
                    path,
                )

        if "lambda_peer" not in arrays:
            arrays["lambda_peer"] = (
                arrays["band_lambdas"]
                * (1.0 - arrays["self_retention"])
            )
        if "lambda_self" not in arrays:
            arrays["lambda_self"] = (
                arrays["band_lambdas"]
                * arrays["self_retention"]
            )

        neighbor_count = None
        if "neighbor_mask" in data:
            mask = np.asarray(
                data["neighbor_mask"],
                dtype=float,
            )
            # Shape may be [bands, clients, clients].
            if mask.ndim == 3:
                if mask.shape[1] == n_clients:
                    neighbor_count = mask.sum(axis=-1)
                elif mask.shape[0] == n_clients:
                    neighbor_count = mask.sum(axis=-1).T

        for index, client_id in enumerate(client_ids.tolist()):
            row: dict[str, float] = {
                "route_round": float(route_round),
                "client": float(client_id),
            }
            for key, array in arrays.items():
                row[key] = float(
                    array[:, index].mean()
                )
            if neighbor_count is not None:
                row["neighbor_count"] = float(
                    neighbor_count[:, index].mean()
                )
            rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values(["route_round", "client"])
        .reset_index(drop=True)
    )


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


def rate(values: pd.Series, direction: str) -> float:
    array = numeric(values).dropna().to_numpy(float)
    if array.size == 0:
        return math.nan
    if direction == "positive":
        return float((array > 1e-12).mean())
    if direction == "negative":
        return float((array < -1e-12).mean())
    return float(
        np.isclose(array, 0.0, atol=1e-12, rtol=0.0).mean()
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Attribute client-level validation changes to "
            "BSCR route confidence and peer strength."
        )
    )
    parser.add_argument("--global-dir", type=Path, required=True)
    parser.add_argument("--method-dir", type=Path, required=True)
    parser.add_argument("--route-dir", type=Path, default=None)
    parser.add_argument("--active-start", type=int, default=3)
    parser.add_argument("--last-window", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    global_metrics = load_client_metrics(
        args.global_dir,
        "global",
    )
    method_metrics = load_client_metrics(
        args.method_dir,
        "method",
    )

    metrics = global_metrics.merge(
        method_metrics,
        on=["round", "client"],
        how="inner",
        validate="one_to_one",
    )
    metrics["delta_val_acc"] = (
        metrics["val_acc_method"]
        - metrics["val_acc_global"]
    )
    metrics["delta_val_f1"] = (
        metrics["val_f1_method"]
        - metrics["val_f1_global"]
    )

    route_dir = (
        args.route_dir
        if args.route_dir is not None
        else args.method_dir / "bscr_routes"
    )
    routes = load_routes(route_dir)
    # A server route produced at round r affects the next client round.
    aligned = routes.copy()
    aligned["round"] = aligned["route_round"] + 1.0
    aligned = aligned.merge(
        metrics,
        on=["round", "client"],
        how="inner",
        validate="one_to_one",
    )
    aligned = aligned[
        aligned["round"] >= args.active_start
    ].copy()

    max_round = int(metrics["round"].max())
    last_start = max_round - args.last_window + 1

    per_client_rows = []
    for client_id, group in aligned.groupby("client", sort=True):
        last = group[group["round"] >= last_start]
        row: dict[str, float] = {
            "client": float(client_id),
            "rows": float(len(group)),
            "mean_delta_val_acc": float(
                group["delta_val_acc"].mean()
            ),
            "mean_delta_val_f1": float(
                group["delta_val_f1"].mean()
            ),
            "last_delta_val_acc": float(
                last["delta_val_acc"].mean()
            ) if len(last) else math.nan,
            "last_delta_val_f1": float(
                last["delta_val_f1"].mean()
            ) if len(last) else math.nan,
            "method_better_f1_rate": rate(
                group["delta_val_f1"],
                "positive",
            ),
            "global_better_f1_rate": rate(
                group["delta_val_f1"],
                "negative",
            ),
            "f1_tie_rate": rate(
                group["delta_val_f1"],
                "tie",
            ),
            "mean_lambda_peer": float(
                group["lambda_peer"].mean()
            ),
            "mean_lambda_self": float(
                group["lambda_self"].mean()
            ),
            "mean_peer_confidence": float(
                group["peer_confidence"].mean()
            ),
            "mean_agreement": float(
                group["agreement"].mean()
            ),
            "mean_stability": float(
                group["stability"].mean()
            ),
        }
        for optional in [
            "raw_agreement",
            "effective_neighbors",
            "peer_gap",
            "neighbor_count",
        ]:
            if optional in group:
                row[f"mean_{optional}"] = float(
                    group[optional].mean()
                )
        per_client_rows.append(row)

    per_client = pd.DataFrame(per_client_rows)

    row_level_correlations = {}
    client_level_correlations = {}
    route_features = [
        "lambda_peer",
        "lambda_self",
        "peer_confidence",
        "agreement",
        "stability",
        "effective_neighbors",
        "peer_gap",
        "neighbor_count",
    ]
    for feature in route_features:
        if feature not in aligned:
            continue
        row_level_correlations[
            f"{feature}_f1_spearman"
        ] = safe_corr(
            aligned,
            feature,
            "delta_val_f1",
            "spearman",
        )
        row_level_correlations[
            f"{feature}_acc_spearman"
        ] = safe_corr(
            aligned,
            feature,
            "delta_val_acc",
            "spearman",
        )

        client_feature = f"mean_{feature}"
        if client_feature in per_client:
            client_level_correlations[
                f"{feature}_f1_spearman"
            ] = safe_corr(
                per_client,
                client_feature,
                "mean_delta_val_f1",
                "spearman",
            )

    # Compare high-confidence and low-confidence route-client observations.
    valid_conf = aligned.dropna(
        subset=["peer_confidence", "delta_val_f1"]
    ).copy()
    if len(valid_conf) >= 6:
        low_cut = float(valid_conf["peer_confidence"].quantile(1 / 3))
        high_cut = float(valid_conf["peer_confidence"].quantile(2 / 3))
        low_group = valid_conf[
            valid_conf["peer_confidence"] <= low_cut
        ]
        high_group = valid_conf[
            valid_conf["peer_confidence"] >= high_cut
        ]
        confidence_groups = {
            "low_threshold": low_cut,
            "high_threshold": high_cut,
            "low_rows": int(len(low_group)),
            "high_rows": int(len(high_group)),
            "low_mean_delta_f1": float(
                low_group["delta_val_f1"].mean()
            ),
            "high_mean_delta_f1": float(
                high_group["delta_val_f1"].mean()
            ),
            "high_minus_low_delta_f1": float(
                high_group["delta_val_f1"].mean()
                - low_group["delta_val_f1"].mean()
            ),
            "low_method_better_rate": rate(
                low_group["delta_val_f1"],
                "positive",
            ),
            "high_method_better_rate": rate(
                high_group["delta_val_f1"],
                "positive",
            ),
        }
    else:
        confidence_groups = {}

    confidence_signal = row_level_correlations.get(
        "peer_confidence_f1_spearman",
        math.nan,
    )
    high_low = confidence_groups.get(
        "high_minus_low_delta_f1",
        math.nan,
    )

    if (
        math.isfinite(confidence_signal)
        and confidence_signal >= 0.10
        and math.isfinite(high_low)
        and high_low > 0.0
    ):
        decision = (
            "CONFIDENCE_HAS_WEAK_SIGNAL_"
            "BUILD_TRANSFER_GAIN_ORACLE"
        )
    else:
        decision = (
            "ROUTING_SCORE_NOT_PREDICTIVE_"
            "BUILD_TRANSFER_GAIN_ORACLE"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(
        args.output_dir
        / "round_client_route_effects.csv",
        index=False,
    )
    per_client.to_csv(
        args.output_dir
        / "client_effect_summary.csv",
        index=False,
    )

    report = {
        "decision": decision,
        "row_level_correlations": row_level_correlations,
        "client_level_correlations": client_level_correlations,
        "confidence_groups": confidence_groups,
        "overall": {
            "rows": int(len(aligned)),
            "mean_delta_val_acc": float(
                aligned["delta_val_acc"].mean()
            ),
            "mean_delta_val_f1": float(
                aligned["delta_val_f1"].mean()
            ),
            "mean_lambda_peer": float(
                aligned["lambda_peer"].mean()
            ),
            "mean_lambda_self": float(
                aligned["lambda_self"].mean()
            ),
            "f1_tie_rate": rate(
                aligned["delta_val_f1"],
                "tie",
            ),
        },
    }
    (
        args.output_dir
        / "client_effect_decision.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("=" * 100)
    print("BSCR client-effect attribution vs Global-Cheb")
    print("=" * 100)
    columns = [
        "client",
        "mean_delta_val_f1",
        "last_delta_val_f1",
        "method_better_f1_rate",
        "global_better_f1_rate",
        "f1_tie_rate",
        "mean_lambda_peer",
        "mean_peer_confidence",
        "mean_agreement",
    ]
    print(
        per_client[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n[row-level Spearman correlations]")
    for key, value in sorted(row_level_correlations.items()):
        print(f"  {key:42s}: {value:.6f}")

    print("\n[client-level Spearman correlations]")
    for key, value in sorted(client_level_correlations.items()):
        print(f"  {key:42s}: {value:.6f}")

    print("\n[confidence terciles]")
    for key, value in confidence_groups.items():
        if isinstance(value, float):
            print(f"  {key:42s}: {value:.6f}")
        else:
            print(f"  {key:42s}: {value}")

    print("\n" + "-" * 100)
    print(f"DECISION: {decision}")
    print(f"Saved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())