#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze whether BSR routing is genuinely activated.

The analysis uses every exported ``bsr_routes/round_*.npz`` snapshot and
quantifies four required mechanism properties:

1. band difference;
2. client difference;
3. non-uniformity;
4. temporal evolution.

No test metric is used by this script.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def parse_ints(values: Iterable[str]) -> list[int]:
    output: list[int] = []
    for value in values:
        for item in str(value).replace(",", " ").split():
            output.append(int(item))
    return output


def band_names(count: int) -> list[str]:
    if count == 3:
        return ["low", "mid", "high"]
    return [f"band_{idx}" for idx in range(count)]


def locate_experiment(
    root: Path,
    dataset: str,
    clients: int,
    rounds: int,
    seed: int,
    prefix: str,
    method: str,
) -> Optional[Path]:
    ds = dataset.lower()
    exact = root / (
        f"topo{clients}_{prefix}_{ds}_{method}_{rounds}r_seed_{seed}"
    )
    if (exact / "bsr_routes").is_dir():
        return exact

    compatibility = [
        root / f"topo{clients}_bsrv1_{ds}_bsr_full_{rounds}r_seed_{seed}",
        root / f"topo{clients}_fedsla_fullv1_{ds}_bsr_only_{rounds}r_seed_{seed}",
        root / f"topo{clients}_fedsla_fullv2_{ds}_bsr_only_{rounds}r_seed_{seed}",
    ]
    for path in compatibility:
        if (path / "bsr_routes").is_dir():
            return path

    matches = sorted(
        path
        for path in root.glob(
            f"*topo{clients}*{ds}*{method}*{rounds}r*seed*{seed}*"
        )
        if path.is_dir() and (path / "bsr_routes").is_dir()
    )
    if len(matches) > 1:
        print(
            f"[WARN] Multiple BSR directories for seed={seed}; "
            f"using {matches[0].name}",
            file=sys.stderr,
        )
    return matches[0] if matches else None


def safe_entropy(probabilities: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.clip(probabilities, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


def top_nonself(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = matrix.shape[0]
    top1 = np.empty(n, dtype=int)
    top1_weight = np.empty(n, dtype=float)
    top2_weight = np.empty(n, dtype=float)
    for row in range(n):
        candidates = [idx for idx in range(n) if idx != row]
        if not candidates:
            top1[row] = row
            top1_weight[row] = float(matrix[row, row])
            top2_weight[row] = float(matrix[row, row])
            continue
        ordered = sorted(
            candidates,
            key=lambda idx: float(matrix[row, idx]),
            reverse=True,
        )
        top1[row] = ordered[0]
        top1_weight[row] = float(matrix[row, ordered[0]])
        top2_weight[row] = float(
            matrix[row, ordered[1] if len(ordered) > 1 else ordered[0]]
        )
    return top1, top1_weight, top2_weight


def pairwise_row_distance(matrix: np.ndarray) -> float:
    values = [
        float(np.mean(np.abs(matrix[left] - matrix[right])))
        for left, right in itertools.combinations(range(matrix.shape[0]), 2)
    ]
    return float(np.mean(values)) if values else 0.0


def phase(round_id: int, rounds: int) -> str:
    ratio = round_id / max(rounds - 1, 1)
    if ratio < 1.0 / 3.0:
        return "early"
    if ratio < 2.0 / 3.0:
        return "middle"
    return "late"


def load_snapshot(path: Path, expected_clients: int) -> dict:
    payload = np.load(path, allow_pickle=False)
    required = {
        "round",
        "client_ids",
        "routes",
        "band_betas",
        "band_entropy",
        "normalized_energy",
        "classifier_routes",
        "base_weights",
    }
    missing = required - set(payload.files)
    if missing:
        raise KeyError(f"{path}: missing keys {sorted(missing)}")

    routes = np.asarray(payload["routes"], dtype=float)
    client_ids = np.asarray(payload["client_ids"], dtype=int)
    band_betas = np.asarray(payload["band_betas"], dtype=float)
    band_entropy = np.asarray(payload["band_entropy"], dtype=float)
    normalized_energy = np.asarray(payload["normalized_energy"], dtype=float)
    classifier_routes = np.asarray(payload["classifier_routes"], dtype=float)
    base_weights = np.asarray(payload["base_weights"], dtype=float)

    if routes.ndim != 3:
        raise ValueError(f"{path}: routes must be [bands, clients, clients]")
    bands, rows, cols = routes.shape
    if rows != cols or rows != len(client_ids):
        raise ValueError(f"{path}: incompatible route/client dimensions")
    if expected_clients and len(client_ids) != expected_clients:
        raise ValueError(
            f"{path}: expected {expected_clients} clients, got {len(client_ids)}"
        )
    if band_betas.shape != (bands, rows):
        raise ValueError(f"{path}: invalid band_betas shape {band_betas.shape}")
    if band_entropy.shape != (bands, rows):
        raise ValueError(f"{path}: invalid band_entropy shape {band_entropy.shape}")
    if classifier_routes.shape != (rows, rows):
        raise ValueError(
            f"{path}: invalid classifier_routes shape {classifier_routes.shape}"
        )
    if base_weights.shape != (rows,):
        raise ValueError(f"{path}: invalid base_weights shape {base_weights.shape}")
    if not all(
        np.isfinite(array).all()
        for array in (
            routes,
            band_betas,
            band_entropy,
            normalized_energy,
            classifier_routes,
            base_weights,
        )
    ):
        raise ValueError(f"{path}: NaN/Inf detected")
    if not np.allclose(routes.sum(axis=2), 1.0, atol=1e-5):
        raise ValueError(f"{path}: route rows do not sum to one")
    if not np.allclose(classifier_routes.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError(f"{path}: classifier route rows do not sum to one")

    return {
        "round": int(np.asarray(payload["round"]).item()),
        "client_ids": client_ids,
        "routes": routes,
        "band_betas": band_betas,
        "band_entropy": band_entropy,
        "normalized_energy": normalized_energy,
        "classifier_routes": classifier_routes,
        "base_weights": base_weights,
        "anchor_exact_rate": float(
            np.asarray(payload["anchor_exact_rate"]).item()
        )
        if "anchor_exact_rate" in payload.files
        else math.nan,
        "path": path,
    }


def analyze_snapshot(
    snapshot: dict,
    seed: int,
    rounds: int,
) -> tuple[dict, list[dict], list[dict]]:
    routes = snapshot["routes"]
    client_ids = snapshot["client_ids"]
    base_weights = snapshot["base_weights"]
    names = band_names(routes.shape[0])
    n = routes.shape[1]
    max_entropy = math.log(float(n)) if n > 1 else 1.0

    snapshot_rows: list[dict] = []
    band_rows: list[dict] = []
    top_rows: list[dict] = []

    all_top1: dict[int, list[int]] = {int(cid): [] for cid in client_ids}

    for band_idx, name in enumerate(names):
        matrix = routes[band_idx]
        entropy = safe_entropy(matrix, axis=1)
        normalized_entropy = entropy / max_entropy if n > 1 else np.zeros_like(entropy)
        effective_neighbors = np.exp(entropy)
        top1_index, top1_weight, top2_weight = top_nonself(matrix)
        diagonal = np.diag(matrix)
        base_matrix = np.broadcast_to(base_weights.reshape(1, -1), matrix.shape)

        band_rows.append(
            {
                "seed": seed,
                "round": snapshot["round"],
                "phase": phase(snapshot["round"], rounds),
                "band": name,
                "normalized_entropy_mean": float(normalized_entropy.mean()),
                "normalized_entropy_min": float(normalized_entropy.min()),
                "effective_neighbors_mean": float(effective_neighbors.mean()),
                "self_weight_mean": float(diagonal.mean()),
                "nonself_top1_weight_mean": float(top1_weight.mean()),
                "top1_top2_gap_mean": float((top1_weight - top2_weight).mean()),
                "uniform_l1_mean": float(
                    np.mean(np.abs(matrix - 1.0 / float(n)))
                ),
                "base_weight_l1_mean": float(np.mean(np.abs(matrix - base_matrix))),
                "client_row_dispersion_l1": pairwise_row_distance(matrix),
                "beta_mean": float(snapshot["band_betas"][band_idx].mean()),
                "beta_active_ratio": float(
                    (snapshot["band_betas"][band_idx] > 1e-12).mean()
                ),
                "reported_entropy_mean": float(
                    snapshot["band_entropy"][band_idx].mean()
                ),
            }
        )

        for row_idx, client_id in enumerate(client_ids):
            target_idx = int(top1_index[row_idx])
            target_id = int(client_ids[target_idx])
            all_top1[int(client_id)].append(target_id)
            top_rows.append(
                {
                    "seed": seed,
                    "round": snapshot["round"],
                    "phase": phase(snapshot["round"], rounds),
                    "band": name,
                    "client_id": int(client_id),
                    "self_weight": float(matrix[row_idx, row_idx]),
                    "top1_neighbor": target_id,
                    "top1_weight": float(top1_weight[row_idx]),
                    "top2_weight": float(top2_weight[row_idx]),
                    "top1_top2_gap": float(
                        top1_weight[row_idx] - top2_weight[row_idx]
                    ),
                    "normalized_entropy": float(normalized_entropy[row_idx]),
                    "beta": float(snapshot["band_betas"][band_idx, row_idx]),
                }
            )

    band_pair_l1 = [
        float(np.mean(np.abs(routes[left] - routes[right])))
        for left, right in itertools.combinations(range(routes.shape[0]), 2)
    ]

    client_difference_rates = []
    unique_neighbor_counts = []
    for neighbors in all_top1.values():
        comparisons = [
            int(left != right)
            for left, right in itertools.combinations(neighbors, 2)
        ]
        if comparisons:
            client_difference_rates.append(float(np.mean(comparisons)))
        unique_neighbor_counts.append(len(set(neighbors)))

    classifier_entropy = safe_entropy(
        snapshot["classifier_routes"], axis=1
    ) / max_entropy if n > 1 else np.zeros(n)

    snapshot_rows.append(
        {
            "seed": seed,
            "round": snapshot["round"],
            "phase": phase(snapshot["round"], rounds),
            "route_file": str(snapshot["path"]),
            "num_bands": routes.shape[0],
            "num_clients": n,
            "anchor_exact_rate": snapshot["anchor_exact_rate"],
            "band_pair_l1_mean": float(np.mean(band_pair_l1))
            if band_pair_l1
            else 0.0,
            "cross_band_top1_difference_rate": float(
                np.mean(client_difference_rates)
            )
            if client_difference_rates
            else 0.0,
            "unique_top1_neighbors_mean": float(np.mean(unique_neighbor_counts)),
            "normalized_entropy_mean": float(
                np.mean([row["normalized_entropy_mean"] for row in band_rows])
            ),
            "uniform_l1_mean": float(
                np.mean([row["uniform_l1_mean"] for row in band_rows])
            ),
            "base_weight_l1_mean": float(
                np.mean([row["base_weight_l1_mean"] for row in band_rows])
            ),
            "client_row_dispersion_l1": float(
                np.mean([row["client_row_dispersion_l1"] for row in band_rows])
            ),
            "beta_mean": float(
                np.mean([row["beta_mean"] for row in band_rows])
            ),
            "beta_active_ratio": float(
                np.mean([row["beta_active_ratio"] for row in band_rows])
            ),
            "classifier_normalized_entropy_mean": float(
                classifier_entropy.mean()
            ),
        }
    )
    return snapshot_rows[0], band_rows, top_rows


def transition_rows(
    previous: dict,
    current: dict,
    seed: int,
) -> list[dict]:
    if not np.array_equal(previous["client_ids"], current["client_ids"]):
        return []

    prev_routes = previous["routes"]
    curr_routes = current["routes"]
    names = band_names(curr_routes.shape[0])
    output: list[dict] = []

    for band_idx, name in enumerate(names):
        prev_matrix = prev_routes[band_idx]
        curr_matrix = curr_routes[band_idx]
        prev_top1, _, _ = top_nonself(prev_matrix)
        curr_top1, _, _ = top_nonself(curr_matrix)
        output.append(
            {
                "seed": seed,
                "from_round": previous["round"],
                "to_round": current["round"],
                "round_gap": current["round"] - previous["round"],
                "band": name,
                "route_drift_l1": float(
                    np.mean(np.abs(curr_matrix - prev_matrix))
                ),
                "top1_change_rate": float(np.mean(prev_top1 != curr_top1)),
                "beta_drift_l1": float(
                    np.mean(
                        np.abs(
                            current["band_betas"][band_idx]
                            - previous["band_betas"][band_idx]
                        )
                    )
                ),
            }
        )

    output.append(
        {
            "seed": seed,
            "from_round": previous["round"],
            "to_round": current["round"],
            "round_gap": current["round"] - previous["round"],
            "band": "all",
            "route_drift_l1": float(
                np.mean(np.abs(curr_routes - prev_routes))
            ),
            "top1_change_rate": float(
                np.mean(
                    [
                        row["top1_change_rate"]
                        for row in output
                        if row["band"] != "all"
                    ]
                )
            ),
            "beta_drift_l1": float(
                np.mean(
                    np.abs(
                        current["band_betas"] - previous["band_betas"]
                    )
                )
            ),
        }
    )
    return output


def mean_std(series: pd.Series) -> tuple[float, float]:
    x = pd.to_numeric(series, errors="coerce").dropna()
    if x.empty:
        return math.nan, math.nan
    return float(x.mean()), float(x.std(ddof=1) if len(x) > 1 else 0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=Path("./results"))
    parser.add_argument("--dataset", default="NCI1")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    parser.add_argument("--prefix", default="decisionv1")
    parser.add_argument("--method", default="bsr_only")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    seeds = parse_ints(args.seeds)
    root = args.result_root.resolve()
    out = args.output_dir or (
        root
        / (
            f"analysis_topo{args.clients}_{args.prefix}_"
            f"{args.dataset.lower()}_bsr_routes_{args.rounds}r"
        )
    )
    out.mkdir(parents=True, exist_ok=True)

    snapshot_rows: list[dict] = []
    band_rows: list[dict] = []
    top_rows: list[dict] = []
    transition_data: list[dict] = []
    validation_rows: list[dict] = []
    missing: list[int] = []

    for seed in seeds:
        exp = locate_experiment(
            root,
            args.dataset,
            args.clients,
            args.rounds,
            seed,
            args.prefix,
            args.method,
        )
        if exp is None:
            print(f"[MISSING] BSR route directory seed={seed}")
            missing.append(seed)
            validation_rows.append(
                {
                    "seed": seed,
                    "experiment_dir": "",
                    "route_files": 0,
                    "valid_snapshots": 0,
                    "pass": False,
                }
            )
            continue

        route_files = sorted((exp / "bsr_routes").glob("round_*.npz"))
        valid = 0
        previous = None
        for route_file in route_files:
            snapshot = load_snapshot(route_file, args.clients)
            summary, bands, tops = analyze_snapshot(
                snapshot,
                seed,
                args.rounds,
            )
            snapshot_rows.append(summary)
            band_rows.extend(bands)
            top_rows.extend(tops)
            if previous is not None:
                transition_data.extend(
                    transition_rows(previous, snapshot, seed)
                )
            previous = snapshot
            valid += 1

        validation_rows.append(
            {
                "seed": seed,
                "experiment_dir": str(exp),
                "route_files": len(route_files),
                "valid_snapshots": valid,
                "first_saved_round": min(
                    (row["round"] for row in snapshot_rows if row["seed"] == seed),
                    default=math.nan,
                ),
                "last_saved_round": max(
                    (row["round"] for row in snapshot_rows if row["seed"] == seed),
                    default=math.nan,
                ),
                "pass": bool(valid > 0),
            }
        )

    snapshots = pd.DataFrame(snapshot_rows)
    bands = pd.DataFrame(band_rows)
    tops = pd.DataFrame(top_rows)
    transitions = pd.DataFrame(transition_data)
    validation = pd.DataFrame(validation_rows)

    validation.to_csv(out / "route_validation.csv", index=False)
    snapshots.to_csv(out / "route_snapshot_metrics.csv", index=False)
    bands.to_csv(out / "route_band_metrics.csv", index=False)
    tops.to_csv(out / "route_client_top1.csv", index=False)
    transitions.to_csv(out / "route_transition_metrics.csv", index=False)

    if snapshots.empty:
        print("[FATAL] No BSR route snapshots found", file=sys.stderr)
        return 2

    seed_rows = []
    for seed, group in snapshots.groupby("seed"):
        transition_group = (
            transitions[
                (transitions["seed"] == seed)
                & (transitions["band"] == "all")
            ]
            if not transitions.empty
            else pd.DataFrame()
        )
        seed_rows.append(
            {
                "seed": int(seed),
                "snapshots": len(group),
                "normalized_entropy_mean": group[
                    "normalized_entropy_mean"
                ].mean(),
                "uniform_l1_mean": group["uniform_l1_mean"].mean(),
                "base_weight_l1_mean": group[
                    "base_weight_l1_mean"
                ].mean(),
                "band_pair_l1_mean": group["band_pair_l1_mean"].mean(),
                "cross_band_top1_difference_rate": group[
                    "cross_band_top1_difference_rate"
                ].mean(),
                "client_row_dispersion_l1": group[
                    "client_row_dispersion_l1"
                ].mean(),
                "beta_mean": group["beta_mean"].mean(),
                "beta_active_ratio": group["beta_active_ratio"].mean(),
                "temporal_route_drift_l1": (
                    transition_group["route_drift_l1"].mean()
                    if not transition_group.empty
                    else math.nan
                ),
                "temporal_top1_change_rate": (
                    transition_group["top1_change_rate"].mean()
                    if not transition_group.empty
                    else math.nan
                ),
            }
        )
    by_seed = pd.DataFrame(seed_rows)
    by_seed.to_csv(out / "route_summary_by_seed.csv", index=False)

    metric_names = [
        "normalized_entropy_mean",
        "uniform_l1_mean",
        "base_weight_l1_mean",
        "band_pair_l1_mean",
        "cross_band_top1_difference_rate",
        "client_row_dispersion_l1",
        "beta_mean",
        "beta_active_ratio",
        "temporal_route_drift_l1",
        "temporal_top1_change_rate",
    ]
    overall_row = {"num_seeds": by_seed["seed"].nunique()}
    for metric in metric_names:
        mean, std = mean_std(by_seed[metric])
        overall_row[f"{metric}_mean"] = mean
        overall_row[f"{metric}_std"] = std
    overall = pd.DataFrame([overall_row])
    overall.to_csv(out / "route_summary_overall.csv", index=False)

    row = overall.iloc[0]
    checks = {
        "non_uniform": (
            row["normalized_entropy_mean_mean"] < 0.95
            or row["uniform_l1_mean_mean"] > 0.02
        ),
        "band_difference": (
            row["band_pair_l1_mean_mean"] > 0.01
            or row["cross_band_top1_difference_rate_mean"] > 0.20
        ),
        "client_difference": row["client_row_dispersion_l1_mean"] > 0.01,
        "temporal_evolution": (
            math.isfinite(row["temporal_route_drift_l1_mean"])
            and row["temporal_route_drift_l1_mean"] > 0.005
        ),
    }
    activated = sum(bool(value) for value in checks.values())

    lines = [
        "BSR ROUTE MECHANISM REPORT",
        "=" * 72,
        f"Dataset/clients: {args.dataset}/{args.clients}",
        f"Seeds: {','.join(map(str, seeds))}",
        f"Snapshots: {len(snapshots)}",
        "",
        "The following activation checks are descriptive heuristics, "
        "not statistical significance tests.",
        "",
        f"1. Non-uniformity: {checks['non_uniform']}",
        (
            "   normalized entropy="
            f"{row['normalized_entropy_mean_mean']:.4f} ± "
            f"{row['normalized_entropy_mean_std']:.4f}; "
            "L1 from uniform="
            f"{row['uniform_l1_mean_mean']:.4f} ± "
            f"{row['uniform_l1_mean_std']:.4f}"
        ),
        f"2. Cross-band difference: {checks['band_difference']}",
        (
            "   band-pair L1="
            f"{row['band_pair_l1_mean_mean']:.4f} ± "
            f"{row['band_pair_l1_mean_std']:.4f}; "
            "top-1 difference rate="
            f"{row['cross_band_top1_difference_rate_mean']:.4f} ± "
            f"{row['cross_band_top1_difference_rate_std']:.4f}"
        ),
        f"3. Cross-client difference: {checks['client_difference']}",
        (
            "   client-row dispersion L1="
            f"{row['client_row_dispersion_l1_mean']:.4f} ± "
            f"{row['client_row_dispersion_l1_std']:.4f}"
        ),
        f"4. Temporal evolution: {checks['temporal_evolution']}",
        (
            "   route drift L1="
            f"{row['temporal_route_drift_l1_mean']:.4f} ± "
            f"{row['temporal_route_drift_l1_std']:.4f}; "
            "top-1 change rate="
            f"{row['temporal_top1_change_rate_mean']:.4f} ± "
            f"{row['temporal_top1_change_rate_std']:.4f}"
        ),
        "",
        f"Activated heuristic dimensions: {activated}/4",
    ]

    if activated >= 3:
        if checks["temporal_evolution"]:
            lines.append(
                "Interpretation: routing is materially differentiated across "
                "bands/clients and also evolves during training; performance "
                "limitations are unlikely to be caused only by a uniform-routing "
                "collapse."
            )
        else:
            lines.append(
                "Interpretation: routing is materially differentiated across "
                "bands/clients but is temporally stable at the saved resolution. "
                "Performance limitations are unlikely to be caused only by a "
                "uniform-routing collapse; inspect whether the stable routes are "
                "actually aligned with client transferability."
            )
    elif activated == 2:
        lines.append(
            "Interpretation: routing is partially activated. Inspect the failed "
            "dimensions before adding a local personalization module."
        )
    else:
        lines.append(
            "Interpretation: BSR is close to a weak or nearly uniform router. "
            "Improve fingerprints/similarity/confidence before adding Adapter "
            "complexity."
        )

    report = "\n".join(lines) + "\n"
    (out / "route_mechanism_report.txt").write_text(
        report,
        encoding="utf-8",
    )
    print(report)
    print(by_seed.to_string(index=False))
    print(f"\n[DONE] {out}")

    if args.strict and (
        missing
        or validation.empty
        or not bool(validation["pass"].all())
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())