#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    classes = np.unique(np.concatenate([labels, predictions]))
    values = []
    for value in classes:
        truth = labels == value
        predicted = predictions == value
        tp = np.sum(truth & predicted)
        fp = np.sum(~truth & predicted)
        fn = np.sum(truth & ~predicted)
        denominator = 2 * tp + fp + fn
        values.append(
            0.0 if denominator == 0 else 2.0 * tp / denominator
        )
    return float(np.mean(values)) if values else 0.0


def infer(path: Path) -> Tuple[str, int]:
    lower = path.name.lower()
    dataset = next(
        (
            value.upper()
            for value in ("proteins", "nci1", "dd", "bzr")
            if f"_{value}_" in f"_{lower}_"
        ),
        "UNKNOWN",
    )
    match = re.search(r"_seed_(\d+)$", lower)
    return dataset, int(match.group(1)) if match else -1


def standardize(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)


def kmeans2(x: np.ndarray, iterations: int = 50) -> np.ndarray:
    if len(x) < 4:
        return np.zeros(len(x), dtype=int)
    values = standardize(x)
    first = 0
    distance = np.linalg.norm(values - values[first], axis=1)
    second = int(np.argmax(distance))
    centers = values[[first, second]].copy()
    labels = np.full(len(values), -1, dtype=int)

    for _ in range(iterations):
        distances = np.stack(
            [
                np.linalg.norm(values - center, axis=1)
                for center in centers
            ],
            axis=1,
        )
        updated = np.argmin(distances, axis=1)
        if np.array_equal(updated, labels):
            break
        labels = updated
        for cluster in (0, 1):
            selected = values[labels == cluster]
            if len(selected):
                centers[cluster] = selected.mean(axis=0)
    return labels


def silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    if len(x) < 3 or len(np.unique(labels)) < 2:
        return 0.0
    values = standardize(x)
    distances = np.linalg.norm(
        values[:, None, :] - values[None, :, :],
        axis=2,
    )
    scores = []
    for index in range(len(values)):
        same = labels == labels[index]
        other = ~same
        same[index] = False
        a = distances[index, same].mean() if same.any() else 0.0
        b = distances[index, other].mean() if other.any() else 0.0
        scores.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(scores))


def random_silhouette_null(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    repeats: int = 32,
) -> float:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        randomized = labels.copy()
        rng.shuffle(randomized)
        values.append(silhouette(x, randomized))
    return float(np.median(values)) if values else 0.0


def evaluate_group(
    frame: pd.DataFrame,
    *,
    random_seed: int,
) -> Dict[str, float]:
    fingerprint_columns = sorted(
        [
            column
            for column in frame
            if column.startswith("fp_")
        ],
        key=lambda value: int(value.split("_")[1]),
    )
    required = {
        "graph_index",
        "gamma_factor",
        "loss",
        "prediction",
        "label",
    }
    if not fingerprint_columns or not required.issubset(frame.columns):
        return {"valid": 0}

    graph_frame = (
        frame.sort_values(["graph_index", "gamma_factor"])
        .drop_duplicates("graph_index", keep="first")
    )
    fingerprints = graph_frame[fingerprint_columns].apply(
        pd.to_numeric,
        errors="coerce",
    ).to_numpy(float)
    graph_ids = graph_frame["graph_index"].to_numpy(int)
    finite = np.isfinite(fingerprints).all(axis=1)
    fingerprints = fingerprints[finite]
    graph_ids = graph_ids[finite]
    if len(graph_ids) < 6:
        return {"valid": 0}

    cluster = kmeans2(fingerprints)
    sizes = np.bincount(cluster, minlength=2)
    if sizes.min() < 2:
        return {"valid": 0}

    loss_table = frame.pivot_table(
        index="graph_index",
        columns="gamma_factor",
        values="loss",
        aggfunc="mean",
    ).reindex(graph_ids)
    prediction_table = frame.pivot_table(
        index="graph_index",
        columns="gamma_factor",
        values="prediction",
        aggfunc="first",
    ).reindex(graph_ids)
    labels = (
        frame.drop_duplicates("graph_index")
        .set_index("graph_index")
        .reindex(graph_ids)["label"]
        .to_numpy(int)
    )
    complete = (
        loss_table.notna().all(axis=1)
        & prediction_table.notna().all(axis=1)
    ).to_numpy(bool)
    if complete.sum() < 6:
        return {"valid": 0}
    loss_table = loss_table.loc[complete]
    prediction_table = prediction_table.loc[complete]
    labels = labels[complete]
    fingerprints = fingerprints[complete]
    cluster = cluster[complete]
    graph_ids = graph_ids[complete]
    sizes = np.bincount(cluster, minlength=2)
    if sizes.min() < 2:
        return {"valid": 0}

    gamma_values = list(loss_table.columns)

    # Two-fold cross-fitting prevents the same graph instances from both
    # selecting a cluster-specific gamma and evaluating its utility.
    folds = np.zeros(len(graph_ids), dtype=int)
    for cluster_id in (0, 1):
        positions = np.where(cluster == cluster_id)[0]
        ordered = positions[np.argsort(graph_ids[positions])]
        folds[ordered[1::2]] = 1

    if any(
        not np.any((cluster == cluster_id) & (folds == fold_id))
        for cluster_id in (0, 1)
        for fold_id in (0, 1)
    ):
        return {"valid": 0}

    unified_losses = np.zeros(len(labels), dtype=float)
    cluster_losses = np.zeros(len(labels), dtype=float)
    unified_predictions = np.zeros_like(labels)
    cluster_predictions = np.zeros_like(labels)
    cross_penalties = []
    unified_choices = []
    cluster_choices = {0: [], 1: []}
    different_choices = []

    for held_fold in (0, 1):
        train_mask = folds != held_fold
        test_mask = folds == held_fold

        unified_gamma = min(
            gamma_values,
            key=lambda value: (
                float(loss_table.loc[train_mask, value].mean()),
                float(value),
            ),
        )
        unified_choices.append(float(unified_gamma))
        unified_losses[test_mask] = loss_table.loc[
            test_mask,
            unified_gamma,
        ].to_numpy(float)
        unified_predictions[test_mask] = prediction_table.loc[
            test_mask,
            unified_gamma,
        ].to_numpy(int)

        selected_gamma: Dict[int, float] = {}
        for cluster_id in (0, 1):
            cluster_train = train_mask & (cluster == cluster_id)
            cluster_test = test_mask & (cluster == cluster_id)
            own_gamma = min(
                gamma_values,
                key=lambda gamma: (
                    float(
                        loss_table.loc[
                            cluster_train,
                            gamma,
                        ].mean()
                    ),
                    float(gamma),
                ),
            )
            selected_gamma[cluster_id] = float(own_gamma)
            cluster_choices[cluster_id].append(float(own_gamma))
            cluster_losses[cluster_test] = loss_table.loc[
                cluster_test,
                own_gamma,
            ].to_numpy(float)
            cluster_predictions[cluster_test] = prediction_table.loc[
                cluster_test,
                own_gamma,
            ].to_numpy(int)

        different_choices.append(
            float(selected_gamma[0] != selected_gamma[1])
        )
        for cluster_id in (0, 1):
            cluster_test = test_mask & (cluster == cluster_id)
            own = selected_gamma[cluster_id]
            other = selected_gamma[1 - cluster_id]
            cross_penalties.append(
                float(
                    loss_table.loc[cluster_test, other].mean()
                    - loss_table.loc[cluster_test, own].mean()
                )
            )

    unified_loss = float(np.mean(unified_losses))
    cluster_loss = float(np.mean(cluster_losses))
    unified_f1 = macro_f1(labels, unified_predictions)
    cluster_f1 = macro_f1(labels, cluster_predictions)
    observed_silhouette = silhouette(fingerprints, cluster)
    null_silhouette = random_silhouette_null(
        fingerprints,
        cluster,
        seed=random_seed,
    )

    return {
        "valid": 1,
        "graph_count": int(len(labels)),
        "cluster0_count": int(np.sum(cluster == 0)),
        "cluster1_count": int(np.sum(cluster == 1)),
        "silhouette": observed_silhouette,
        "random_silhouette_median": null_silhouette,
        "silhouette_margin": observed_silhouette - null_silhouette,
        "unified_gamma": float(np.mean(unified_choices)),
        "cluster0_gamma": float(np.mean(cluster_choices[0])),
        "cluster1_gamma": float(np.mean(cluster_choices[1])),
        "different_cluster_gamma": float(np.mean(different_choices)),
        "unified_loss": unified_loss,
        "cluster_specific_loss": cluster_loss,
        "cluster_loss_gain": unified_loss - cluster_loss,
        "unified_macro_f1": unified_f1,
        "cluster_specific_macro_f1": cluster_f1,
        "cluster_macro_f1_gain": cluster_f1 - unified_f1,
        "cross_response_penalty": float(np.mean(cross_penalties)),
        "crossfit_fold_count": 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/gsp_stage0_analysis"),
    )
    parser.add_argument(
        "--min-silhouette-margin",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--min-different-rate",
        type=float,
        default=0.40,
    )
    parser.add_argument(
        "--min-loss-gain",
        type=float,
        default=1e-4,
    )
    args = parser.parse_args()

    paths = []
    output_resolved = args.output_dir.resolve()
    for pattern in args.patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            if path.resolve() == output_resolved:
                continue
            if (path / "gsp_instance_probe.csv").is_file():
                paths.append(path)
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("No GSP probe result directories found")

    rows: List[Dict[str, object]] = []
    for path in paths:
        dataset, seed = infer(path)
        frame = pd.read_csv(path / "gsp_instance_probe.csv")
        for (client_id, round_id), group in frame.groupby(
            ["client_id", "round"],
            sort=True,
        ):
            digest = hashlib.sha256(
                f"{path.name}:{client_id}:{round_id}".encode()
            ).digest()
            random_seed = int.from_bytes(digest[:8], "little")
            result = evaluate_group(
                group,
                random_seed=random_seed,
            )
            rows.append(
                {
                    "run_name": path.name,
                    "dataset": dataset,
                    "seed": seed,
                    "client_id": int(client_id),
                    "round": int(round_id),
                    **result,
                }
            )

    detail = pd.DataFrame(rows)
    valid = detail[detail["valid"] == 1].copy()
    if valid.empty:
        raise SystemExit("No valid client-round probe groups")

    run_summary = (
        valid.groupby(["run_name", "dataset", "seed"])
        .agg(
            client_round_count=("client_id", "size"),
            median_silhouette=("silhouette", "median"),
            median_random_silhouette=(
                "random_silhouette_median",
                "median",
            ),
            median_silhouette_margin=(
                "silhouette_margin",
                "median",
            ),
            different_gamma_rate=(
                "different_cluster_gamma",
                "mean",
            ),
            median_cluster_loss_gain=(
                "cluster_loss_gain",
                "median",
            ),
            positive_cluster_loss_gain_rate=(
                "cluster_loss_gain",
                lambda values: float((values > 0.0).mean()),
            ),
            median_cluster_macro_f1_gain=(
                "cluster_macro_f1_gain",
                "median",
            ),
            median_cross_response_penalty=(
                "cross_response_penalty",
                "median",
            ),
        )
        .reset_index()
    )
    run_summary["pass"] = (
        (
            run_summary["median_silhouette_margin"]
            >= args.min_silhouette_margin
        )
        & (
            run_summary["different_gamma_rate"]
            >= args.min_different_rate
        )
        & (
            run_summary["median_cluster_loss_gain"]
            >= args.min_loss_gain
        )
        & (
            run_summary["median_cross_response_penalty"]
            > 0.0
        )
    ).astype(int)

    dataset_summary = (
        run_summary.groupby("dataset")
        .agg(
            run_count=("seed", "size"),
            pass_count=("pass", "sum"),
            pass_rate=("pass", "mean"),
            median_silhouette_margin=(
                "median_silhouette_margin",
                "median",
            ),
            different_gamma_rate=(
                "different_gamma_rate",
                "mean",
            ),
            median_cluster_loss_gain=(
                "median_cluster_loss_gain",
                "median",
            ),
            median_cluster_macro_f1_gain=(
                "median_cluster_macro_f1_gain",
                "median",
            ),
            median_cross_response_penalty=(
                "median_cross_response_penalty",
                "median",
            ),
        )
        .reset_index()
    )

    passed_datasets = int(
        (dataset_summary["pass_rate"] >= 0.5).sum()
    )
    decision = (
        "PROCEED_GSP_FORMAL_MODEL"
        if passed_datasets >= 2
        else "STOP_OR_REDESIGN_INSTANCE_CONDITIONING"
    )
    go_no_go = pd.DataFrame(
        [
            {
                "decision": decision,
                "passed_dataset_count": passed_datasets,
                "dataset_count": int(len(dataset_summary)),
                "min_silhouette_margin": (
                    args.min_silhouette_margin
                ),
                "min_different_rate": args.min_different_rate,
                "min_loss_gain": args.min_loss_gain,
            }
        ]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(
        args.output_dir / "gsp_probe_client_round.csv",
        index=False,
    )
    run_summary.to_csv(
        args.output_dir / "gsp_probe_run_summary.csv",
        index=False,
    )
    dataset_summary.to_csv(
        args.output_dir / "gsp_probe_dataset_summary.csv",
        index=False,
    )
    go_no_go.to_csv(
        args.output_dir / "gsp_probe_go_nogo.csv",
        index=False,
    )

    print("\n=== GSP PROBE RUN SUMMARY ===")
    print(run_summary.to_string(index=False))
    print("\n=== GSP PROBE DATASET SUMMARY ===")
    print(dataset_summary.to_string(index=False))
    print("\n=== GSP PROBE GO/NO-GO ===")
    print(go_no_go.to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()
