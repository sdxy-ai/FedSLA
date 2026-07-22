#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def parse_array(value: object) -> np.ndarray:
    return np.asarray(json.loads(str(value)), dtype=np.float64)


def spearman(left: Iterable[float], right: Iterable[float]) -> float:
    frame = pd.DataFrame({"x": list(left), "y": list(right)}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return float("nan")
    return float(frame["x"].rank().corr(frame["y"].rank()))


def wasserstein_1(first: np.ndarray, second: np.ndarray, centers: np.ndarray) -> float:
    first = np.maximum(first, 0.0)
    second = np.maximum(second, 0.0)
    first /= max(first.sum(), 1e-12)
    second /= max(second.sum(), 1e-12)
    return float(
        np.sum(np.abs(np.cumsum(first)[:-1] - np.cumsum(second)[:-1]) * np.diff(centers))
    )


def roc_auc(labels: Iterable[bool], scores: Iterable[float]) -> float:
    labels = np.asarray(list(labels), dtype=bool)
    scores = np.asarray(list(scores), dtype=float)
    positive = scores[labels]
    negative = scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    wins = 0.0
    count = 0
    for p in positive:
        for n in negative:
            count += 1
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return float(wins / count)


def sinkhorn_plan(
    source: np.ndarray,
    target: np.ndarray,
    centers: np.ndarray,
    epsilon: float = 0.08,
    iterations: int = 500,
) -> np.ndarray:
    source = np.maximum(np.asarray(source, dtype=float), 1e-8)
    target = np.maximum(np.asarray(target, dtype=float), 1e-8)
    source /= source.sum()
    target /= target.sum()
    normalized = centers / max(float(centers.max() - centers.min()), 1e-12)
    cost = (normalized[:, None] - normalized[None, :]) ** 2
    kernel = np.maximum(np.exp(-cost / max(epsilon, 1e-6)), 1e-300)
    u = np.ones_like(source)
    v = np.ones_like(target)
    for _ in range(iterations):
        previous = u.copy()
        u = source / np.maximum(kernel @ v, 1e-300)
        v = target / np.maximum(kernel.T @ u, 1e-300)
        if np.max(np.abs(u - previous)) < 1e-10:
            break
    plan = u[:, None] * kernel * v[None, :]
    return plan / max(plan.sum(), 1e-12)


def transport_gradient(
    gradient: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    centers: np.ndarray,
) -> np.ndarray:
    plan = sinkhorn_plan(source, target, centers)
    return (plan.T @ gradient) / np.maximum(target[:, None], 1e-8)


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    first = first.reshape(-1)
    second = second.reshape(-1)
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(first, second) / denominator)


def pairwise_conflict(gradients: List[np.ndarray]) -> Dict[str, float]:
    cosines: List[float] = []
    sign_conflicts: List[float] = []
    for left_index in range(len(gradients)):
        for right_index in range(left_index + 1, len(gradients)):
            left = gradients[left_index].reshape(-1)
            right = gradients[right_index].reshape(-1)
            cosines.append(cosine(left, right))
            active = (np.abs(left) > 1e-10) & (np.abs(right) > 1e-10)
            if active.any():
                sign_conflicts.append(float(np.mean(np.sign(left[active]) != np.sign(right[active]))))
    array = np.asarray(cosines, dtype=float)
    return {
        "mean_cosine": float(array.mean()) if len(array) else np.nan,
        "negative_cosine_rate": float((array < 0.0).mean()) if len(array) else np.nan,
        "sign_conflict_rate": float(np.mean(sign_conflicts)) if sign_conflicts else np.nan,
    }


def standardize(train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    train_x, test_x = standardize(train_x, test_x)
    train_x = np.concatenate([np.ones((len(train_x), 1)), train_x], axis=1)
    test_x = np.concatenate([np.ones((len(test_x), 1)), test_x], axis=1)
    penalty = np.eye(train_x.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.pinv(train_x.T @ train_x + penalty) @ train_x.T @ train_y
    return test_x @ weights


def leave_one_dataset_out(frame: pd.DataFrame, feature_column: str, outcome: str) -> Dict[str, object]:
    prediction = np.full(len(frame), np.nan, dtype=float)
    for dataset in sorted(frame["dataset"].unique()):
        test_mask = frame["dataset"].eq(dataset).to_numpy()
        train_mask = ~test_mask
        train_x = np.stack(frame.loc[train_mask, feature_column].to_list())
        test_x = np.stack(frame.loc[test_mask, feature_column].to_list())
        train_y = frame.loc[train_mask, outcome].to_numpy(dtype=float)
        prediction[test_mask] = ridge_predict(train_x, train_y, test_x)
    actual = frame[outcome].to_numpy(dtype=float)
    return {
        "outcome": outcome,
        "feature_set": feature_column,
        "loocv_spearman": spearman(actual, prediction),
        "loocv_mae": float(np.mean(np.abs(actual - prediction))),
    }


def load_probes(patterns: List[str]) -> pd.DataFrame:
    files: List[Path] = []
    for pattern in patterns:
        for value in glob.glob(pattern):
            path = Path(value)
            candidate = path / "fedscope_probe.csv" if path.is_dir() else path
            if candidate.is_file() and candidate.name == "fedscope_probe.csv":
                files.append(candidate)
    if not files:
        raise RuntimeError("No fedscope_probe.csv files matched")
    return pd.concat([pd.read_csv(path) for path in sorted(set(files))], ignore_index=True)


def match_probe(paired: pd.DataFrame, probes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, client in paired.iterrows():
        subset = probes[
            probes["scenario"].eq(client["scenario"])
            & probes["seed"].astype(int).eq(int(client["seed"]))
            & probes["dataset"].eq(client["dataset"])
        ].copy()
        if subset.empty:
            raise RuntimeError(f"Missing probe for {client['dataset']} seed={client['seed']}")
        selected_round = int(client["oracle_round"])
        subset["gap"] = (subset["round"].astype(int) - selected_round).abs()
        subset["future"] = (subset["round"].astype(int) > selected_round).astype(int)
        selected = subset.sort_values(["gap", "future", "round"], ascending=[True, True, False]).iloc[0]
        row = client.to_dict()
        for column in [
            "round",
            "band_centers",
            "task_signature",
            "structure_signature",
            "task_entropy",
            "task_high_mass",
            "task_centroid",
            "gradient_band_matrix",
            "gradient_norm",
        ]:
            row[f"probe_{column}"] = selected[column]
        row["probe_round_gap"] = int(abs(int(selected["round"]) - selected_round))
        rows.append(row)
    result = pd.DataFrame(rows)
    result["oracle_vs_local"] = result["oracle_test_macro_f1"] - result["local_test_macro_f1"]
    return result


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["centers_array"] = result["probe_band_centers"].map(parse_array)
    result["task_array"] = result["probe_task_signature"].map(parse_array)
    result["structure_array"] = result["probe_structure_signature"].map(parse_array)
    result["gradient_array"] = result["probe_gradient_band_matrix"].map(parse_array)
    result["task_structure_w1"] = [
        wasserstein_1(task, structure, centers)
        for task, structure, centers in zip(
            result["task_array"], result["structure_array"], result["centers_array"]
        )
    ]
    result["structural_features"] = [
        np.concatenate([np.asarray([float(h), float(high)]), structure])
        for h, high, structure in zip(
            result["homophily"], result["label_high_frequency_ratio"], result["structure_array"]
        )
    ]
    result["task_features"] = [
        np.concatenate(
            [
                task,
                np.asarray([float(entropy), float(high_mass), float(centroid), float(distance)]),
            ]
        )
        for task, entropy, high_mass, centroid, distance in zip(
            result["task_array"],
            result["probe_task_entropy"],
            result["probe_task_high_mass"],
            result["probe_task_centroid"],
            result["task_structure_w1"],
        )
    ]
    result["combined_features"] = [
        np.concatenate([structure, task])
        for structure, task in zip(result["structural_features"], result["task_features"])
    ]

    result["task_distance_to_barycenter"] = np.nan
    result["structure_distance_to_barycenter"] = np.nan
    for _, group in result.groupby(["scenario", "seed"], dropna=False):
        task_target = np.mean(np.stack(group["task_array"].to_list()), axis=0)
        structure_target = np.mean(np.stack(group["structure_array"].to_list()), axis=0)
        for index, row in group.iterrows():
            result.loc[index, "task_distance_to_barycenter"] = wasserstein_1(
                row["task_array"], task_target, row["centers_array"]
            )
            result.loc[index, "structure_distance_to_barycenter"] = wasserstein_1(
                row["structure_array"], structure_target, row["centers_array"]
            )
    return result


def conflict_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, seed), group in frame.groupby(["scenario", "seed"], dropna=False):
        centers = group["centers_array"].iloc[0]
        task_target = np.mean(np.stack(group["task_array"].to_list()), axis=0)
        structure_target = np.mean(np.stack(group["structure_array"].to_list()), axis=0)
        task_target /= max(task_target.sum(), 1e-12)
        structure_target /= max(structure_target.sum(), 1e-12)
        raw: List[np.ndarray] = []
        task_aligned: List[np.ndarray] = []
        structure_aligned: List[np.ndarray] = []
        for _, row in group.iterrows():
            gradient = row["gradient_array"]
            raw.append(gradient)
            task_aligned.append(
                transport_gradient(gradient, row["task_array"], task_target, centers)
            )
            structure_aligned.append(
                transport_gradient(gradient, row["structure_array"], structure_target, centers)
            )
        raw_stats = pairwise_conflict(raw)
        task_stats = pairwise_conflict(task_aligned)
        structure_stats = pairwise_conflict(structure_aligned)
        raw_negative = raw_stats["negative_cosine_rate"]
        if np.isfinite(raw_negative) and raw_negative > 0.0:
            task_reduction = (raw_negative - task_stats["negative_cosine_rate"]) / raw_negative
            structure_reduction = (
                raw_negative - structure_stats["negative_cosine_rate"]
            ) / raw_negative
        else:
            task_reduction = 0.0
            structure_reduction = 0.0
        rows.append(
            {
                "scenario": scenario,
                "seed": int(seed),
                "raw_mean_cosine": raw_stats["mean_cosine"],
                "task_ot_mean_cosine": task_stats["mean_cosine"],
                "structure_ot_mean_cosine": structure_stats["mean_cosine"],
                "raw_negative_cosine_rate": raw_negative,
                "task_ot_negative_cosine_rate": task_stats["negative_cosine_rate"],
                "structure_ot_negative_cosine_rate": structure_stats["negative_cosine_rate"],
                "task_negative_conflict_reduction": task_reduction,
                "structure_negative_conflict_reduction": structure_reduction,
                "raw_sign_conflict_rate": raw_stats["sign_conflict_rate"],
                "task_ot_sign_conflict_rate": task_stats["sign_conflict_rate"],
                "structure_ot_sign_conflict_rate": structure_stats["sign_conflict_rate"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-csv", required=True)
    parser.add_argument("--probe-patterns", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-probe-round-gap", type=int, default=1)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paired = pd.read_csv(args.paired_csv)
    matched = prepare_features(match_probe(paired, load_probes(args.probe_patterns)))

    if int(matched["probe_round_gap"].max()) > args.max_probe_round_gap:
        raise RuntimeError(
            f"Probe is too far from selected round: max_gap={matched['probe_round_gap'].max()}"
        )

    predictive = pd.DataFrame(
        [
            leave_one_dataset_out(matched, feature_set, outcome)
            for outcome in ["oracle_headroom", "shared_vs_local", "oracle_vs_local"]
            for feature_set in [
                "structural_features",
                "task_features",
                "combined_features",
            ]
        ]
    )

    distance = pd.DataFrame(
        [
            {
                "score": name,
                "shared_negative_transfer_auc": roc_auc(
                    matched["shared_vs_local"] < 0.0,
                    matched[column],
                ),
                "shared_loss_spearman": spearman(
                    matched[column], -matched["shared_vs_local"]
                ),
                "headroom_spearman": spearman(
                    matched[column], matched["oracle_headroom"]
                ),
            }
            for column, name in [
                ("task_distance_to_barycenter", "task_ot_distance"),
                ("structure_distance_to_barycenter", "structure_ot_distance"),
                ("task_structure_w1", "task_structure_mismatch"),
            ]
        ]
    )
    conflict = conflict_analysis(matched)

    task_pred = predictive[
        predictive["outcome"].eq("oracle_headroom")
        & predictive["feature_set"].eq("task_features")
    ].iloc[0]
    structure_pred = predictive[
        predictive["outcome"].eq("oracle_headroom")
        & predictive["feature_set"].eq("structural_features")
    ].iloc[0]
    task_rho = abs(float(task_pred["loocv_spearman"]))
    structure_rho = abs(float(structure_pred["loocv_spearman"]))
    task_mae = float(task_pred["loocv_mae"])
    structure_mae = float(structure_pred["loocv_mae"])
    h1 = bool(
        np.isfinite(task_rho)
        and task_rho >= 0.50
        and (task_rho >= structure_rho + 0.15 or task_mae <= 0.90 * structure_mae)
    )

    task_distance = distance[distance["score"].eq("task_ot_distance")].iloc[0]
    structure_distance = distance[distance["score"].eq("structure_ot_distance")].iloc[0]
    task_auc = float(task_distance["shared_negative_transfer_auc"])
    structure_auc = float(structure_distance["shared_negative_transfer_auc"])
    h2 = bool(
        np.isfinite(task_auc)
        and task_auc >= 0.70
        and (not np.isfinite(structure_auc) or task_auc >= structure_auc + 0.05)
    )

    task_reduction = float(conflict["task_negative_conflict_reduction"].mean())
    structure_reduction = float(conflict["structure_negative_conflict_reduction"].mean())
    cosine_gain = float((conflict["task_ot_mean_cosine"] - conflict["raw_mean_cosine"]).mean())
    h3 = bool(
        (task_reduction >= 0.30 or cosine_gain >= 0.15)
        and (task_reduction >= structure_reduction + 0.05 or cosine_gain >= 0.20)
    )

    passed = int(h1) + int(h2) + int(h3)
    seed_count = int(matched["seed"].nunique())
    observation_count = int(len(matched))
    if seed_count < 3 or observation_count < 18:
        decision = "INSUFFICIENT_3SEED_EVIDENCE"
    elif passed >= 2:
        decision = "PROCEED_TO_FEDSCOPE_CANONICALIZATION"
    elif passed == 1:
        decision = "INCONCLUSIVE_ADD_TWITCH6"
    else:
        decision = "STOP_FEDSCOPE_TASK_SPECTRAL_HYPOTHESIS"

    go = pd.DataFrame(
        [
            {
                "decision": decision,
                "observation_count": observation_count,
                "seed_count": seed_count,
                "h1_task_spectrum_predictive": int(h1),
                "h2_task_ot_predicts_negative_transfer": int(h2),
                "h3_task_ot_reduces_gradient_conflict": int(h3),
                "passed_hypothesis_count": passed,
                "task_headroom_loocv_spearman": float(task_pred["loocv_spearman"]),
                "structure_headroom_loocv_spearman": float(
                    structure_pred["loocv_spearman"]
                ),
                "task_headroom_loocv_mae": task_mae,
                "structure_headroom_loocv_mae": structure_mae,
                "task_distance_negative_transfer_auc": task_auc,
                "structure_distance_negative_transfer_auc": structure_auc,
                "task_negative_conflict_reduction_mean": task_reduction,
                "structure_negative_conflict_reduction_mean": structure_reduction,
                "task_mean_cosine_gain": cosine_gain,
                "max_probe_round_gap": int(matched["probe_round_gap"].max()),
            }
        ]
    )

    matched.drop(
        columns=[
            "centers_array",
            "task_array",
            "structure_array",
            "gradient_array",
            "structural_features",
            "task_features",
            "combined_features",
        ],
        errors="ignore",
    ).to_csv(output / "fedscope_matched_observations.csv", index=False)
    predictive.to_csv(output / "fedscope_predictive_results.csv", index=False)
    distance.to_csv(output / "fedscope_distance_results.csv", index=False)
    conflict.to_csv(output / "fedscope_conflict_by_seed.csv", index=False)
    go.to_csv(output / "fedscope_go_nogo.csv", index=False)

    print("\n=== FEDSCOPE PREDICTIVE ===")
    print(predictive.to_string(index=False))
    print("\n=== FEDSCOPE DISTANCE ===")
    print(distance.to_string(index=False))
    print("\n=== FEDSCOPE CONFLICT ===")
    print(conflict.to_string(index=False))
    print("\n=== FEDSCOPE GO/NO-GO ===")
    print(go.to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
