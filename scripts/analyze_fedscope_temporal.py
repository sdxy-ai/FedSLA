#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


RUN_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<scenario>[^_]+)_"
    r"(?P<method>local|shared|oracle)_"
    r"(?P<rounds>\d+)r_seed_(?P<seed>\d+)$"
)


def arr(value):
    return np.asarray(
        json.loads(str(value)),
        dtype=float,
    )


def spearman(a, b):
    frame = pd.DataFrame(
        {"a": a, "b": b}
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()
    if (
        len(frame) < 3
        or frame["a"].nunique() < 2
        or frame["b"].nunique() < 2
    ):
        return float("nan")
    return float(
        frame["a"].rank().corr(
            frame["b"].rank()
        )
    )


def w1(a, b, centers):
    a = np.maximum(a, 0.0)
    b = np.maximum(b, 0.0)
    a = a / max(a.sum(), 1e-12)
    b = b / max(b.sum(), 1e-12)
    return float(
        np.sum(
            np.abs(
                np.cumsum(a)[:-1]
                - np.cumsum(b)[:-1]
            )
            * np.diff(centers)
        )
    )


def auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    pos = scores[labels]
    neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    total = 0
    for p in pos:
        for n in neg:
            total += 1
            wins += (
                1.0
                if p > n
                else 0.5
                if p == n
                else 0.0
            )
    return float(wins / total)


def ridge_predict(train_x, train_y, test_x):
    mean = train_x.mean(
        axis=0,
        keepdims=True,
    )
    std = train_x.std(
        axis=0,
        keepdims=True,
    )
    std = np.where(
        std < 1e-8,
        1.0,
        std,
    )
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std
    train_x = np.c_[
        np.ones(len(train_x)),
        train_x,
    ]
    test_x = np.c_[
        np.ones(len(test_x)),
        test_x,
    ]
    penalty = np.eye(
        train_x.shape[1]
    )
    penalty[0, 0] = 0.0
    weights = np.linalg.pinv(
        train_x.T @ train_x
        + penalty
    ) @ train_x.T @ train_y
    return test_x @ weights


def loodo(frame, feature_col, outcome):
    prediction = np.full(
        len(frame),
        np.nan,
    )
    fold_rows = []

    for dataset in sorted(
        frame["dataset"].unique()
    ):
        test = frame["dataset"].eq(
            dataset
        ).to_numpy()
        train = ~test
        train_x = np.stack(
            frame.loc[
                train,
                feature_col,
            ].to_list()
        )
        test_x = np.stack(
            frame.loc[
                test,
                feature_col,
            ].to_list()
        )
        train_y = frame.loc[
            train,
            outcome,
        ].to_numpy(float)
        test_y = frame.loc[
            test,
            outcome,
        ].to_numpy(float)
        predicted = ridge_predict(
            train_x,
            train_y,
            test_x,
        )
        prediction[test] = predicted
        fold_rows.append(
            {
                "outcome": outcome,
                "feature_set": feature_col,
                "held_out_dataset": dataset,
                "spearman": spearman(
                    test_y,
                    predicted,
                ),
                "mae": float(
                    np.mean(
                        np.abs(
                            test_y - predicted
                        )
                    )
                ),
            }
        )

    actual = frame[outcome].to_numpy(float)
    folds = pd.DataFrame(fold_rows)
    summary = {
        "outcome": outcome,
        "feature_set": feature_col,
        "global_spearman": spearman(
            actual,
            prediction,
        ),
        "global_mae": float(
            np.mean(
                np.abs(
                    actual - prediction
                )
            )
        ),
        "macro_fold_spearman": float(
            folds["spearman"].mean()
        ),
        "macro_fold_mae": float(
            folds["mae"].mean()
        ),
    }
    return summary, folds


def sinkhorn(source, target, centers):
    source = np.maximum(source, 1e-8)
    target = np.maximum(target, 1e-8)
    source /= source.sum()
    target /= target.sum()

    scaled = centers / max(
        centers.max() - centers.min(),
        1e-12,
    )
    cost = (
        scaled[:, None]
        - scaled[None, :]
    ) ** 2
    kernel = np.maximum(
        np.exp(-cost / 0.08),
        1e-300,
    )
    left = np.ones_like(source)
    right = np.ones_like(target)

    for _ in range(500):
        previous = left.copy()
        left = source / np.maximum(
            kernel @ right,
            1e-300,
        )
        right = target / np.maximum(
            kernel.T @ left,
            1e-300,
        )
        if np.max(
            np.abs(left - previous)
        ) < 1e-10:
            break

    plan = (
        left[:, None]
        * kernel
        * right[None, :]
    )
    return plan / max(
        plan.sum(),
        1e-12,
    )


def transport(gradient, source, target, centers):
    plan = sinkhorn(
        source,
        target,
        centers,
    )
    return (
        plan.T @ gradient
    ) / np.maximum(
        target[:, None],
        1e-8,
    )


def conflict(gradients):
    cosines = []
    for i in range(len(gradients)):
        for j in range(i + 1, len(gradients)):
            a = gradients[i].reshape(-1)
            b = gradients[j].reshape(-1)
            denominator = (
                np.linalg.norm(a)
                * np.linalg.norm(b)
            )
            cosines.append(
                0.0
                if denominator <= 1e-12
                else float(
                    np.dot(a, b)
                    / denominator
                )
            )
    values = np.asarray(cosines)
    return {
        "mean_cosine": float(
            values.mean()
        ),
        "negative_rate": float(
            (values < 0).mean()
        ),
    }


def discover(pattern):
    runs = {}
    for value in glob.glob(pattern):
        path = Path(value)
        if not path.is_dir():
            continue
        match = RUN_RE.match(path.name)
        if match is None:
            continue
        item = match.groupdict()
        runs[
            (
                item["scenario"],
                int(item["seed"]),
                item["method"],
            )
        ] = path
    return runs


def metrics(path, method):
    frame = pd.read_csv(
        path / "client_metrics.csv"
    )
    key = [
        "round",
        "client_id",
        "dataset",
    ]
    columns = key + [
        "val_macro_f1",
        "test_macro_f1",
    ]
    if method == "oracle":
        columns += [
            "val_macro_f1_gain",
            "test_macro_f1_gain",
        ]
    frame = frame[columns].copy()
    return frame.rename(
        columns={
            column: f"{method}_{column}"
            for column in columns
            if column not in key
        }
    )


def build_rows(runs):
    pieces = []
    pairs = sorted(
        {
            (scenario, seed)
            for (
                scenario,
                seed,
                method,
            ) in runs
            if method == "oracle"
        }
    )

    for scenario, seed in pairs:
        dirs = {
            method: runs.get(
                (scenario, seed, method)
            )
            for method in [
                "local",
                "shared",
                "oracle",
            ]
        }
        if any(
            value is None
            for value in dirs.values()
        ):
            raise RuntimeError(
                f"Incomplete methods for "
                f"{scenario} seed={seed}"
            )

        probe = pd.read_csv(
            dirs["oracle"]
            / "fedscope_probe.csv"
        )
        key = [
            "round",
            "client_id",
            "dataset",
        ]
        frame = probe
        for method in [
            "local",
            "shared",
            "oracle",
        ]:
            frame = frame.merge(
                metrics(
                    dirs[method],
                    method,
                ),
                on=key,
                how="inner",
            )

        frame["scenario"] = scenario
        frame["seed"] = seed
        frame["oracle_val_gain"] = frame[
            "oracle_val_macro_f1_gain"
        ]
        frame["oracle_test_gain"] = frame[
            "oracle_test_macro_f1_gain"
        ]
        frame["shared_vs_local_val"] = (
            frame[
                "shared_val_macro_f1"
            ]
            - frame[
                "local_val_macro_f1"
            ]
        )
        frame["oracle_vs_local_val"] = (
            frame[
                "oracle_val_macro_f1"
            ]
            - frame[
                "local_val_macro_f1"
            ]
        )
        pieces.append(frame)

    if not pieces:
        raise RuntimeError(
            "No temporal rows"
        )
    return pd.concat(
        pieces,
        ignore_index=True,
    )


def prepare(frame):
    frame = frame.copy()
    frame["centers"] = frame[
        "band_centers"
    ].map(arr)
    frame["task"] = frame[
        "task_signature"
    ].map(arr)
    frame["structure"] = frame[
        "structure_signature"
    ].map(arr)
    frame["gradient"] = frame[
        "gradient_band_matrix"
    ].map(arr)

    task_distance = np.zeros(len(frame))
    structure_distance = np.zeros(
        len(frame)
    )

    for _, group in frame.groupby(
        ["scenario", "seed", "round"]
    ):
        task_target = np.mean(
            np.stack(
                group["task"].to_list()
            ),
            axis=0,
        )
        task_target /= task_target.sum()
        structure_target = np.mean(
            np.stack(
                group[
                    "structure"
                ].to_list()
            ),
            axis=0,
        )
        structure_target /= (
            structure_target.sum()
        )

        for index, row in group.iterrows():
            position = (
                frame.index.get_loc(index)
            )
            task_distance[position] = w1(
                row["task"],
                task_target,
                row["centers"],
            )
            structure_distance[
                position
            ] = w1(
                row["structure"],
                structure_target,
                row["centers"],
            )

    frame["task_distance"] = task_distance
    frame[
        "structure_distance"
    ] = structure_distance

    frame["task_features"] = [
        np.r_[
            task,
            entropy,
            high_mass,
            centroid,
            distance,
        ]
        for (
            task,
            entropy,
            high_mass,
            centroid,
            distance,
        ) in zip(
            frame["task"],
            frame["task_entropy"],
            frame["task_high_mass"],
            frame["task_centroid"],
            frame["task_distance"],
        )
    ]

    frame["structural_features"] = [
        np.r_[
            structure,
            homophily,
            high_frequency,
            distance,
        ]
        for (
            structure,
            homophily,
            high_frequency,
            distance,
        ) in zip(
            frame["structure"],
            frame["homophily"],
            frame[
                "label_high_frequency_ratio"
            ],
            frame[
                "structure_distance"
            ],
        )
    ]
    frame["combined_features"] = [
        np.r_[task, structure]
        for task, structure in zip(
            frame["task_features"],
            frame[
                "structural_features"
            ],
        )
    ]
    return frame


def conflict_rows(frame):
    rows = []
    for (
        scenario,
        seed,
        round_index,
    ), group in frame.groupby(
        ["scenario", "seed", "round"]
    ):
        centers = group["centers"].iloc[0]
        task_target = np.mean(
            np.stack(
                group["task"].to_list()
            ),
            axis=0,
        )
        task_target /= task_target.sum()
        structure_target = np.mean(
            np.stack(
                group[
                    "structure"
                ].to_list()
            ),
            axis=0,
        )
        structure_target /= (
            structure_target.sum()
        )

        raw = group[
            "gradient"
        ].to_list()
        task = [
            transport(
                row["gradient"],
                row["task"],
                task_target,
                centers,
            )
            for _, row in group.iterrows()
        ]
        structure = [
            transport(
                row["gradient"],
                row["structure"],
                structure_target,
                centers,
            )
            for _, row in group.iterrows()
        ]

        raw_metric = conflict(raw)
        task_metric = conflict(task)
        structure_metric = conflict(
            structure
        )

        raw_negative = raw_metric[
            "negative_rate"
        ]

        def reduction(value):
            if raw_negative <= 0:
                return 0.0
            return (
                raw_negative - value
            ) / raw_negative

        rows.append(
            {
                "scenario": scenario,
                "seed": seed,
                "round": round_index,
                "raw_mean_cosine": (
                    raw_metric[
                        "mean_cosine"
                    ]
                ),
                "task_mean_cosine": (
                    task_metric[
                        "mean_cosine"
                    ]
                ),
                "structure_mean_cosine": (
                    structure_metric[
                        "mean_cosine"
                    ]
                ),
                "task_cosine_gain": (
                    task_metric[
                        "mean_cosine"
                    ]
                    - raw_metric[
                        "mean_cosine"
                    ]
                ),
                "structure_cosine_gain": (
                    structure_metric[
                        "mean_cosine"
                    ]
                    - raw_metric[
                        "mean_cosine"
                    ]
                ),
                "task_conflict_reduction": (
                    reduction(
                        task_metric[
                            "negative_rate"
                        ]
                    )
                ),
                "structure_conflict_reduction": (
                    reduction(
                        structure_metric[
                            "negative_rate"
                        ]
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "result_pattern"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = prepare(
        build_rows(
            discover(
                args.result_pattern
            )
        )
    )

    summaries = []
    folds = []
    for outcome in [
        "oracle_val_gain",
        "oracle_test_gain",
        "shared_vs_local_val",
        "oracle_vs_local_val",
    ]:
        for features in [
            "task_features",
            "structural_features",
            "combined_features",
        ]:
            summary, fold = loodo(
                frame,
                features,
                outcome,
            )
            summaries.append(summary)
            folds.append(fold)

    predictive = pd.DataFrame(
        summaries
    )
    fold_results = pd.concat(
        folds,
        ignore_index=True,
    )
    conflicts = conflict_rows(frame)

    task = predictive[
        predictive["outcome"].eq(
            "oracle_val_gain"
        )
        & predictive["feature_set"].eq(
            "task_features"
        )
    ].iloc[0]
    structure = predictive[
        predictive["outcome"].eq(
            "oracle_val_gain"
        )
        & predictive["feature_set"].eq(
            "structural_features"
        )
    ].iloc[0]

    task_rho = abs(
        float(task["global_spearman"])
    )
    structure_rho = abs(
        float(
            structure[
                "global_spearman"
            ]
        )
    )

    task_auc = auc(
        frame["shared_vs_local_val"] < 0,
        frame["task_distance"],
    )
    structure_auc = auc(
        frame["shared_vs_local_val"] < 0,
        frame["structure_distance"],
    )

    mean_task_reduction = float(
        conflicts[
            "task_conflict_reduction"
        ].mean()
    )
    mean_structure_reduction = float(
        conflicts[
            "structure_conflict_reduction"
        ].mean()
    )
    task_win_rate = float(
        (
            conflicts[
                "task_conflict_reduction"
            ]
            > conflicts[
                "structure_conflict_reduction"
            ]
        ).mean()
    )
    task_cosine_win_rate = float(
        (
            conflicts[
                "task_cosine_gain"
            ]
            > conflicts[
                "structure_cosine_gain"
            ]
        ).mean()
    )

    h1 = bool(
        task_rho >= 0.30
        and (
            task_rho
            >= structure_rho + 0.10
            or float(
                task["global_mae"]
            )
            <= 0.90
            * float(
                structure[
                    "global_mae"
                ]
            )
        )
    )
    h2 = bool(
        np.isfinite(task_auc)
        and task_auc >= 0.65
        and task_auc
        >= structure_auc + 0.05
    )
    h3 = bool(
        mean_task_reduction >= 0.30
        and mean_task_reduction
        >= mean_structure_reduction
        + 0.05
        and (
            task_win_rate >= 0.60
            or task_cosine_win_rate
            >= 0.60
        )
    )

    passed = (
        int(h1)
        + int(h2)
        + int(h3)
    )

    if passed >= 2:
        decision = (
            "PROCEED_TO_FEDSCOPE_"
            "TASK_CANONICALIZATION"
        )
    elif not h1 and not h2:
        decision = (
            "STOP_TASK_SPECTRUM_"
            "PIVOT_STRUCTURE_PARETO"
        )
    else:
        decision = (
            "INCONCLUSIVE_ONE_TARGETED_"
            "EXTERNAL_SCENARIO"
        )

    go = pd.DataFrame(
        [
            {
                "decision": decision,
                "temporal_observation_count": (
                    len(frame)
                ),
                "seed_count": (
                    frame["seed"].nunique()
                ),
                "dataset_count": (
                    frame[
                        "dataset"
                    ].nunique()
                ),
                "seed_round_count": (
                    frame[
                        ["seed", "round"]
                    ]
                    .drop_duplicates()
                    .shape[0]
                ),
                "h1_temporal_predictive": int(
                    h1
                ),
                "h2_temporal_distance": int(
                    h2
                ),
                "h3_task_specific_conflict": int(
                    h3
                ),
                "passed_count": passed,
                "task_gain_spearman": float(
                    task[
                        "global_spearman"
                    ]
                ),
                "structure_gain_spearman": float(
                    structure[
                        "global_spearman"
                    ]
                ),
                "task_gain_mae": float(
                    task["global_mae"]
                ),
                "structure_gain_mae": float(
                    structure[
                        "global_mae"
                    ]
                ),
                "task_negative_transfer_auc": (
                    task_auc
                ),
                "structure_negative_transfer_auc": (
                    structure_auc
                ),
                "task_conflict_reduction_mean": (
                    mean_task_reduction
                ),
                "structure_conflict_reduction_mean": (
                    mean_structure_reduction
                ),
                "task_conflict_win_rate": (
                    task_win_rate
                ),
                "task_cosine_win_rate": (
                    task_cosine_win_rate
                ),
            }
        ]
    )

    frame.drop(
        columns=[
            "centers",
            "task",
            "structure",
            "gradient",
            "task_features",
            "structural_features",
            "combined_features",
        ],
        errors="ignore",
    ).to_csv(
        output
        / "fedscope_temporal_rows.csv",
        index=False,
    )
    predictive.to_csv(
        output
        / "fedscope_temporal_predictive.csv",
        index=False,
    )
    fold_results.to_csv(
        output
        / "fedscope_temporal_folds.csv",
        index=False,
    )
    conflicts.to_csv(
        output
        / "fedscope_temporal_conflict.csv",
        index=False,
    )
    go.to_csv(
        output
        / "fedscope_temporal_go_nogo.csv",
        index=False,
    )

    print(
        "\n=== TEMPORAL PREDICTIVE ==="
    )
    print(
        predictive.to_string(
            index=False
        )
    )
    print(
        "\n=== TEMPORAL CONFLICT ==="
    )
    print(
        conflicts.describe()
        .to_string()
    )
    print(
        "\n=== TEMPORAL GO/NO-GO ==="
    )
    print(
        go.to_string(
            index=False
        )
    )
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
