#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


RUN_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<scenario>[^_]+)_"
    r"oracle_(?P<rounds>\d+)r_seed_(?P<seed>\d+)$"
)


def parse_array(value: object) -> np.ndarray:
    return np.asarray(
        json.loads(str(value)),
        dtype=np.float64,
    )


def normalize_distribution(
    value: np.ndarray,
) -> np.ndarray:
    value = np.maximum(
        np.asarray(
            value,
            dtype=np.float64,
        ),
        1e-10,
    )
    return value / value.sum()


def simplex_projection(
    value: np.ndarray,
) -> np.ndarray:
    value = np.asarray(
        value,
        dtype=np.float64,
    )

    sorted_value = np.sort(value)[::-1]
    cumulative = np.cumsum(
        sorted_value
    ) - 1.0

    indices = np.arange(
        1,
        len(value) + 1,
        dtype=np.float64,
    )

    valid = (
        sorted_value
        - cumulative / indices
        > 0.0
    )

    if not valid.any():
        return np.full_like(
            value,
            1.0 / len(value),
        )

    rho = int(
        np.nonzero(valid)[0][-1]
    )
    theta = (
        cumulative[rho]
        / float(rho + 1)
    )

    result = np.maximum(
        value - theta,
        0.0,
    )

    return result / max(
        result.sum(),
        1e-12,
    )


def sinkhorn_plan(
    source: np.ndarray,
    target: np.ndarray,
    centers: np.ndarray,
    *,
    epsilon: float,
    iterations: int = 500,
) -> np.ndarray:
    source = normalize_distribution(
        source
    )
    target = normalize_distribution(
        target
    )

    scale = max(
        float(
            centers.max()
            - centers.min()
        ),
        1e-12,
    )
    normalized_centers = (
        centers / scale
    )

    cost = (
        normalized_centers[:, None]
        - normalized_centers[None, :]
    ) ** 2

    kernel = np.maximum(
        np.exp(
            -cost
            / max(epsilon, 1e-8)
        ),
        1e-300,
    )

    left = np.ones_like(source)
    right = np.ones_like(target)

    for _ in range(iterations):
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
            np.abs(
                left - previous
            )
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


def transport_gradient(
    gradient: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    centers: np.ndarray,
    *,
    epsilon: float,
) -> np.ndarray:
    plan = sinkhorn_plan(
        source,
        target,
        centers,
        epsilon=epsilon,
    )

    return (
        plan.T @ gradient
    ) / np.maximum(
        target[:, None],
        1e-8,
    )


def unit_gradients(
    gradients: List[np.ndarray],
) -> np.ndarray:
    matrix = np.stack(
        [
            gradient.reshape(-1)
            for gradient in gradients
        ],
        axis=0,
    )

    norm = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True,
    )

    return matrix / np.maximum(
        norm,
        1e-12,
    )


def objective_gradient(
    gram: np.ndarray,
    weights: np.ndarray,
    regularization: float,
) -> np.ndarray:
    uniform = np.full_like(
        weights,
        1.0 / len(weights),
    )

    return (
        gram @ weights
        + regularization
        * (weights - uniform)
    )


def solve_mgda(
    gradients: np.ndarray,
    *,
    regularization: float,
    max_iterations: int,
    tolerance: float,
) -> np.ndarray:
    client_count = gradients.shape[0]
    gram = gradients @ gradients.T

    weights = np.full(
        client_count,
        1.0 / client_count,
        dtype=np.float64,
    )

    lipschitz = float(
        np.linalg.eigvalsh(
            gram
            + regularization
            * np.eye(client_count)
        ).max()
    )
    step = 1.0 / max(
        lipschitz,
        1e-8,
    )

    for _ in range(max_iterations):
        candidate = simplex_projection(
            weights
            - step
            * objective_gradient(
                gram,
                weights,
                regularization,
            )
        )

        if np.max(
            np.abs(
                candidate - weights
            )
        ) < tolerance:
            weights = candidate
            break

        weights = candidate

    return weights


def direction_metrics(
    gradients: np.ndarray,
    direction: np.ndarray,
) -> Dict[str, float]:
    direction_norm = float(
        np.linalg.norm(direction)
    )

    if direction_norm <= 1e-12:
        cosine = np.zeros(
            gradients.shape[0],
            dtype=np.float64,
        )
        dot = np.zeros_like(cosine)
    else:
        dot = gradients @ direction
        cosine = (
            dot / direction_norm
        )

    positive_projection = np.maximum(
        cosine,
        0.0,
    )

    shared_energy = float(
        np.mean(
            positive_projection ** 2
        )
    )

    return {
        "direction_norm": direction_norm,
        "coverage": float(
            (dot > 1e-10).mean()
        ),
        "strict_margin_coverage": float(
            (cosine >= 0.02).mean()
        ),
        "worst_cosine": float(
            cosine.min()
        ),
        "mean_cosine": float(
            cosine.mean()
        ),
        "shared_energy_fraction": (
            shared_energy
        ),
        "private_residual_fraction": float(
            1.0 - shared_energy
        ),
    }


def effective_client_count(
    weights: np.ndarray,
) -> float:
    return float(
        1.0
        / np.maximum(
            np.sum(weights ** 2),
            1e-12,
        )
    )


def evaluate_variant(
    gradients: List[np.ndarray],
    *,
    regularization: float,
    max_iterations: int,
) -> Dict[str, float]:
    normalized = unit_gradients(
        gradients
    )

    fedavg_weights = np.full(
        normalized.shape[0],
        1.0 / normalized.shape[0],
    )
    fedavg_direction = (
        fedavg_weights @ normalized
    )

    mgda_weights = solve_mgda(
        normalized,
        regularization=regularization,
        max_iterations=max_iterations,
        tolerance=1e-10,
    )
    mgda_direction = (
        mgda_weights @ normalized
    )

    fedavg = direction_metrics(
        normalized,
        fedavg_direction,
    )
    mgda = direction_metrics(
        normalized,
        mgda_direction,
    )

    result = {}

    for key, value in fedavg.items():
        result[f"fedavg_{key}"] = value

    for key, value in mgda.items():
        result[f"mgda_{key}"] = value

    result.update(
        {
            "mgda_effective_clients": (
                effective_client_count(
                    mgda_weights
                )
            ),
            "mgda_max_weight": float(
                mgda_weights.max()
            ),
            "mgda_weight_entropy": float(
                -np.sum(
                    mgda_weights
                    * np.log(
                        np.maximum(
                            mgda_weights,
                            1e-12,
                        )
                    )
                )
            ),
            "mgda_weights": json.dumps(
                mgda_weights.tolist(),
                separators=(",", ":"),
            ),
        }
    )

    return result


def discover_probe_files(
    pattern: str,
) -> List[Path]:
    files = []

    for value in glob.glob(pattern):
        path = Path(value)

        if path.is_dir():
            candidate = (
                path
                / "fedscope_probe.csv"
            )
            if (
                candidate.is_file()
                and RUN_RE.match(
                    path.name
                )
            ):
                files.append(candidate)
        elif (
            path.is_file()
            and path.name
            == "fedscope_probe.csv"
        ):
            files.append(path)

    files = sorted(set(files))

    if not files:
        raise RuntimeError(
            "No oracle fedscope_probe.csv "
            "matched the input pattern"
        )

    return files


def load_probes(
    pattern: str,
) -> pd.DataFrame:
    frames = []

    for path in discover_probe_files(
        pattern
    ):
        frame = pd.read_csv(path)

        required = [
            "scenario",
            "seed",
            "round",
            "client_id",
            "dataset",
            "band_centers",
            "task_signature",
            "structure_signature",
            "gradient_band_matrix",
        ]

        missing = [
            column
            for column in required
            if column not in frame.columns
        ]

        if missing:
            raise RuntimeError(
                f"{path} missing columns: "
                f"{missing}"
            )

        frames.append(frame)

    return pd.concat(
        frames,
        ignore_index=True,
    )


def analyze(
    probes: pd.DataFrame,
    *,
    epsilon: float,
    regularization: float,
    max_iterations: int,
) -> pd.DataFrame:
    rows = []

    for (
        scenario,
        seed,
        round_index,
    ), group in probes.groupby(
        [
            "scenario",
            "seed",
            "round",
        ],
        dropna=False,
    ):
        group = group.sort_values(
            "client_id"
        )

        centers = parse_array(
            group[
                "band_centers"
            ].iloc[0]
        )
        task_signatures = [
            parse_array(value)
            for value in group[
                "task_signature"
            ]
        ]
        structure_signatures = [
            parse_array(value)
            for value in group[
                "structure_signature"
            ]
        ]
        gradients = [
            parse_array(value)
            for value in group[
                "gradient_band_matrix"
            ]
        ]

        task_target = normalize_distribution(
            np.mean(
                np.stack(
                    task_signatures
                ),
                axis=0,
            )
        )
        structure_target = (
            normalize_distribution(
                np.mean(
                    np.stack(
                        structure_signatures
                    ),
                    axis=0,
                )
            )
        )

        task_aligned = [
            transport_gradient(
                gradient,
                signature,
                task_target,
                centers,
                epsilon=epsilon,
            )
            for gradient, signature
            in zip(
                gradients,
                task_signatures,
            )
        ]

        structure_aligned = [
            transport_gradient(
                gradient,
                signature,
                structure_target,
                centers,
                epsilon=epsilon,
            )
            for gradient, signature
            in zip(
                gradients,
                structure_signatures,
            )
        ]

        variants = {
            "raw": gradients,
            "task_ot": task_aligned,
            "structure_ot": (
                structure_aligned
            ),
        }

        variant_metrics = {
            name: evaluate_variant(
                value,
                regularization=(
                    regularization
                ),
                max_iterations=(
                    max_iterations
                ),
            )
            for name, value
            in variants.items()
        }

        for name, metrics in (
            variant_metrics.items()
        ):
            row = {
                "scenario": scenario,
                "seed": int(seed),
                "round": int(
                    round_index
                ),
                "variant": name,
                "client_count": int(
                    len(group)
                ),
            }
            row.update(metrics)
            rows.append(row)

    return pd.DataFrame(rows)


def summarize(
    rows: pd.DataFrame,
) -> pd.DataFrame:
    numeric = [
        column
        for column in rows.columns
        if column
        not in {
            "scenario",
            "seed",
            "round",
            "variant",
            "mgda_weights",
        }
        and pd.api.types.is_numeric_dtype(
            rows[column]
        )
    ]

    return (
        rows.groupby(
            "variant"
        )[numeric]
        .agg(
            ["mean", "std", "median"]
        )
        .reset_index()
    )


def paired_comparison(
    rows: pd.DataFrame,
) -> pd.DataFrame:
    index_columns = [
        "scenario",
        "seed",
        "round",
    ]

    structure = rows[
        rows["variant"].eq(
            "structure_ot"
        )
    ].set_index(index_columns)

    raw = rows[
        rows["variant"].eq("raw")
    ].set_index(index_columns)

    task = rows[
        rows["variant"].eq(
            "task_ot"
        )
    ].set_index(index_columns)

    common = (
        structure.index
        .intersection(raw.index)
        .intersection(task.index)
    )

    metrics = [
        "fedavg_coverage",
        "fedavg_worst_cosine",
        "fedavg_mean_cosine",
        "mgda_coverage",
        "mgda_strict_margin_coverage",
        "mgda_worst_cosine",
        "mgda_mean_cosine",
        "mgda_direction_norm",
        "mgda_shared_energy_fraction",
        "mgda_private_residual_fraction",
        "mgda_effective_clients",
        "mgda_max_weight",
    ]

    rows_out = []

    for metric in metrics:
        structure_value = (
            structure.loc[common, metric]
            .to_numpy(float)
        )
        raw_value = (
            raw.loc[common, metric]
            .to_numpy(float)
        )
        task_value = (
            task.loc[common, metric]
            .to_numpy(float)
        )

        rows_out.append(
            {
                "metric": metric,
                "round_count": int(
                    len(common)
                ),
                "structure_mean": float(
                    structure_value.mean()
                ),
                "raw_mean": float(
                    raw_value.mean()
                ),
                "task_mean": float(
                    task_value.mean()
                ),
                "structure_minus_raw": float(
                    (
                        structure_value
                        - raw_value
                    ).mean()
                ),
                "structure_minus_task": float(
                    (
                        structure_value
                        - task_value
                    ).mean()
                ),
                "structure_beats_raw_rate": float(
                    (
                        structure_value
                        > raw_value
                        + 1e-12
                    ).mean()
                ),
                "structure_beats_task_rate": float(
                    (
                        structure_value
                        > task_value
                        + 1e-12
                    ).mean()
                ),
            }
        )

    return pd.DataFrame(rows_out)


def decision(
    rows: pd.DataFrame,
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    structure = rows[
        rows["variant"].eq(
            "structure_ot"
        )
    ].copy()

    raw = rows[
        rows["variant"].eq("raw")
    ].copy()

    task = rows[
        rows["variant"].eq(
            "task_ot"
        )
    ].copy()

    key = [
        "scenario",
        "seed",
        "round",
    ]

    merged = (
        structure.set_index(key)
        .add_prefix("structure_")
        .join(
            raw.set_index(key)
            .add_prefix("raw_"),
            how="inner",
        )
        .join(
            task.set_index(key)
            .add_prefix("task_"),
            how="inner",
        )
        .reset_index()
    )

    common_descent_rate = float(
        (
            merged[
                "structure_mgda_coverage"
            ]
            >= 0.999
        ).mean()
    )

    strict_margin_rate = float(
        (
            merged[
                "structure_mgda_"
                "strict_margin_coverage"
            ]
            >= 0.999
        ).mean()
    )

    nondegenerate_rate = float(
        (
            merged[
                "structure_mgda_"
                "direction_norm"
            ]
            >= 0.10
        ).mean()
    )

    structure_fedavg_gain = float(
        (
            merged[
                "structure_fedavg_"
                "mean_cosine"
            ]
            - merged[
                "raw_fedavg_mean_cosine"
            ]
        ).mean()
    )

    structure_beats_task_rate = float(
        (
            merged[
                "structure_fedavg_"
                "mean_cosine"
            ]
            >= merged[
                "task_fedavg_mean_cosine"
            ]
        ).mean()
    )

    shared_energy = float(
        merged[
            "structure_mgda_"
            "shared_energy_fraction"
        ].median()
    )

    private_energy = float(
        merged[
            "structure_mgda_"
            "private_residual_fraction"
        ].median()
    )

    effective_clients = float(
        merged[
            "structure_mgda_"
            "effective_clients"
        ].median()
    )

    max_weight = float(
        merged[
            "structure_mgda_max_weight"
        ].median()
    )

    gate_common_descent = bool(
        common_descent_rate >= 0.90
        and strict_margin_rate >= 0.70
    )

    gate_non_degenerate = bool(
        nondegenerate_rate >= 0.80
        and effective_clients >= 2.0
        and max_weight <= 0.75
    )

    gate_shared_private = bool(
        shared_energy >= 0.10
        and private_energy >= 0.20
    )

    gate_structure_value = bool(
        structure_fedavg_gain >= 0.01
        and structure_beats_task_rate
        >= 0.50
    )

    passed = sum(
        [
            gate_common_descent,
            gate_non_degenerate,
            gate_shared_private,
            gate_structure_value,
        ]
    )

    if (
        gate_common_descent
        and gate_non_degenerate
        and gate_shared_private
        and passed >= 3
    ):
        verdict = (
            "PROCEED_FEDSPARC_"
            "MINIMAL_TRAINING"
        )
    elif (
        gate_common_descent
        and gate_non_degenerate
        and not gate_structure_value
    ):
        verdict = (
            "PROCEED_PARETO_ONLY_"
            "DROP_OT_CLAIM"
        )
    elif not gate_common_descent:
        verdict = (
            "STOP_COMMON_DESCENT_"
            "USE_CLUSTERED_PERSONALIZATION"
        )
    else:
        verdict = (
            "INCONCLUSIVE_REVISE_"
            "PARETO_REGULARIZATION"
        )

    return pd.DataFrame(
        [
            {
                "decision": verdict,
                "round_count": int(
                    len(merged)
                ),
                "seed_count": int(
                    merged["seed"].nunique()
                ),
                "gate_common_descent": int(
                    gate_common_descent
                ),
                "gate_non_degenerate": int(
                    gate_non_degenerate
                ),
                "gate_shared_private": int(
                    gate_shared_private
                ),
                "gate_structure_value": int(
                    gate_structure_value
                ),
                "passed_gate_count": int(
                    passed
                ),
                "common_descent_round_rate": (
                    common_descent_rate
                ),
                "strict_margin_round_rate": (
                    strict_margin_rate
                ),
                "nondegenerate_round_rate": (
                    nondegenerate_rate
                ),
                "structure_fedavg_"
                "mean_cosine_gain": (
                    structure_fedavg_gain
                ),
                "structure_beats_task_rate": (
                    structure_beats_task_rate
                ),
                "median_shared_energy_fraction": (
                    shared_energy
                ),
                "median_private_residual_fraction": (
                    private_energy
                ),
                "median_effective_clients": (
                    effective_clients
                ),
                "median_max_mgda_weight": (
                    max_weight
                ),
            }
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "probe_pattern",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    parser.add_argument(
        "--sinkhorn-epsilon",
        type=float,
        default=0.08,
    )
    parser.add_argument(
        "--mgda-regularization",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5000,
    )

    args = parser.parse_args()

    output = Path(
        args.output_dir
    )
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    probes = load_probes(
        args.probe_pattern
    )

    rows = analyze(
        probes,
        epsilon=(
            args.sinkhorn_epsilon
        ),
        regularization=(
            args.mgda_regularization
        ),
        max_iterations=(
            args.max_iterations
        ),
    )

    aggregate = summarize(rows)
    comparison = paired_comparison(
        rows
    )
    go = decision(
        rows,
        comparison,
    )

    rows.to_csv(
        output
        / "fedsparc_round_metrics.csv",
        index=False,
    )
    aggregate.to_csv(
        output
        / "fedsparc_variant_summary.csv",
        index=False,
    )
    comparison.to_csv(
        output
        / "fedsparc_paired_comparison.csv",
        index=False,
    )
    go.to_csv(
        output
        / "fedsparc_go_nogo.csv",
        index=False,
    )

    print(
        "\n=== FEDSPARC VARIANT SUMMARY ==="
    )
    print(
        aggregate.to_string(
            index=False
        )
    )

    print(
        "\n=== FEDSPARC PAIRED COMPARISON ==="
    )
    print(
        comparison.to_string(
            index=False
        )
    )

    print(
        "\n=== FEDSPARC GO/NO-GO ==="
    )
    print(
        go.to_string(
            index=False
        )
    )

    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
