#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


GLOBAL_COLUMNS = {
    "round": [
        "current_round",
        "curr_round",
        "round",
        "round_idx",
        "communication_round",
    ],
    "val_acc": [
        "current_val_accuracy",
        "curr_val_accuracy",
        "val_accuracy",
        "accuracy_val",
        "current_val_acc",
        "curr_val_acc",
        "val_acc",
    ],
    "val_f1": [
        "current_val_macro_f1",
        "curr_val_macro_f1",
        "val_macro_f1",
        "macro_f1_val",
        "current_val_f1",
        "curr_val_f1",
        "val_f1",
    ],
    "test_acc": [
        "current_test_accuracy",
        "curr_test_accuracy",
        "test_accuracy",
        "accuracy_test",
        "current_test_acc",
        "curr_test_acc",
        "test_acc",
    ],
    "test_f1": [
        "current_test_macro_f1",
        "curr_test_macro_f1",
        "test_macro_f1",
        "macro_f1_test",
        "current_test_f1",
        "curr_test_f1",
        "test_f1",
    ],
    "worst_test_acc": [
        "current_worst_test_accuracy",
        "curr_worst_test_accuracy",
        "worst_test_accuracy",
        "current_worst_test_acc",
        "curr_worst_test_acc",
        "worst_test_acc",
    ],
    "worst_test_f1": [
        "current_worst_test_macro_f1",
        "curr_worst_test_macro_f1",
        "worst_test_macro_f1",
        "current_worst_test_f1",
        "curr_worst_test_f1",
        "worst_test_f1",
    ],
}

CLIENT_COLUMNS = {
    "round": [
        "current_round",
        "curr_round",
        "round",
        "round_idx",
        "communication_round",
    ],
    "client": [
        "client_id",
        "client",
        "client_idx",
        "cid",
    ],
    "val_acc": [
        "val_accuracy",
        "accuracy_val",
        "current_val_accuracy",
        "current_val_acc",
        "val_acc",
    ],
    "val_f1": [
        "val_macro_f1",
        "macro_f1_val",
        "current_val_macro_f1",
        "current_val_f1",
        "val_f1",
    ],
    "test_acc": [
        "test_accuracy",
        "accuracy_test",
        "current_test_accuracy",
        "current_test_acc",
        "test_acc",
    ],
    "test_f1": [
        "test_macro_f1",
        "macro_f1_test",
        "current_test_macro_f1",
        "current_test_f1",
        "test_f1",
        "macro_f1",
    ],
}


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(
    frame: pd.DataFrame,
    candidates: Iterable[str],
    *,
    required: bool = False,
) -> Optional[str]:
    exact = {
        str(column).lower(): str(column)
        for column in frame.columns
    }
    compact = {
        normalize(column): str(column)
        for column in frame.columns
    }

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


def normalized_auc(series: pd.Series) -> float:
    values = numeric(series).dropna().to_numpy(float)
    if values.size == 0:
        return math.nan
    if values.size == 1:
        return float(values[0])
    if hasattr(np, "trapezoid"):
        area = np.trapezoid(values, dx=1.0)
    else:
        area = np.trapz(values, dx=1.0)
    return float(area / (values.size - 1))


def expand(
    patterns: Sequence[str],
    output_dir: Path,
) -> List[Path]:
    output: List[Path] = []
    seen = set()
    output_resolved = output_dir.resolve()

    for pattern in patterns:
        values = [Path(value) for value in glob.glob(pattern)]
        if not values and Path(pattern).exists():
            values = [Path(pattern)]

        for path in values:
            if not path.is_dir():
                continue
            resolved = path.resolve()
            if resolved == output_resolved:
                continue
            if not (
                (path / "ucr_decisions.csv").is_file()
                and (path / "ucr_candidates.csv").is_file()
            ):
                continue
            key = str(resolved)
            if key not in seen:
                seen.add(key)
                output.append(path)

    return sorted(output)


def infer(run_name: str) -> Tuple[str, int, str]:
    lower = run_name.lower()

    dataset = "UNKNOWN"
    for token in ("proteins", "nci1", "dd", "enzymes", "bzr"):
        if f"_{token}_" in f"_{lower}_":
            dataset = token.upper()
            break

    seed_match = re.search(r"_seed_(\d+)$", lower)
    seed = int(seed_match.group(1)) if seed_match else -1

    arm = "unknown"
    for token in ("naive", "lcb", "full"):
        if (
            f"stage1_{token}" in lower
            or f"ucr_{token}_" in lower
            or f"_{token}_" in lower
        ):
            arm = token
            break

    return dataset, seed, arm


def curve_from_metrics(result_dir: Path) -> pd.DataFrame:
    path = result_dir / "metrics.csv"
    if not path.is_file():
        return pd.DataFrame()

    raw = pd.read_csv(path)
    columns = {
        key: find_column(raw, candidates)
        for key, candidates in GLOBAL_COLUMNS.items()
    }

    if columns["round"] is None:
        return pd.DataFrame()

    curve = pd.DataFrame({
        "round": numeric(raw[columns["round"]]),
    })

    for key in (
        "val_acc",
        "val_f1",
        "test_acc",
        "test_f1",
        "worst_test_acc",
        "worst_test_f1",
    ):
        column = columns[key]
        curve[key] = (
            numeric(raw[column])
            if column is not None
            else np.nan
        )

    return (
        curve.dropna(subset=["round"])
        .drop_duplicates("round", keep="last")
        .sort_values("round")
        .reset_index(drop=True)
    )


def curve_from_client_metrics(result_dir: Path) -> pd.DataFrame:
    path = result_dir / "client_metrics.csv"
    if not path.is_file():
        return pd.DataFrame()

    raw = pd.read_csv(path)
    columns = {
        key: find_column(raw, candidates)
        for key, candidates in CLIENT_COLUMNS.items()
    }

    if columns["round"] is None:
        return pd.DataFrame()

    work = pd.DataFrame({
        "round": numeric(raw[columns["round"]]),
    })

    for key in ("val_acc", "val_f1", "test_acc", "test_f1"):
        column = columns[key]
        work[key] = (
            numeric(raw[column])
            if column is not None
            else np.nan
        )

    work = work.dropna(subset=["round"])
    rows: List[Dict[str, float]] = []

    for round_id, group in work.groupby("round", sort=True):
        row: Dict[str, float] = {"round": float(round_id)}

        for key in ("val_acc", "val_f1", "test_acc", "test_f1"):
            values = group[key].dropna().to_numpy(float)
            row[key] = (
                float(values.mean())
                if values.size
                else math.nan
            )

        test_acc = group["test_acc"].dropna().to_numpy(float)
        test_f1 = group["test_f1"].dropna().to_numpy(float)
        row["worst_test_acc"] = (
            float(test_acc.min())
            if test_acc.size
            else math.nan
        )
        row["worst_test_f1"] = (
            float(test_f1.min())
            if test_f1.size
            else math.nan
        )
        rows.append(row)

    return pd.DataFrame(rows)


def performance_summary(result_dir: Path) -> Dict[str, float]:
    global_curve = curve_from_metrics(result_dir)
    client_curve = curve_from_client_metrics(result_dir)

    if global_curve.empty and client_curve.empty:
        return {
            "performance_available": 0,
            "performance_source": "missing",
        }

    if global_curve.empty:
        curve = client_curve.copy()
        source = "client_metrics"
    else:
        curve = global_curve.copy()
        source = "metrics"

        if (
            "val_f1" not in curve
            or curve["val_f1"].dropna().empty
        ) and not client_curve.empty:
            fallback = client_curve[
                [
                    "round",
                    "val_f1",
                    "val_acc",
                    "test_f1",
                    "test_acc",
                    "worst_test_f1",
                    "worst_test_acc",
                ]
            ].copy()
            curve = curve.drop(
                columns=[
                    column
                    for column in fallback.columns
                    if column != "round" and column in curve
                ],
                errors="ignore",
            ).merge(
                fallback,
                on="round",
                how="left",
            )
            source = "metrics+client_metrics"

    if "val_f1" not in curve or curve["val_f1"].dropna().empty:
        return {
            "performance_available": 0,
            "performance_source": source,
        }

    work = curve.dropna(subset=["round", "val_f1"]).copy()

    if "val_acc" not in work:
        work["val_acc"] = np.nan

    # Highest validation Macro-F1, then validation accuracy, then earliest round.
    selected = (
        work.sort_values(
            ["val_f1", "val_acc", "round"],
            ascending=[False, False, True],
            kind="mergesort",
            na_position="last",
        )
        .iloc[0]
    )

    output: Dict[str, float] = {
        "performance_available": 1,
        "performance_source": source,
        "selected_round": int(selected["round"]),
        "selected_val_macro_f1": float(selected["val_f1"]),
        "val_macro_f1_auc": normalized_auc(work["val_f1"]),
        "selected_val_acc": (
            float(selected["val_acc"])
            if math.isfinite(float(selected["val_acc"]))
            else math.nan
        ),
    }

    mapping = {
        "selected_test_macro_f1": "test_f1",
        "selected_test_acc": "test_acc",
        "selected_worst_test_macro_f1": "worst_test_f1",
        "selected_worst_test_acc": "worst_test_acc",
    }

    for output_key, column in mapping.items():
        output[output_key] = (
            float(selected[column])
            if (
                column in selected
                and pd.notna(selected[column])
                and math.isfinite(float(selected[column]))
            )
            else math.nan
        )

    return output


def summarize(result_dir: Path) -> Dict[str, object]:
    decisions = pd.read_csv(result_dir / "ucr_decisions.csv")
    candidates = pd.read_csv(result_dir / "ucr_candidates.csv")
    dataset, seed, arm = infer(result_dir.name)

    def values(
        name: str,
        default: float = 0.0,
    ) -> pd.Series:
        if name not in decisions:
            return pd.Series(
                [default] * len(decisions),
                index=decisions.index,
                dtype=float,
            )
        return (
            pd.to_numeric(decisions[name], errors="coerce")
            .fillna(default)
        )

    accepted = values("accepted") > 0.5
    audit_available = values("audit_available") > 0.5
    opportunities = (
        (values("positive_opportunity") > 0.5)
        & audit_available
    )
    audited_accepted = accepted & audit_available

    activated_count = int(audited_accepted.sum())
    opportunity_count = int(opportunities.sum())
    selected_gamma = values("selected_gamma")

    total_variation = 0.0
    if {"client_id", "round"}.issubset(decisions.columns):
        ordered = decisions.copy()
        ordered["_selected_gamma"] = selected_gamma
        ordered["_round"] = numeric(ordered["round"])
        ordered["_client"] = numeric(ordered["client_id"])
        ordered = ordered.dropna(subset=["_round", "_client"])

        for _, group in ordered.sort_values("_round").groupby("_client"):
            gamma = group["_selected_gamma"].to_numpy(float)
            if gamma.size > 1:
                total_variation += float(
                    np.abs(np.diff(gamma)).sum()
                )

    row: Dict[str, object] = {
        "run_name": result_dir.name,
        "dataset": dataset,
        "seed": seed,
        "arm": arm,
        "decision_count": int(len(decisions)),
        "candidate_count": int(len(candidates)),
        "activation_rate": (
            float(accepted.mean())
            if len(accepted)
            else 0.0
        ),
        "audit_coverage_rate": (
            float(audit_available.mean())
            if len(audit_available)
            else 0.0
        ),
        "fallback_rate": float(values("fallback", 1.0).mean()),
        "selected_gamma_mean": float(selected_gamma.mean()),
        "selected_gamma_positive_mean": (
            float(selected_gamma[accepted].mean())
            if int(accepted.sum())
            else 0.0
        ),
        "gamma_total_variation": total_variation,
        "empirical_false_activation_rate": (
            float(
                values("empirical_false_activation")[
                    audited_accepted
                ].mean()
            )
            if activated_count
            else 0.0
        ),
        "conservative_false_activation_rate": (
            float(
                values("conservative_false_activation")[
                    audited_accepted
                ].mean()
            )
            if activated_count
            else 0.0
        ),
        "empirical_false_closure_rate": float(
            values("empirical_false_closure").mean()
        ),
        "positive_opportunity_rate": float(
            opportunities.mean()
        ),
        "opportunity_coverage": (
            float(
                (audited_accepted & opportunities).sum()
                / opportunity_count
            )
            if opportunity_count
            else 0.0
        ),
        "safety_loss_mean": float(values("safety_loss").mean()),
        "safety_loss_sum": float(values("safety_loss").sum()),
        "utility_regret_mean": float(
            values("utility_regret").mean()
        ),
        "audit_selected_mean_gain": float(
            values("selected_audit_mean_gain").mean()
        ),
        "decision_selected_mean_gain": float(
            values("selected_decision_mean_gain").mean()
        ),
    }

    if "temporal_current_weight" in candidates:
        gamma = pd.to_numeric(
            candidates.get("gamma", 0),
            errors="coerce",
        )
        temporal = pd.to_numeric(
            candidates["temporal_current_weight"],
            errors="coerce",
        )
        valid = temporal[gamma > 0].dropna()
        row["temporal_current_weight_mean"] = (
            float(valid.mean())
            if len(valid)
            else math.nan
        )

    row.update(performance_summary(result_dir))
    return row


def mean_or_nan(frame: pd.DataFrame, column: str) -> float:
    if column not in frame or frame.empty:
        return math.nan
    values = pd.to_numeric(
        frame[column],
        errors="coerce",
    ).dropna()
    return float(values.mean()) if len(values) else math.nan


def paired_rows(valid: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    if valid.empty:
        return pd.DataFrame()

    metrics = (
        "activation_rate",
        "empirical_false_activation_rate",
        "conservative_false_activation_rate",
        "empirical_false_closure_rate",
        "opportunity_coverage",
        "safety_loss_mean",
        "utility_regret_mean",
        "audit_selected_mean_gain",
        "val_macro_f1_auc",
        "selected_test_macro_f1",
        "selected_test_acc",
        "selected_worst_test_macro_f1",
    )

    indexed = valid.set_index(
        ["dataset", "seed", "arm"],
        drop=False,
    )

    for (dataset, seed), group in valid.groupby(
        ["dataset", "seed"],
        sort=True,
    ):
        if "naive" not in set(group["arm"]):
            continue

        base = indexed.loc[(dataset, seed, "naive")]
        if isinstance(base, pd.DataFrame):
            base = base.iloc[0]

        for arm in ("lcb", "full"):
            key = (dataset, seed, arm)
            if key not in indexed.index:
                continue

            current = indexed.loc[key]
            if isinstance(current, pd.DataFrame):
                current = current.iloc[0]

            row: Dict[str, object] = {
                "dataset": dataset,
                "seed": seed,
                "arm": arm,
            }

            for metric in metrics:
                if metric not in current or metric not in base:
                    continue
                current_value = pd.to_numeric(
                    pd.Series([current[metric]]),
                    errors="coerce",
                ).iloc[0]
                base_value = pd.to_numeric(
                    pd.Series([base[metric]]),
                    errors="coerce",
                ).iloc[0]
                if pd.notna(current_value) and pd.notna(base_value):
                    row[f"delta_{metric}"] = float(
                        current_value - base_value
                    )

            rows.append(row)

    return pd.DataFrame(rows)


def full_lcb_equivalence(valid: pd.DataFrame) -> Dict[str, object]:
    metrics = [
        "activation_rate",
        "fallback_rate",
        "selected_gamma_mean",
        "gamma_total_variation",
        "empirical_false_activation_rate",
        "empirical_false_closure_rate",
        "opportunity_coverage",
        "safety_loss_mean",
        "utility_regret_mean",
        "audit_selected_mean_gain",
        "val_macro_f1_auc",
        "selected_test_macro_f1",
    ]

    differences: List[float] = []
    paired_count = 0

    for (dataset, seed), group in valid.groupby(
        ["dataset", "seed"],
        sort=True,
    ):
        arms = set(group["arm"])
        if not {"lcb", "full"}.issubset(arms):
            continue

        lcb = group[group["arm"] == "lcb"].iloc[0]
        full = group[group["arm"] == "full"].iloc[0]
        paired_count += 1

        for metric in metrics:
            if metric not in lcb or metric not in full:
                continue
            left = pd.to_numeric(
                pd.Series([lcb[metric]]),
                errors="coerce",
            ).iloc[0]
            right = pd.to_numeric(
                pd.Series([full[metric]]),
                errors="coerce",
            ).iloc[0]
            if pd.notna(left) and pd.notna(right):
                differences.append(abs(float(left - right)))

    maximum = max(differences) if differences else math.nan
    return {
        "full_lcb_pair_count": paired_count,
        "full_lcb_max_abs_difference": maximum,
        "full_lcb_equivalent": int(
            bool(differences) and maximum <= 1e-12
        ),
    }


def decide(valid: pd.DataFrame) -> Tuple[str, Dict[str, object]]:
    naive = valid[valid["arm"] == "naive"]

    available_arms = set(valid["arm"].dropna().astype(str))
    if "full" in available_arms:
        candidate_arm = "full"
    elif "lcb" in available_arms:
        candidate_arm = "lcb"
    else:
        candidate_arm = "missing"

    candidate = valid[valid["arm"] == candidate_arm]

    diagnostics: Dict[str, object] = {
        "candidate_arm": candidate_arm,
        "candidate_run_count": int(len(candidate)),
        "naive_run_count": int(len(naive)),
    }

    if candidate.empty or naive.empty:
        return "INCONCLUSIVE_MISSING_ARMS", diagnostics

    candidate_far = mean_or_nan(
        candidate,
        "empirical_false_activation_rate",
    )
    naive_far = mean_or_nan(
        naive,
        "empirical_false_activation_rate",
    )
    candidate_loss = mean_or_nan(
        candidate,
        "safety_loss_mean",
    )
    naive_loss = mean_or_nan(
        naive,
        "safety_loss_mean",
    )
    candidate_closure = mean_or_nan(
        candidate,
        "empirical_false_closure_rate",
    )
    candidate_coverage = mean_or_nan(
        candidate,
        "opportunity_coverage",
    )
    candidate_activation = mean_or_nan(
        candidate,
        "activation_rate",
    )
    candidate_opportunity = mean_or_nan(
        candidate,
        "positive_opportunity_rate",
    )
    candidate_test_f1 = mean_or_nan(
        candidate,
        "selected_test_macro_f1",
    )
    naive_test_f1 = mean_or_nan(
        naive,
        "selected_test_macro_f1",
    )
    candidate_worst_f1 = mean_or_nan(
        candidate,
        "selected_worst_test_macro_f1",
    )
    naive_worst_f1 = mean_or_nan(
        naive,
        "selected_worst_test_macro_f1",
    )

    candidate_auc = mean_or_nan(
        candidate,
        "val_macro_f1_auc",
    )
    naive_auc = mean_or_nan(
        naive,
        "val_macro_f1_auc",
    )
    performance_available = int(
        math.isfinite(candidate_auc)
        and math.isfinite(naive_auc)
    )
    delta_auc = (
        candidate_auc - naive_auc
        if performance_available
        else math.nan
    )
    delta_test_f1 = (
        candidate_test_f1 - naive_test_f1
        if (
            math.isfinite(candidate_test_f1)
            and math.isfinite(naive_test_f1)
        )
        else math.nan
    )
    delta_worst_f1 = (
        candidate_worst_f1 - naive_worst_f1
        if (
            math.isfinite(candidate_worst_f1)
            and math.isfinite(naive_worst_f1)
        )
        else math.nan
    )

    diagnostics.update({
        "candidate_empirical_far": candidate_far,
        "naive_empirical_far": naive_far,
        "candidate_safety_loss_mean": candidate_loss,
        "naive_safety_loss_mean": naive_loss,
        "candidate_false_closure_rate": candidate_closure,
        "candidate_opportunity_coverage": candidate_coverage,
        "candidate_activation_rate": candidate_activation,
        "candidate_positive_opportunity_rate": candidate_opportunity,
        "performance_available": performance_available,
        "candidate_val_macro_f1_auc": candidate_auc,
        "naive_val_macro_f1_auc": naive_auc,
        "delta_val_macro_f1_auc": delta_auc,
        "delta_selected_test_macro_f1": delta_test_f1,
        "delta_selected_worst_test_macro_f1": delta_worst_f1,
    })

    if {"full", "lcb"}.issubset(available_arms):
        diagnostics.update(full_lcb_equivalence(valid))

    safety_improves = (
        math.isfinite(candidate_far)
        and math.isfinite(naive_far)
        and candidate_far <= naive_far + 1e-12
        and math.isfinite(candidate_loss)
        and math.isfinite(naive_loss)
        and candidate_loss <= naive_loss + 1e-12
    )
    performance_ok = (
        not performance_available
        or delta_auc >= -0.005
    )
    useful_coverage = (
        math.isfinite(candidate_coverage)
        and candidate_coverage >= 0.20
        and math.isfinite(candidate_closure)
        and candidate_closure <= 0.50
    )
    moderate_power = (
        math.isfinite(candidate_activation)
        and candidate_activation >= 0.05
        and math.isfinite(candidate_coverage)
        and candidate_coverage >= 0.05
    )
    collapsed_to_fallback = (
        math.isfinite(candidate_activation)
        and candidate_activation < 0.02
        and math.isfinite(candidate_opportunity)
        and candidate_opportunity > 0.10
    )

    if safety_improves and performance_ok and useful_coverage:
        return "PROCEED_CANDIDATE_TO_100R", diagnostics

    if safety_improves and performance_ok and moderate_power:
        return "PROCEED_TO_TEMPORAL_PRESELECT_STAGE1D", diagnostics

    if safety_improves and performance_ok and collapsed_to_fallback:
        return "TUNE_UCR_POWER_THEN_REPEAT_30R", diagnostics

    if safety_improves and performance_ok:
        return "REDESIGN_UCR_POWER_MECHANISM", diagnostics

    if safety_improves and not performance_ok:
        return "TUNE_UCR_PERFORMANCE_THEN_REPEAT_30R", diagnostics

    return "STOP_OR_REDESIGN_UCR", diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/ucr_stage1_analysis"),
    )
    args = parser.parse_args()

    paths = expand(args.patterns, args.output_dir)
    if not paths:
        raise SystemExit(
            "No valid UCR result directories found. "
            "Each directory must contain ucr_decisions.csv "
            "and ucr_candidates.csv."
        )

    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, object]] = []

    for path in paths:
        try:
            rows.append(summarize(path))
        except Exception as exc:
            errors.append({
                "run_name": path.name,
                "result_dir": str(path),
                "error": repr(exc),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(
        args.output_dir / "ucr_run_summary.csv",
        index=False,
    )
    pd.DataFrame(errors).to_csv(
        args.output_dir / "ucr_analysis_errors.csv",
        index=False,
    )

    metrics = [
        "activation_rate",
        "fallback_rate",
        "empirical_false_activation_rate",
        "conservative_false_activation_rate",
        "empirical_false_closure_rate",
        "positive_opportunity_rate",
        "opportunity_coverage",
        "safety_loss_mean",
        "utility_regret_mean",
        "audit_selected_mean_gain",
        "decision_selected_mean_gain",
        "val_macro_f1_auc",
        "selected_test_macro_f1",
        "selected_test_acc",
        "selected_worst_test_macro_f1",
    ]

    aggregations = {
        metric: ["mean", "std"]
        for metric in metrics
        if metric in frame.columns
    }

    if not frame.empty and aggregations:
        aggregate = frame.groupby(
            ["dataset", "arm"],
            dropna=False,
        ).agg(aggregations)
        aggregate.columns = [
            "_".join(column)
            for column in aggregate.columns
        ]
        aggregate = aggregate.reset_index()
    else:
        aggregate = pd.DataFrame()

    aggregate.to_csv(
        args.output_dir / "ucr_dataset_arm_summary.csv",
        index=False,
    )

    paired = paired_rows(frame)
    paired.to_csv(
        args.output_dir / "ucr_paired_vs_naive.csv",
        index=False,
    )

    decision, diagnostics = decide(frame)
    go_no_go = {
        "decision": decision,
        **diagnostics,
    }
    pd.DataFrame([go_no_go]).to_csv(
        args.output_dir / "ucr_go_nogo.csv",
        index=False,
    )

    print("\n=== UCR RUN SUMMARY ===")
    print(frame.to_string(index=False))

    if errors:
        print("\n=== ANALYSIS ERRORS ===")
        print(pd.DataFrame(errors).to_string(index=False))

    print("\n=== UCR GO/NO-GO ===")
    print(pd.DataFrame([go_no_go]).to_string(index=False))
    print(f"\nSaved to: {args.output_dir}")


if __name__ == "__main__":
    main()