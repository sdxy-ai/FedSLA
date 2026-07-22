#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import torch


TensorState = Dict[str, torch.Tensor]


def compare_states(
    left: TensorState,
    right: TensorState,
    *,
    atol: float,
    rtol: float,
) -> Tuple[
    float,
    float,
    int,
    str,
    float,
]:
    if set(left) != set(right):
        missing = sorted(set(left) - set(right))
        extra = sorted(set(right) - set(left))
        raise RuntimeError(
            "state keys differ: "
            f"left_only={missing} right_only={extra}"
        )

    global_max_abs = 0.0
    global_max_rel = 0.0
    total_violations = 0
    worst_name = ""
    worst_abs = 0.0

    for name in sorted(left):
        a = left[name].detach().cpu()
        b = right[name].detach().cpu()

        if (
            a.shape != b.shape
            or a.dtype != b.dtype
        ):
            raise RuntimeError(
                f"state metadata differs for {name}: "
                f"{a.shape}/{a.dtype} vs "
                f"{b.shape}/{b.dtype}"
            )

        if not (
            torch.is_floating_point(a)
            or torch.is_complex(a)
        ):
            violations = int(
                (~a.eq(b)).sum().item()
            )
            max_abs = (
                0.0
                if violations == 0
                else float("inf")
            )
            max_rel = max_abs
        else:
            a64 = a.to(torch.float64)
            b64 = b.to(torch.float64)
            difference = (a64 - b64).abs()
            allowance = (
                float(atol)
                + float(rtol) * b64.abs()
            )
            violations = int(
                (difference > allowance)
                .sum()
                .item()
            )
            max_abs = float(
                difference.max().item()
                if difference.numel()
                else 0.0
            )
            denominator = torch.maximum(
                b64.abs(),
                torch.full_like(
                    b64,
                    float(atol),
                ),
            )
            relative = difference / denominator
            max_rel = float(
                relative.max().item()
                if relative.numel()
                else 0.0
            )

        total_violations += violations
        global_max_abs = max(
            global_max_abs,
            max_abs,
        )
        global_max_rel = max(
            global_max_rel,
            max_rel,
        )
        if max_abs > worst_abs:
            worst_abs = max_abs
            worst_name = name

    return (
        global_max_abs,
        global_max_rel,
        total_violations,
        worst_name,
        worst_abs,
    )


def load_metrics(
    directory: Path,
) -> pd.DataFrame:
    frame = pd.read_csv(
        directory / "client_metrics.csv"
    )
    required = [
        "round",
        "client_id",
        "dataset",
        "base_training_seed",
        "base_val_macro_f1",
        "base_test_macro_f1",
    ]
    missing = [
        column
        for column in required
        if column not in frame.columns
    ]
    if missing:
        raise RuntimeError(
            f"missing metric columns: {missing}"
        )
    return frame[required].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shared-dir",
        required=True,
    )
    parser.add_argument(
        "--oracle-dir",
        required=True,
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=2e-6,
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--metric-tolerance",
        type=float,
        default=1e-12,
    )
    args = parser.parse_args()

    shared_dir = Path(args.shared_dir)
    oracle_dir = Path(args.oracle_dir)
    shared_states = (
        shared_dir / "parity_states"
    )
    oracle_states = (
        oracle_dir / "parity_states"
    )

    if not shared_states.is_dir():
        raise RuntimeError(
            f"missing {shared_states}; rerun with "
            "XN_SAVE_PARITY_STATES=1"
        )
    if not oracle_states.is_dir():
        raise RuntimeError(
            f"missing {oracle_states}; rerun with "
            "XN_SAVE_PARITY_STATES=1"
        )

    shared_metrics = load_metrics(
        shared_dir
    )
    oracle_metrics = load_metrics(
        oracle_dir
    )
    key = [
        "round",
        "client_id",
        "dataset",
    ]
    metrics = shared_metrics.merge(
        oracle_metrics,
        on=key,
        suffixes=("_shared", "_oracle"),
        how="outer",
        indicator=True,
    )
    if not metrics["_merge"].eq("both").all():
        raise RuntimeError(
            "metric rows do not align"
        )

    rows = []
    all_pass = True

    for _, row in metrics.iterrows():
        round_index = int(row["round"])
        client_id = int(row["client_id"])
        filename = (
            f"round_{round_index:03d}_"
            f"client_{client_id:03d}.pt"
        )
        shared_payload = torch.load(
            shared_states / filename,
            map_location="cpu",
            weights_only=False,
        )
        oracle_payload = torch.load(
            oracle_states / filename,
            map_location="cpu",
            weights_only=False,
        )

        base_result = compare_states(
            shared_payload[
                "non_adapter_state"
            ],
            oracle_payload[
                "non_adapter_state"
            ],
            atol=args.atol,
            rtol=args.rtol,
        )
        upload_result = compare_states(
            shared_payload[
                "shared_upload_state"
            ],
            oracle_payload[
                "shared_upload_state"
            ],
            atol=args.atol,
            rtol=args.rtol,
        )

        val_error = abs(
            float(
                row[
                    "base_val_macro_f1_shared"
                ]
            )
            - float(
                row[
                    "base_val_macro_f1_oracle"
                ]
            )
        )
        test_error = abs(
            float(
                row[
                    "base_test_macro_f1_shared"
                ]
            )
            - float(
                row[
                    "base_test_macro_f1_oracle"
                ]
            )
        )
        seed_match = bool(
            int(
                row[
                    "base_training_seed_shared"
                ]
            )
            == int(
                row[
                    "base_training_seed_oracle"
                ]
            )
        )
        passed = bool(
            seed_match
            and base_result[2] == 0
            and upload_result[2] == 0
            and val_error
            <= args.metric_tolerance
            and test_error
            <= args.metric_tolerance
        )
        all_pass = all_pass and passed

        rows.append(
            {
                "round": round_index,
                "client_id": client_id,
                "dataset": row["dataset"],
                "seed_match": seed_match,
                "base_max_abs": (
                    base_result[0]
                ),
                "base_max_rel": (
                    base_result[1]
                ),
                "base_violation_count": (
                    base_result[2]
                ),
                "base_worst_tensor": (
                    base_result[3]
                ),
                "upload_max_abs": (
                    upload_result[0]
                ),
                "upload_max_rel": (
                    upload_result[1]
                ),
                "upload_violation_count": (
                    upload_result[2]
                ),
                "upload_worst_tensor": (
                    upload_result[3]
                ),
                "val_abs_error": val_error,
                "test_abs_error": test_error,
                "row_pass": passed,
            }
        )

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))

    print(
        "\nDECISION="
        + (
            "PASS_NUMERIC_BASE_PARITY"
            if all_pass
            else "FAIL_NUMERIC_BASE_PARITY"
        )
    )
    print(
        "global_base_max_abs="
        f"{result['base_max_abs'].max():.16g}"
    )
    print(
        "global_upload_max_abs="
        f"{result['upload_max_abs'].max():.16g}"
    )
    print(
        "global_base_violations="
        f"{int(result['base_violation_count'].sum())}"
    )
    print(
        "global_upload_violations="
        f"{int(result['upload_violation_count'].sum())}"
    )
    print(
        f"tolerances: atol={args.atol} "
        f"rtol={args.rtol}"
    )

    raise SystemExit(
        0 if all_pass else 1
    )


if __name__ == "__main__":
    main()
