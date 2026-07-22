#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def selected_columns(frame: pd.DataFrame) -> pd.DataFrame:
    required = [
        "round",
        "client_id",
        "dataset",
        "base_training_seed",
        "base_state_digest",
        "shared_upload_digest",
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
            f"missing protocol columns: {missing}"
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
        "--metric-tolerance",
        type=float,
        default=1e-12,
    )
    args = parser.parse_args()

    shared = selected_columns(
        pd.read_csv(
            Path(args.shared_dir)
            / "client_metrics.csv"
        )
    )
    oracle = selected_columns(
        pd.read_csv(
            Path(args.oracle_dir)
            / "client_metrics.csv"
        )
    )

    key = [
        "round",
        "client_id",
        "dataset",
    ]
    merged = shared.merge(
        oracle,
        on=key,
        suffixes=("_shared", "_oracle"),
        how="outer",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise RuntimeError(
            "shared/oracle rows do not align"
        )

    merged["seed_match"] = (
        merged["base_training_seed_shared"]
        == merged["base_training_seed_oracle"]
    )
    merged["base_digest_match"] = (
        merged["base_state_digest_shared"]
        == merged["base_state_digest_oracle"]
    )
    merged["upload_digest_match"] = (
        merged["shared_upload_digest_shared"]
        == merged["shared_upload_digest_oracle"]
    )
    merged["val_abs_error"] = (
        merged["base_val_macro_f1_shared"]
        - merged["base_val_macro_f1_oracle"]
    ).abs()
    merged["test_abs_error"] = (
        merged["base_test_macro_f1_shared"]
        - merged["base_test_macro_f1_oracle"]
    ).abs()

    columns = [
        *key,
        "seed_match",
        "base_digest_match",
        "upload_digest_match",
        "val_abs_error",
        "test_abs_error",
    ]
    print(merged[columns].to_string(index=False))

    passed = bool(
        merged["seed_match"].all()
        and merged["base_digest_match"].all()
        and merged["upload_digest_match"].all()
        and merged["val_abs_error"].max()
        <= args.metric_tolerance
        and merged["test_abs_error"].max()
        <= args.metric_tolerance
    )
    print(
        "\nDECISION="
        + (
            "PASS_EXACT_BASE_PARITY"
            if passed
            else "FAIL_BASE_PARITY"
        )
    )
    print(
        "max_val_abs_error="
        f"{merged['val_abs_error'].max():.16g}"
    )
    print(
        "max_test_abs_error="
        f"{merged['test_abs_error'].max():.16g}"
    )

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
