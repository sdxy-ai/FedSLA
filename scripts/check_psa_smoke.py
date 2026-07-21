#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    root = args.result_dir

    required = [
        root / "metrics.csv",
        root / "client_metrics.csv",
        root / "psa_layer_diagnostics.csv",
    ]
    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]
    if missing:
        raise SystemExit(
            "PSA smoke missing files:\n"
            + "\n".join(missing)
        )

    diagnostics = pd.read_csv(
        root / "psa_layer_diagnostics.csv"
    )
    required_columns = {
        "round",
        "client_id",
        "layer",
        "active",
        "residual_ratio",
        "shared_spectral_shift",
        "adapted_spectral_shift",
        "spectral_recovery",
    }
    missing_columns = (
        required_columns
        - set(diagnostics.columns)
    )
    if missing_columns:
        raise SystemExit(
            "PSA diagnostic columns missing: "
            + ", ".join(
                sorted(missing_columns)
            )
        )
    if diagnostics.empty:
        raise SystemExit(
            "PSA diagnostics are empty"
        )
    numeric = diagnostics[
        [
            "residual_ratio",
            "shared_spectral_shift",
            "adapted_spectral_shift",
            "spectral_recovery",
        ]
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if not np.isfinite(
        numeric.to_numpy(float)
    ).all():
        raise SystemExit(
            "PSA diagnostics contain non-finite values"
        )
    if (
        pd.to_numeric(
            diagnostics["active"],
            errors="coerce",
        )
        .fillna(0)
        .sum()
        <= 0
    ):
        raise SystemExit(
            "No active propagation adapter rows found"
        )

    print(
        "PASS: PSA mechanism smoke"
    )
    print(
        "diagnostic rows:",
        len(diagnostics),
    )
    print(
        "mean residual ratio:",
        float(
            numeric[
                "residual_ratio"
            ].mean()
        ),
    )


if __name__ == "__main__":
    main()
