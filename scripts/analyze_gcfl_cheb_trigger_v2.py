#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def unique_quantiles(values):
    array = np.asarray(values, dtype=float)
    result = []
    for q in [0.25, 0.50, 0.75]:
        value = float(np.quantile(array, q))
        if not any(abs(value - old) <= 1e-12 for old in result):
            result.append(value)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--from-round", type=int, default=21)
    args = parser.parse_args()

    source = args.result_dir / "gcfl_clusters.jsonl"
    if not source.is_file():
        raise SystemExit(f"Missing file: {source}")

    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        record = json.loads(line)
        round_index = int(record["round"])

        for item in record.get("cluster_diagnostics", []):
            rows.append(
                {
                    "round": round_index,
                    "cluster_size": int(item.get("cluster_size", 0)),
                    "mean_update_norm": float(
                        item.get("mean_update_norm", 0.0)
                    ),
                    "max_update_norm": float(
                        item.get("max_update_norm", 0.0)
                    ),
                    "ready": bool(item.get("ready", False)),
                    "mean_condition": bool(
                        item.get("mean_condition", False)
                    ),
                    "max_condition": bool(
                        item.get("max_condition", False)
                    ),
                    "trigger": bool(item.get("trigger", False)),
                    "eps1": float(item.get("eps1", 0.0)),
                    "eps2": float(item.get("eps2", 0.0)),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit(
            "No cluster_diagnostics found. "
            "Run with the diagnostic server first."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        args.output_dir / "gcfl_cheb_trigger_diagnostics.csv",
        index=False,
    )

    eligible = frame[frame["round"] >= args.from_round].copy()
    if eligible.empty:
        raise SystemExit("No rows in requested round range.")

    mean_values = eligible["mean_update_norm"].to_numpy(dtype=float)
    max_values = eligible["max_update_norm"].to_numpy(dtype=float)

    summary = {
        "from_round": int(args.from_round),
        "row_count": int(len(eligible)),
        "mean_update_norm": {
            "min": float(np.min(mean_values)),
            "q25": float(np.quantile(mean_values, 0.25)),
            "median": float(np.median(mean_values)),
            "q75": float(np.quantile(mean_values, 0.75)),
            "max": float(np.max(mean_values)),
        },
        "max_update_norm": {
            "min": float(np.min(max_values)),
            "q25": float(np.quantile(max_values, 0.25)),
            "median": float(np.median(max_values)),
            "q75": float(np.quantile(max_values, 0.75)),
            "max": float(np.max(max_values)),
        },
        "current_mean_condition_ratio": float(
            eligible["mean_condition"].mean()
        ),
        "current_max_condition_ratio": float(
            eligible["max_condition"].mean()
        ),
        "current_trigger_ratio": float(
            eligible["trigger"].mean()
        ),
        "suggested_eps1": unique_quantiles(mean_values),
        "suggested_eps2": unique_quantiles(max_values),
    }

    (
        args.output_dir / "gcfl_cheb_trigger_summary.json"
    ).write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("=" * 100)
    print("GCFL+-Cheb split-trigger diagnostics")
    print("=" * 100)
    print(
        eligible.to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}",
        )
    )
    print("\nSummary:")
    print(json.dumps(summary, indent=2, allow_nan=False))
    print("\nValidation-only grid candidates:")
    print(
        'EPS1_LIST="'
        + " ".join(
            f"{value:.8g}"
            for value in summary["suggested_eps1"]
        )
        + '"'
    )
    print(
        'EPS2_LIST="'
        + " ".join(
            f"{value:.8g}"
            for value in summary["suggested_eps2"]
        )
        + '"'
    )
    print(
        "\nChoose thresholds only by validation Macro-F1, "
        "never by test performance."
    )
    print(f"\nSaved: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
