#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--on", required=True)
    parser.add_argument("--off", required=True)
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    on_path = Path(args.on)
    off_path = Path(args.off)
    for path in (on_path, off_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    on = pd.read_csv(on_path)
    off = pd.read_csv(off_path)
    if len(on) != len(off):
        print(f"FAIL: row count differs: cache_on={len(on)}, cache_off={len(off)}")
        sys.exit(1)

    round_candidates = ["current_round", "curr_round", "round"]
    round_col = next((c for c in round_candidates if c in on.columns and c in off.columns), None)
    if round_col is None:
        raise KeyError("No common round column found")
    if not np.array_equal(on[round_col].to_numpy(), off[round_col].to_numpy()):
        print("FAIL: round indices differ")
        sys.exit(1)

    preferred = [
        "current_val_accuracy", "current_test_accuracy",
        "current_val_macro_f1", "current_test_macro_f1",
        "current_worst_test_accuracy", "current_worst_test_macro_f1",
        "best_val_accuracy", "best_test_accuracy",
        "best_val_macro_f1", "best_test_macro_f1",
        "best_worst_test_accuracy", "best_worst_test_macro_f1",
    ]
    columns = [c for c in preferred if c in on.columns and c in off.columns]
    if not columns:
        columns = [
            c for c in on.columns.intersection(off.columns)
            if pd.api.types.is_numeric_dtype(on[c]) and c != round_col
        ]

    rows = []
    failed = False
    for col in columns:
        a = pd.to_numeric(on[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(off[col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        diff = float(np.max(np.abs(a[mask] - b[mask]))) if mask.any() else 0.0
        ok = diff <= args.tol
        failed |= not ok
        rows.append({"metric": col, "max_abs_diff": diff, "pass": ok})

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print(f"\nTolerance: {args.tol:g}")
    if failed:
        print("FAIL: cache-on and cache-off results are not numerically equivalent.")
        sys.exit(1)
    print("PASS: cache-on and cache-off results are numerically equivalent.")


if __name__ == "__main__":
    main()