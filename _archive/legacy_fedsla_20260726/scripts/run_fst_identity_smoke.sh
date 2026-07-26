#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-3}"

COMMON_ENV=(
  GPU="${GPU}"
  DATASET="${DATASET}"
  CLIENTS="${CLIENTS}"
  SEED="${SEED}"
  ROUNDS="${ROUNDS}"
  FORCE=1

  ADAPTER_EPOCHS=0
  HYTG_MODE=cluster_only
  HYTG_UTILITY_ENABLED=0
  HYTG_MAX_CLUSTERS=1

  SPECTRAL_GATE_EVAL_SOURCE=calibration

  FST_MODE=off
  FST_PAIR_PROBE=0
  FST_DEBUG_SEND_ALL_PROFILES=0
)

echo "============================================================"
echo "Identity run A: original hytg_sp_gin"
echo "============================================================"

env \
  "${COMMON_ENV[@]}" \
  ALGORITHM=hytg_sp_gin \
  PREFIX=fst_identity_original \
  bash scripts/run_hytg_sp_gin_fst.sh

echo "============================================================"
echo "Identity run B: hytg_sp_gin_fst with FST disabled"
echo "============================================================"

env \
  "${COMMON_ENV[@]}" \
  ALGORITHM=hytg_sp_gin_fst \
  PREFIX=fst_identity_new \
  bash scripts/run_hytg_sp_gin_fst.sh

python - "${DATASET}" "${SEED}" "${ROUNDS}" <<'PY2'
from pathlib import Path
import sys

import numpy as np
import pandas as pd

dataset = sys.argv[1].lower()
seed = int(sys.argv[2])
rounds = int(sys.argv[3])

original_dir = Path(
    f"results/fst_identity_original_{dataset}_"
    f"hytg_sp_gin_{rounds}r_seed_{seed}"
)

new_dir = Path(
    f"results/fst_identity_new_{dataset}_"
    f"hytg_sp_gin_fst_off_{rounds}r_seed_{seed}"
)

def compare_csv(filename: str, tolerance: float = 1e-10):
    left_path = original_dir / filename
    right_path = new_dir / filename

    if not left_path.exists():
        raise SystemExit(f"Missing: {left_path}")

    if not right_path.exists():
        raise SystemExit(f"Missing: {right_path}")

    left = pd.read_csv(left_path)
    right = pd.read_csv(right_path)

    if len(left) != len(right):
        raise SystemExit(
            f"{filename}: row count differs: "
            f"{len(left)} versus {len(right)}"
        )

    common = [
        column
        for column in left.columns
        if (
            column in right.columns
            and pd.api.types.is_numeric_dtype(left[column])
            and pd.api.types.is_numeric_dtype(right[column])
        )
    ]

    failures = []

    for column in common:
        a = pd.to_numeric(
            left[column],
            errors="coerce",
        ).to_numpy(dtype=float)

        b = pd.to_numeric(
            right[column],
            errors="coerce",
        ).to_numpy(dtype=float)

        if not np.array_equal(np.isnan(a), np.isnan(b)):
            failures.append(
                (column, "NaN pattern differs")
            )
            continue

        delta = np.abs(
            np.nan_to_num(a) -
            np.nan_to_num(b)
        )

        maximum = (
            float(delta.max())
            if delta.size
            else 0.0
        )

        if maximum > tolerance:
            failures.append(
                (column, maximum)
            )

    if failures:
        raise SystemExit(
            f"IDENTITY FAIL in {filename}: "
            f"{failures[:20]}"
        )

    print(
        f"[IDENTITY PASS] {filename}: "
        f"{len(common)} numeric columns"
    )

compare_csv("metrics.csv")
compare_csv("client_metrics.csv")

print(
    "IDENTITY PASS: hytg_sp_gin and "
    "hytg_sp_gin_fst(off) are equivalent"
)
PY2
