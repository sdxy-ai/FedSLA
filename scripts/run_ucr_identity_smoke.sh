#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-3}"

COMMON=(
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
  UCR_MODE=off
)

env "${COMMON[@]}" \
  ALGORITHM=hytg_sp_gin \
  PREFIX=ucr_identity_original \
  bash scripts/run_hytg_sp_gin_ucr.sh

env "${COMMON[@]}" \
  ALGORITHM=hytg_sp_gin_ucr \
  UCR_TAG=off \
  PREFIX=ucr_identity_new \
  bash scripts/run_hytg_sp_gin_ucr.sh

python - "${DATASET}" "${SEED}" "${ROUNDS}" <<'PY'
from pathlib import Path
import sys
import numpy as np
import pandas as pd

dataset = sys.argv[1].lower()
seed = int(sys.argv[2])
rounds = int(sys.argv[3])
left_dir = Path(
    f"results/ucr_identity_original_{dataset}_hytg_sp_gin_"
    f"{rounds}r_seed_{seed}"
)
right_dir = Path(
    f"results/ucr_identity_new_{dataset}_hytg_sp_gin_ucr_off_"
    f"{rounds}r_seed_{seed}"
)

def compare(name: str, tolerance: float = 1e-10):
    left = pd.read_csv(left_dir / name)
    right = pd.read_csv(right_dir / name)
    if len(left) != len(right):
        raise SystemExit(f"{name}: row count differs")
    failures = []
    for column in left.columns:
        if column not in right.columns:
            continue
        if not pd.api.types.is_numeric_dtype(left[column]):
            continue
        if not pd.api.types.is_numeric_dtype(right[column]):
            continue
        a = pd.to_numeric(left[column], errors="coerce").to_numpy(float)
        b = pd.to_numeric(right[column], errors="coerce").to_numpy(float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            failures.append((column, "nan-mask"))
            continue
        maximum = float(
            np.abs(np.nan_to_num(a) - np.nan_to_num(b)).max()
        ) if a.size else 0.0
        if maximum > tolerance:
            failures.append((column, maximum))
    if failures:
        raise SystemExit(f"IDENTITY FAIL {name}: {failures[:20]}")
    print(f"[IDENTITY PASS] {name}")

compare("metrics.csv")
compare("client_metrics.csv")
print("IDENTITY PASS: parent and UCR-off are equivalent")
PY
