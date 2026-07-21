#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-3}"
FORCE="${FORCE:-1}"

GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
PREFIX=gsp_identity_parent ALGORITHM=hytg_sp_gin \
GSP_MODE=off GSP_TAG=parent \
bash scripts/run_hytg_sp_gin_gsp.sh

GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
PREFIX=gsp_identity_child ALGORITHM=hytg_sp_gin_gsp \
GSP_MODE=off GSP_TAG=off \
bash scripts/run_hytg_sp_gin_gsp.sh

DATASET_LOWER="$(printf '%s' "${DATASET}" | tr '[:upper:]' '[:lower:]')"
LEFT="results/gsp_identity_parent_${DATASET_LOWER}_hytg_sp_gin_parent_${ROUNDS}r_seed_${SEED}"
RIGHT="results/gsp_identity_child_${DATASET_LOWER}_hytg_sp_gin_gsp_off_${ROUNDS}r_seed_${SEED}"

python - "${LEFT}" "${RIGHT}" <<'PY'
import sys
from pathlib import Path

import numpy as np
import pandas as pd

left = Path(sys.argv[1])
right = Path(sys.argv[2])

for name in ("metrics.csv", "client_metrics.csv"):
    a = pd.read_csv(left / name)
    b = pd.read_csv(right / name)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        raise SystemExit(f"IDENTITY FAIL schema: {name}")
    for column in a.columns:
        av = pd.to_numeric(a[column], errors="coerce")
        bv = pd.to_numeric(b[column], errors="coerce")
        mask = av.notna() & bv.notna()
        if mask.any() and not np.allclose(
            av[mask],
            bv[mask],
            rtol=0.0,
            atol=1e-10,
        ):
            maximum = float(np.max(np.abs(av[mask] - bv[mask])))
            raise SystemExit(
                f"IDENTITY FAIL values: {name}:{column} max={maximum}"
            )
    print(f"[IDENTITY PASS] {name}")

print(
    "IDENTITY PASS: hytg_sp_gin and "
    "hytg_sp_gin_gsp(off) are equivalent"
)
PY
