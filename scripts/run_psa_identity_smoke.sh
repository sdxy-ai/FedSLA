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
PREFIX=psa_identity_parent ALGORITHM=hytg_sp_gin \
ARM=parent PSA_MODE=off \
bash scripts/run_hytg_sp_gin_psa.sh

GPU="${GPU}" DATASET="${DATASET}" CLIENTS="${CLIENTS}" \
SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
PREFIX=psa_identity_child ALGORITHM=hytg_sp_gin_psa \
ARM=off PSA_MODE=off \
bash scripts/run_hytg_sp_gin_psa.sh

python - \
  "results/psa_identity_parent_$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')_hytg_sp_gin_parent_${ROUNDS}r_seed_${SEED}" \
  "results/psa_identity_child_$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')_hytg_sp_gin_psa_off_${ROUNDS}r_seed_${SEED}" <<'PY'
import sys
from pathlib import Path
import numpy as np
import pandas as pd

left, right = map(Path, sys.argv[1:3])
for name in ("metrics.csv", "client_metrics.csv"):
    a = pd.read_csv(left / name)
    b = pd.read_csv(right / name)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        raise SystemExit(f"IDENTITY FAIL schema: {name}")
    for column in a.columns:
        av = pd.to_numeric(a[column], errors="coerce")
        bv = pd.to_numeric(b[column], errors="coerce")
        mask = av.notna() & bv.notna()
        if mask.any() and not np.allclose(
            av[mask], bv[mask], rtol=0.0, atol=1e-10
        ):
            raise SystemExit(f"IDENTITY FAIL: {name}:{column}")
    print(f"[IDENTITY PASS] {name}")
print("IDENTITY PASS: parent and PSA-off are equivalent")
PY
