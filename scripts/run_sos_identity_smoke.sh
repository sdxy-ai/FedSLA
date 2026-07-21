#!/usr/bin/env bash
set -Eeuo pipefail
GPU="${GPU:-0}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-3}"
FORCE="${FORCE:-1}"
DATASETS_CSV="${DATASETS_CSV:-MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1}"
CLIENTS="${CLIENTS:-7}"

GPU="${GPU}" SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
DATASETS_CSV="${DATASETS_CSV}" CLIENTS="${CLIENTS}" \
PREFIX=sos_identity_parent ALGORITHM=hytg_sp_gin ARM=parent \
SOS_MODE=off SPECTRAL_GAMMA_MAX=0.2 \
bash scripts/run_hytg_sp_gin_sos_crossdomain.sh

GPU="${GPU}" SEED="${SEED}" ROUNDS="${ROUNDS}" FORCE="${FORCE}" \
DATASETS_CSV="${DATASETS_CSV}" CLIENTS="${CLIENTS}" \
PREFIX=sos_identity_child ALGORITHM=hytg_sp_gin_sos ARM=off \
SOS_MODE=off SPECTRAL_GAMMA_MAX=0.2 \
bash scripts/run_hytg_sp_gin_sos_crossdomain.sh

python - \
  "results/sos_identity_parent_hytg_sp_gin_parent_${ROUNDS}r_seed_${SEED}" \
  "results/sos_identity_child_hytg_sp_gin_sos_off_${ROUNDS}r_seed_${SEED}" <<'PY'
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
        if mask.any() and not np.allclose(av[mask], bv[mask], rtol=0.0, atol=1e-10):
            raise SystemExit(f"IDENTITY FAIL: {name}:{column}")
    print(f"[IDENTITY PASS] {name}")
print("IDENTITY PASS: hytg_sp_gin and SOS-off are equivalent")
PY
