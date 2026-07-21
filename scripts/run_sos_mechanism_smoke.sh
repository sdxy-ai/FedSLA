#!/usr/bin/env bash
set -Eeuo pipefail
GPU="${GPU:-0}"
FORCE="${FORCE:-1}"
GPU="${GPU}" SEED=0 ROUNDS=3 FORCE="${FORCE}" \
DATASETS_CSV="MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1" CLIENTS=7 \
PREFIX=sos_mechanism ALGORITHM=hytg_sp_gin_sos ARM=audit \
SOS_MODE=audit SOS_POLICY=full SOS_AUDIT_START_ROUND=1 SOS_AUDIT_EVERY=1 \
SOS_CROSSFIT=1 SOS_MASK_PENALTY=0.0001 SPECTRAL_GAMMA_MAX=0.2 \
bash scripts/run_hytg_sp_gin_sos_crossdomain.sh

RESULT=results/sos_mechanism_hytg_sp_gin_sos_audit_3r_seed_0
for file in sos_mask_candidates.csv sos_mask_crossfit.csv sos_mask_selection.csv; do
  [[ -s "${RESULT}/${file}" ]] || { echo "[FATAL] Missing ${RESULT}/${file}"; exit 3; }
done
python - "${RESULT}" <<'PY'
import sys
from pathlib import Path
import pandas as pd
root = Path(sys.argv[1])
cross = pd.read_csv(root / "sos_mask_crossfit.csv")
sel = pd.read_csv(root / "sos_mask_selection.csv")
assert len(cross) > 0 and len(sel) > 0
assert cross["selected_mask_id"].between(0, 15).all()
print("PASS: SOS mechanism smoke")
print("crossfit rows:", len(cross))
print("selection rows:", len(sel))
PY
