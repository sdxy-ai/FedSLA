#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-3}"
FORCE="${FORCE:-1}"

GPU="${GPU}" \
DATASET="${DATASET}" \
CLIENTS="${CLIENTS}" \
SEED="${SEED}" \
ROUNDS="${ROUNDS}" \
FORCE="${FORCE}" \
PREFIX=psa_mechanism_smoke \
ALGORITHM=hytg_sp_gin_psa \
ARM=layer1 \
PSA_MODE=on \
PSA_PLACEMENT=layer1 \
PSA_ADAPTER_KIND=spectral \
PSA_ORDER=5 \
PSA_RANK=2 \
PSA_MAX_RESIDUAL_RATIO=0.25 \
PSA_DIAGNOSTICS=1 \
PSA_DIAGNOSTIC_START=1 \
PSA_DIAGNOSTIC_EVERY=1 \
PSA_DIAGNOSTIC_MAX_BATCHES=1 \
SPECTRAL_GAMMA_MAX=0.2 \
bash scripts/run_hytg_sp_gin_psa.sh

RESULT_DIR="results/psa_mechanism_smoke_$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')_hytg_sp_gin_psa_layer1_${ROUNDS}r_seed_${SEED}"

python scripts/check_psa_smoke.py "${RESULT_DIR}"
