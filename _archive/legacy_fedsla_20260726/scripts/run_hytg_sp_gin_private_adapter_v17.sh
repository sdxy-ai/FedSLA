#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-2}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-topo10_hytg_sp_gin_v17_private_adapter}"

SP_K="${SP_K:-7}"
SP_FEATURE_NORM="${SP_FEATURE_NORM:-graph_fro}"
SP_SIGNATURE_MODE="${SP_SIGNATURE_MODE:-log_delta}"
SP_MAX_BATCHES="${SP_MAX_BATCHES:-0}"

# Adapter defaults are embedded in model/client/server so the existing
# run_exp.py parser does not need to change for the first controlled test:
# rank=4, alpha_max=0.2, dropout=0.1, gate_tau=1.0.

FORCE="${FORCE:-1}" \
GPU="${GPU}" \
DATASET="${DATASET}" \
CLIENTS="${CLIENTS}" \
SEED="${SEED}" \
ROUNDS="${ROUNDS}" \
PREFIX="${PREFIX}" \
SP_K="${SP_K}" \
SP_FEATURE_NORM="${SP_FEATURE_NORM}" \
SP_SIGNATURE_MODE="${SP_SIGNATURE_MODE}" \
SP_MAX_BATCHES="${SP_MAX_BATCHES}" \
HYTG_SEQ_LENGTH=5 \
HYTG_SPLIT_START=5 \
HYTG_SPLIT_DISPERSION=0.35 \
HYTG_SPLIT_GAIN_MIN=0.10 \
HYTG_MIN_CLUSTER_SIZE=2 \
HYTG_MAX_CLUSTERS=1 \
bash scripts/run_hytg_sp_gin_v1.sh
