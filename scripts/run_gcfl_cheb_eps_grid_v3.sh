#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-4}"
ROUNDS="${ROUNDS:-30}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

# Derived from the Cheb update-scale diagnostics.
EPS1_LIST="${EPS1_LIST:-0.18036059 0.18188231 0.18851288}"
EPS2_LIST="${EPS2_LIST:-0.62052083 0.65304178 0.66233093}"

BASE_PREFIX="${BASE_PREFIX:-topo10_gcflcheb_epsgrid}"

sanitize_float() {
  local value="$1"
  value="${value//./p}"
  value="${value//-/m}"
  echo "${value}"
}

echo "============================================================"
echo "GCFL+-Cheb validation-only epsilon grid"
echo "dataset=${DATASET} clients=${CLIENTS} seed=${SEED}"
echo "rounds=${ROUNDS}"
echo "eps1: ${EPS1_LIST}"
echo "eps2: ${EPS2_LIST}"
echo "============================================================"

for eps1 in ${EPS1_LIST}; do
  for eps2 in ${EPS2_LIST}; do
    eps1_tag="$(sanitize_float "${eps1}")"
    eps2_tag="$(sanitize_float "${eps2}")"
    prefix="${BASE_PREFIX}_e1${eps1_tag}_e2${eps2_tag}"

    echo
    echo "------------------------------------------------------------"
    echo "[RUN] eps1=${eps1} eps2=${eps2}"
    echo "prefix=${prefix}"
    echo "------------------------------------------------------------"

    FORCE="${FORCE}" \
    GPU="${GPU}" \
    DATASET="${DATASET}" \
    CLIENTS="${CLIENTS}" \
    SEED="${SEED}" \
    ROUNDS="${ROUNDS}" \
    PREFIX="${prefix}" \
    GCFL_EPS1="${eps1}" \
    GCFL_EPS2="${eps2}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    bash scripts/run_gcfl_plus_cheb_fair_v1.sh
  done
done

echo
echo "[DONE] GCFL+-Cheb epsilon grid completed."
