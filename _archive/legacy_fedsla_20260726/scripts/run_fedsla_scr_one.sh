#!/usr/bin/env bash
set -euo pipefail
GPU="${GPU:-0}"; USE_CUDA="${USE_CUDA:-1}"; SCENARIO="${SCENARIO:-mix6}"; SEED="${SEED:-0}"; ROUNDS="${ROUNDS:-2}"
SCR_MIX="${SCR_MIX:-0.5}"; SPECTRAL_TEMP="${SPECTRAL_TEMP:-0.05}"; SPECTRAL_TOPK="${SPECTRAL_TOPK:-3}"
GATE_ENABLED="${GATE_ENABLED:-1}"; PREFIX="${PREFIX:-fedsla_scr_v1}"; FORCE="${FORCE:-0}"; PYTHON_BIN="${PYTHON_BIN:-$(which python)}"
tag(){ "${PYTHON_BIN}" - "$1" <<'PYTAG'
import sys
print(f"{float(sys.argv[1]):.12g}".replace('-','m').replace('.','p'))
PYTAG
}
MIX_TAG="$(tag "${SCR_MIX}")"; TEMP_TAG="$(tag "${SPECTRAL_TEMP}")"
EXP="${PREFIX}_${SCENARIO}_mix${MIX_TAG}_temp${TEMP_TAG}_topk${SPECTRAL_TOPK}_gate${GATE_ENABLED}_${ROUNDS}r_seed_${SEED}"
OUT="./results/${EXP}"
if [[ -d "${OUT}" ]]; then
  if [[ "${FORCE}" == "1" ]]; then rm -rf "${OUT}"; elif [[ -f "${OUT}/run_complete.json" ]]; then echo "[SKIP] ${OUT}"; exit 0; else echo "[FATAL] incomplete ${OUT}" >&2; exit 3; fi
fi
export CUDA_VISIBLE_DEVICES="${GPU}" PYTHONHASHSEED="${SEED}" CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
"${PYTHON_BIN}" scripts/run_fedsla_scr.py --exp-name "${EXP}" --scenario "${SCENARIO}" --seed "${SEED}" --rounds "${ROUNDS}" --use-cuda "${USE_CUDA}" --gpu 0 --force 0 \
 --hidden-dim 64 --num-layers 2 --order-count 5 --dropout .5 --local-epochs 5 --local-lr .01 --weight-decay .0005 \
 --adapter-rank 1 --adapter-epochs 2 --adapter-lr .01 --adapter-weight-decay .0001 --adapter-train-gamma 1 --adapter-gamma 1 \
 --spectral-degree "${SPECTRAL_DEGREE:-16}" --spectral-bands "${SPECTRAL_BANDS:-8}" --spectral-probes "${SPECTRAL_PROBES:-8}" \
 --spectral-seed "${SPECTRAL_SEED:-20260726}" --spectral-temperature "${SPECTRAL_TEMP}" --spectral-topk "${SPECTRAL_TOPK}" --scr-mix "${SCR_MIX}" \
 --gate-enabled "${GATE_ENABLED}" --gate-warmup "${GATE_WARMUP:-5}" --gate-delta "${GATE_DELTA:-.05}" --gate-min-gain "${GATE_MIN_GAIN:-0}" \
 --gate-bootstrap-samples "${GATE_BOOTSTRAP_SAMPLES:-1000}" --gate-loss-clip "${GATE_LOSS_CLIP:-2}" --gate-f1-tolerance "${GATE_F1_TOLERANCE:-0}"
