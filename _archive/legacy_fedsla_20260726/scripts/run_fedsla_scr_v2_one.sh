#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
SCENARIO="${SCENARIO:-mix6}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-3}"
SCR_MIX="${SCR_MIX:-0.5}"
SPECTRAL_TEMP="${SPECTRAL_TEMP:-0.02}"
SPECTRAL_TOPK="${SPECTRAL_TOPK:-3}"
TASK_POWER="${TASK_POWER:-1}"
TASK_EMA="${TASK_EMA:-0.8}"
TASK_TEMP_SCALE="${TASK_TEMP_SCALE:-1}"
GATE_ENABLED="${GATE_ENABLED:-1}"
PREFIX="${PREFIX:-fedsla_scr_v2}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

make_tag() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import sys
print(
    f"{float(sys.argv[1]):.12g}"
    .replace("-", "m")
    .replace(".", "p")
)
PY
}

MIX_TAG="$(make_tag "${SCR_MIX}")"
STRUCT_TEMP_TAG="$(make_tag "${SPECTRAL_TEMP}")"
TASK_POWER_TAG="$(make_tag "${TASK_POWER}")"
TASK_EMA_TAG="$(make_tag "${TASK_EMA}")"

EXP="${PREFIX}_${SCENARIO}_mix${MIX_TAG}_stemp${STRUCT_TEMP_TAG}_topk${SPECTRAL_TOPK}_tpower${TASK_POWER_TAG}_tema${TASK_EMA_TAG}_gate${GATE_ENABLED}_${ROUNDS}r_seed_${SEED}"
OUT="./results/${EXP}"

if [[ -d "${OUT}" ]]; then
  if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${OUT}"
  elif [[ -f "${OUT}/run_complete.json" ]]; then
    echo "[SKIP] ${OUT}"
    exit 0
  else
    echo "[FATAL] incomplete output exists: ${OUT}" >&2
    exit 3
  fi
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

"${PYTHON_BIN}" scripts/run_fedsla_scr_v2.py \
  --exp-name "${EXP}" \
  --result-root ./results \
  --data-root ./data/fedsla_xn \
  --scenario "${SCENARIO}" \
  --seed "${SEED}" \
  --rounds "${ROUNDS}" \
  --use-cuda "${USE_CUDA}" \
  --gpu 0 \
  --force 0 \
  --hidden-dim 64 \
  --num-layers 2 \
  --order-count 5 \
  --dropout 0.5 \
  --local-epochs 5 \
  --local-lr 0.01 \
  --weight-decay 0.0005 \
  --adapter-rank 1 \
  --adapter-epochs 2 \
  --adapter-lr 0.01 \
  --adapter-weight-decay 0.0001 \
  --adapter-train-gamma 1 \
  --adapter-gamma 1 \
  --spectral-degree "${SPECTRAL_DEGREE:-16}" \
  --spectral-bands "${SPECTRAL_BANDS:-8}" \
  --spectral-probes "${SPECTRAL_PROBES:-8}" \
  --spectral-seed "${SPECTRAL_SEED:-20260726}" \
  --spectral-temperature "${SPECTRAL_TEMP}" \
  --spectral-topk "${SPECTRAL_TOPK}" \
  --scr-mix "${SCR_MIX}" \
  --task-power "${TASK_POWER}" \
  --task-ema "${TASK_EMA}" \
  --task-temperature-scale "${TASK_TEMP_SCALE}" \
  --task-temperature-minimum "${TASK_TEMP_MINIMUM:-0.0001}" \
  --task-jsd-activation-threshold "${TASK_JSD_THRESHOLD:-0.000001}" \
  --gate-enabled "${GATE_ENABLED}" \
  --gate-warmup "${GATE_WARMUP:-5}" \
  --gate-delta "${GATE_DELTA:-0.05}" \
  --gate-min-gain "${GATE_MIN_GAIN:-0}" \
  --gate-bootstrap-samples "${GATE_BOOTSTRAP_SAMPLES:-1000}" \
  --gate-loss-clip "${GATE_LOSS_CLIP:-2}" \
  --gate-f1-tolerance "${GATE_F1_TOLERANCE:-0}"
