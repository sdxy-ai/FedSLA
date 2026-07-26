#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SCENARIO="${SCENARIO:-mix6}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-2}"
GRAPH_ALPHA="${GRAPH_ALPHA:-0}"
GRAPH_LAMBDA="${GRAPH_LAMBDA:-0}"
SIMILARITY_SOURCE="${SIMILARITY_SOURCE:-delta_initial}"
ADAPTER_ENABLED="${ADAPTER_ENABLED:-1}"
ADAPTER_RANK="${ADAPTER_RANK:-1}"
ADAPTER_GAMMA="${ADAPTER_GAMMA:-1}"
PREFIX="${PREFIX:-fedsla_xn_graph_v1}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

tag() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import sys
print(f"{float(sys.argv[1]):.12g}".replace("-", "m").replace(".", "p"))
PY
}

ALPHA_TAG="$(tag "${GRAPH_ALPHA}")"
LAMBDA_TAG="$(tag "${GRAPH_LAMBDA}")"
GAMMA_TAG="$(tag "${ADAPTER_GAMMA}")"
EXP="${PREFIX}_${SCENARIO}_alpha${ALPHA_TAG}_lambda${LAMBDA_TAG}_rank${ADAPTER_RANK}_gamma${GAMMA_TAG}_${ROUNDS}r_seed_${SEED}"
OUT="./results/${EXP}"

if [[ -d "${OUT}" ]]; then
  if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${OUT}"
  elif [[ -f "${OUT}/metrics.csv" && -f "${OUT}/client_metrics.csv" && -f "${OUT}/collaboration_graph.csv" && -f "${OUT}/run_complete.json" ]]; then
    echo "[SKIP] complete ${OUT}"
    exit 0
  else
    echo "[FATAL] incomplete output exists: ${OUT}" >&2
    exit 3
  fi
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

"${PYTHON_BIN}" scripts/run_fedsla_xn_graph.py \
  --exp-name "${EXP}" \
  --result-root ./results \
  --data-root ./data/fedsla_xn \
  --scenario "${SCENARIO}" \
  --seed "${SEED}" \
  --rounds "${ROUNDS}" \
  --use-cuda 1 \
  --gpu 0 \
  --force 0 \
  --hidden-dim "${HIDDEN_DIM:-64}" \
  --num-layers "${NUM_LAYERS:-2}" \
  --order-count "${ORDER_COUNT:-5}" \
  --dropout "${DROPOUT:-0.5}" \
  --local-epochs "${LOCAL_EPOCHS:-5}" \
  --local-lr "${LOCAL_LR:-0.01}" \
  --weight-decay "${WEIGHT_DECAY:-0.0005}" \
  --adapter-enabled "${ADAPTER_ENABLED}" \
  --adapter-rank "${ADAPTER_RANK}" \
  --adapter-epochs "${ADAPTER_EPOCHS:-2}" \
  --adapter-lr "${ADAPTER_LR:-0.01}" \
  --adapter-weight-decay "${ADAPTER_WEIGHT_DECAY:-0.0001}" \
  --adapter-train-gamma "${ADAPTER_TRAIN_GAMMA:-1.0}" \
  --adapter-gamma "${ADAPTER_GAMMA}" \
  --graph-alpha "${GRAPH_ALPHA}" \
  --graph-lambda "${GRAPH_LAMBDA}" \
  --similarity-source "${SIMILARITY_SOURCE}" \
  --train-ratio "${TRAIN_RATIO:-0.30}" \
  --calibration-ratio "${CALIBRATION_RATIO:-0.10}" \
  --val-ratio "${VAL_RATIO:-0.20}" \
  --test-ratio "${TEST_RATIO:-0.40}" \
  --hetero-threshold "${HETERO_THRESHOLD:-0.50}"
