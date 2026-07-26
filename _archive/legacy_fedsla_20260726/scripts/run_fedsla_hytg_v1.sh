#!/usr/bin/env bash
set -Eeuo pipefail

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-4}"
ROUNDS="${ROUNDS:-3}"
PREFIX="${PREFIX:-smoke_hytgv1}"
FORCE="${FORCE:-0}"

RESULT_ROOT="${RESULT_ROOT:-./results}"
SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
SPLIT_FILE="${SPLIT_FILE:-${SPLIT_DIR}/topo_${DATASET}${CLIENTS}_seed${SEED}.json}"

GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-1}"
GRAPH_DATA_ON_CPU="${GRAPH_DATA_ON_CPU:-1}"

CHEB_K="${CHEB_K:-7}"
ADAPTER_RANK="${ADAPTER_RANK:-1}"
ADAPTER_ALPHA="${ADAPTER_ALPHA:-1.0}"
ADAPTER_EPOCHS="${ADAPTER_EPOCHS:-1}"
ADAPTER_REG="${ADAPTER_REG:-0.0001}"
ADAPTER_WARMUP="${ADAPTER_WARMUP:-5}"
ADAPTER_CANDIDATES="${ADAPTER_CANDIDATES:-0,0.25,0.5,1.0}"

HYTG_SEQ_LENGTH="${HYTG_SEQ_LENGTH:-5}"
HYTG_SPLIT_START="${HYTG_SPLIT_START:-5}"
HYTG_SPLIT_DISPERSION="${HYTG_SPLIT_DISPERSION:-0.35}"
HYTG_MIN_CLUSTER_SIZE="${HYTG_MIN_CLUSTER_SIZE:-2}"
HYTG_MAX_CLUSTERS="${HYTG_MAX_CLUSTERS:-2}"
HYTG_STANDARDIZE="${HYTG_STANDARDIZE:-0}"
HYTG_SIGNATURE_LAYER="${HYTG_SIGNATURE_LAYER:-conv2}"

HYTG_UTILITY_ENABLED="${HYTG_UTILITY_ENABLED:-1}"
HYTG_UTILITY_METRIC="${HYTG_UTILITY_METRIC:-macro_f1}"
HYTG_UTILITY_CANDIDATES="${HYTG_UTILITY_CANDIDATES:-0,0.25,0.5,0.75,1}"
HYTG_UTILITY_MARGIN="${HYTG_UTILITY_MARGIN:-0.0}"
HYTG_UTILITY_LOSS_MARGIN="${HYTG_UTILITY_LOSS_MARGIN:-0.0001}"

GCFL_EPS1="${GCFL_EPS1:-0.05}"
GCFL_EPS2="${GCFL_EPS2:-0.1}"
GCFL_SEQ_LENGTH="${GCFL_SEQ_LENGTH:-5}"
GCFL_STANDARDIZE="${GCFL_STANDARDIZE:-0}"

METHODS="${METHODS:-gcfl_plus hytg_cluster hytg_full}"

DATASET_LOWER="$(
  printf '%s' "${DATASET}" |
  tr '[:upper:]' '[:lower:]'
)"

if [[ ! -f "${SPLIT_FILE}" ]]; then
  echo "[FATAL] Missing canonical split: ${SPLIT_FILE}" >&2
  exit 1
fi

if [[ "${ADAPTER_RANK}" -lt 1 ]]; then
  echo "[FATAL] ADAPTER_RANK must be >= 1; use adapter_alpha=0 for no-adapter ablations." >&2
  exit 1
fi

is_complete() {
  local result_dir="$1"
  local metrics="${result_dir}/metrics.csv"
  local client_metrics="${result_dir}/client_metrics.csv"

  "${PYTHON_BIN}" - \
    "${metrics}" \
    "${client_metrics}" \
    "${ROUNDS}" \
    "${CLIENTS}" <<'PY'
import sys
from pathlib import Path

import pandas as pd

metrics_path = Path(sys.argv[1])
clients_path = Path(sys.argv[2])
rounds = int(sys.argv[3])
clients = int(sys.argv[4])

if not metrics_path.is_file() or not clients_path.is_file():
    raise SystemExit(1)

metrics = pd.read_csv(metrics_path)
client_metrics = pd.read_csv(clients_path)

round_col = next(
    (
        name
        for name in [
            "current_round",
            "curr_round",
            "round",
        ]
        if name in metrics.columns
    ),
    None,
)
client_round = next(
    (
        name
        for name in [
            "current_round",
            "curr_round",
            "round",
        ]
        if name in client_metrics.columns
    ),
    None,
)
client_id = next(
    (
        name
        for name in [
            "client_id",
            "client",
            "client_idx",
            "cid",
        ]
        if name in client_metrics.columns
    ),
    None,
)

if round_col is None or client_round is None or client_id is None:
    raise SystemExit(1)

if metrics[round_col].nunique() != rounds:
    raise SystemExit(1)
if client_metrics[client_round].nunique() != rounds:
    raise SystemExit(1)
if len(client_metrics) != rounds * clients:
    raise SystemExit(1)

raise SystemExit(0)
PY
}

run_method() {
  local method="$1"
  local exp="${PREFIX}_${DATASET_LOWER}_${method}_${ROUNDS}r"
  local result_dir="${RESULT_ROOT}/${exp}_seed_${SEED}"
  local log="${PREFIX}_${method}_${ROUNDS}r_seed${SEED}.log"

  if [[ "${FORCE}" == "1" && -d "${result_dir}" ]]; then
    rm -rf "${result_dir}"
  elif [[ "${FORCE}" != "1" ]] && is_complete "${result_dir}"; then
    echo "[SKIP] Complete: ${result_dir}"
    return
  elif [[ "${FORCE}" != "1" && -d "${result_dir}" ]]; then
    echo "[FATAL] Incomplete result exists: ${result_dir}" >&2
    echo "Set FORCE=1 to replace it." >&2
    exit 2
  fi

  local method_args=()
  local local_global_epochs="${GLOBAL_EPOCHS}"

  case "${method}" in
    gcfl_plus)
      method_args=(
        --algorithm gcfl_plus
        --model gin
        --gcfl_eps1 "${GCFL_EPS1}"
        --gcfl_eps2 "${GCFL_EPS2}"
        --gcfl_seq_length "${GCFL_SEQ_LENGTH}"
        --gcfl_standardize "${GCFL_STANDARDIZE}"
        --adapter_epochs 0
        --adapter_alpha 0
        --rank 1
        --safe_adapter 0
      )
      ;;

    hytg_cluster)
      method_args=(
        --algorithm fedsla_hytg
        --model fedsla_cheb
        --hytg_mode cluster_only
        --cheb_k "${CHEB_K}"
        --rank 1
        --adapter_alpha 0
        --adapter_epochs 0
        --safe_adapter 0
        --spectral_update_agg 0
      )
      ;;

    hytg_full)
      local_global_epochs="$((GLOBAL_EPOCHS - ADAPTER_EPOCHS))"
      if [[ "${local_global_epochs}" -lt 1 ]]; then
        echo "[FATAL] GLOBAL_EPOCHS must exceed ADAPTER_EPOCHS" >&2
        exit 2
      fi
      method_args=(
        --algorithm fedsla_hytg
        --model fedsla_cheb
        --hytg_mode cluster_adapter
        --cheb_k "${CHEB_K}"
        --rank "${ADAPTER_RANK}"
        --adapter_alpha "${ADAPTER_ALPHA}"
        --adapter_reg "${ADAPTER_REG}"
        --adapter_epochs "${ADAPTER_EPOCHS}"
        --safe_adapter 1
        --adapter_scale_candidates "${ADAPTER_CANDIDATES}"
        --adapter_warmup_rounds "${ADAPTER_WARMUP}"
        --adapter_gate_metric macro_f1
        --spectral_update_agg 0
      )
      ;;

    *)
      echo "[FATAL] Unsupported method: ${method}" >&2
      exit 2
      ;;
  esac

  echo
  echo "================================================================"
  echo "Experiment      : ${exp}_seed_${SEED}"
  echo "Method          : ${method}"
  echo "Dataset/clients : ${DATASET}/${CLIENTS}"
  echo "Rounds/seed     : ${ROUNDS}/${SEED}"
  echo "Split           : ${SPLIT_FILE}"
  echo "Output          : ${result_dir}"
  echo "================================================================"

  "${PYTHON_BIN}" run_exp.py \
    --exp "${exp}" \
    --seed "${SEED}" \
    --split_file "${SPLIT_FILE}" \
    --result_root "${RESULT_ROOT}" \
    --use_cuda "${USE_CUDA}" \
    --gpuid "${GPU}" \
    --scenario graph_fl \
    --task graph_cls \
    --dataset "${DATASET}" \
    --simulation graph_fl_topology_skew \
    --clients "${CLIENTS}" \
    --split 0.6-0.2-0.2 \
    --train_val_test 0.6-0.2-0.2 \
    --rounds "${ROUNDS}" \
    --client_frac 1.0 \
    --global_epochs "${local_global_epochs}" \
    --batch_size "${BATCH_SIZE}" \
    --hid_dim "${HID_DIM}" \
    --num_layers "${NUM_LAYERS}" \
    --dropout "${DROPOUT}" \
    --local_lr "${LOCAL_LR}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --agg_weight sample \
    --graph_data_on_cpu "${GRAPH_DATA_ON_CPU}" \
    --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
    --hytg_seq_length "${HYTG_SEQ_LENGTH}" \
    --hytg_split_start "${HYTG_SPLIT_START}" \
    --hytg_split_dispersion "${HYTG_SPLIT_DISPERSION}" \
    --hytg_min_cluster_size "${HYTG_MIN_CLUSTER_SIZE}" \
    --hytg_max_clusters "${HYTG_MAX_CLUSTERS}" \
    --hytg_standardize "${HYTG_STANDARDIZE}" \
    --hytg_signature_layer "${HYTG_SIGNATURE_LAYER}" \
    --hytg_common_init 1 \
    --hytg_utility_enabled "${HYTG_UTILITY_ENABLED}" \
    --hytg_utility_metric "${HYTG_UTILITY_METRIC}" \
    --hytg_utility_candidates "${HYTG_UTILITY_CANDIDATES}" \
    --hytg_utility_margin "${HYTG_UTILITY_MARGIN}" \
    --hytg_utility_loss_margin "${HYTG_UTILITY_LOSS_MARGIN}" \
    "${method_args[@]}" \
    2>&1 | tee "${log}"

  if ! is_complete "${result_dir}"; then
    echo "[FATAL] Incomplete output: ${result_dir}" >&2
    exit 3
  fi

  if grep -RniE \
    'nan|inf|traceback|runtimeerror|valueerror' \
    "${result_dir}" >/dev/null 2>&1; then
    echo "[FATAL] Error token found under ${result_dir}" >&2
    grep -RniE \
      'nan|inf|traceback|runtimeerror|valueerror' \
      "${result_dir}" || true
    exit 4
  fi

  echo "[OK] ${method}: ${result_dir}"
}

for method in ${METHODS}; do
  run_method "${method}"
done

echo
echo "[DONE] FedSLA-HyTG-v1 experiments completed."