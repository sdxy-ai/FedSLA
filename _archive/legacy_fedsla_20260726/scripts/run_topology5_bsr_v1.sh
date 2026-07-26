#!/usr/bin/env bash
set -uo pipefail

# FedSLA-BSR-v1: 5-client topology-skew runner

GPU="${GPU:-0}"
USE_CUDA="${USE_CUDA:-1}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-5}"
SEEDS="${SEEDS:-0 1}"
ROUNDS="${ROUNDS:-30}"
CONFIGS="${CONFIGS:-global single bsr_full}"

SPLIT_DIR="${SPLIT_DIR:-./results/canonical_splits}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-0}"
FORCE="${FORCE:-0}"

HID_DIM="${HID_DIM:-64}"
NUM_LAYERS="${NUM_LAYERS:-2}"
DROPOUT="${DROPOUT:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LOCAL_LR="${LOCAL_LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-5}"

CHEB_K="${CHEB_K:-7}"
RANK="${RANK:-1}"
ADAPTER_ALPHA="${ADAPTER_ALPHA:-0}"
ADAPTER_EPOCHS="${ADAPTER_EPOCHS:-0}"

SUPA_BETA="${SUPA_BETA:-0.1}"
SUPA_TAU="${SUPA_TAU:-0.5}"
SUPA_CENTER_FINGERPRINT="${SUPA_CENTER_FINGERPRINT:-1}"
SUPA_ADAPTIVE_BETA="${SUPA_ADAPTIVE_BETA:-1}"
SUPA_MIN_BETA="${SUPA_MIN_BETA:-0}"
SUPA_MASK_SELF="${SUPA_MASK_SELF:-0}"

BSR_GRID_SIZE="${BSR_GRID_SIZE:-21}"
BSR_BAND_EDGES="${BSR_BAND_EDGES:-0,0.6666667,1.3333333,2}"
BSR_DIRECTION_WEIGHT="${BSR_DIRECTION_WEIGHT:-0.5}"
BSR_ENERGY_TAU="${BSR_ENERGY_TAU:-0.25}"
BSR_RIDGE="${BSR_RIDGE:-0.001}"

DATASET_LOWER="$(printf '%s' "${DATASET}" | tr '[:upper:]' '[:lower:]')"
RUN_TAG="topo${CLIENTS}_bsrv1_${DATASET_LOWER}"
LOG_DIR="logs/${RUN_TAG}_${ROUNDS}r_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOG_DIR}"

run_one () {
  local CONFIG="$1"
  local SEED="$2"
  local SPLIT_FILE="$3"
  shift 3

  local EXP="${RUN_TAG}_${CONFIG}_${ROUNDS}r"
  local LOG_FILE="${LOG_DIR}/${EXP}.log"
  local OUT_DIR="${RESULT_ROOT}/${EXP}_seed_${SEED}"

  if [[ ! -f "${SPLIT_FILE}" ]]; then
    echo "[ERROR] Missing split file: ${SPLIT_FILE}" | tee -a "${LOG_DIR}/failed.txt"
    return 2
  fi

  if [[ -f "${OUT_DIR}/metrics.csv" && "${FORCE}" != "1" ]]; then
    echo "[SKIP] ${OUT_DIR}/metrics.csv exists. Set FORCE=1 to rerun."
    echo "${EXP} SKIPPED" | tee -a "${LOG_DIR}/finished.txt"
    return 0
  fi

  echo ""
  echo "============================================================"
  echo "[START] ${EXP}"
  echo "dataset=${DATASET}"
  echo "simulation=graph_fl_topology_skew"
  echo "clients=${CLIENTS}"
  echo "seed=${SEED}"
  echo "rounds=${ROUNDS}"
  echo "config=${CONFIG}"
  echo "split=${SPLIT_FILE}"
  echo "output=${OUT_DIR}"
  echo "============================================================"

  BSR_ROUTE_DIR="${OUT_DIR}/bsr_routes" python run_exp.py \
    --exp "${EXP}" \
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
    --algorithm fedsla \
    --model fedsla_cheb \
    --rounds "${ROUNDS}" \
    --hid_dim "${HID_DIM}" \
    --num_layers "${NUM_LAYERS}" \
    --dropout "${DROPOUT}" \
    --batch_size "${BATCH_SIZE}" \
    --local_lr "${LOCAL_LR}" \
    --weight_decay "${WEIGHT_DECAY}" \
    --cheb_k "${CHEB_K}" \
    --rank "${RANK}" \
    --adapter_alpha "${ADAPTER_ALPHA}" \
    --adapter_epochs "${ADAPTER_EPOCHS}" \
    --global_epochs "${GLOBAL_EPOCHS}" \
    --agg_weight sample \
    --spectral_update_agg 1 \
    --supa_start_round 1 \
    --supa_layers conv2 \
    --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
    "$@" 2>&1 | tee "${LOG_FILE}"

  local status="${PIPESTATUS[0]}"
  if [[ "${status}" -ne 0 ]]; then
    echo "${EXP} FAILED status=${status}" | tee -a "${LOG_DIR}/failed.txt"
    return "${status}"
  fi

  echo "${EXP} OK" | tee -a "${LOG_DIR}/finished.txt"
  return 0
}

run_config () {
  local CONFIG="$1"
  local SEED="$2"
  local SPLIT_FILE="$3"

  case "${CONFIG}" in
    global)
      run_one "${CONFIG}" "${SEED}" "${SPLIT_FILE}" \
        --supa_route_mode single \
        --supa_beta 0 \
        --supa_adaptive_beta 0
      ;;

    single)
      run_one "${CONFIG}" "${SEED}" "${SPLIT_FILE}" \
        --supa_route_mode single \
        --supa_beta "${SUPA_BETA}" \
        --supa_tau "${SUPA_TAU}" \
        --supa_center_fingerprint "${SUPA_CENTER_FINGERPRINT}" \
        --supa_adaptive_beta "${SUPA_ADAPTIVE_BETA}" \
        --supa_min_beta "${SUPA_MIN_BETA}" \
        --supa_mask_self "${SUPA_MASK_SELF}"
      ;;

    bsr_energy_prev)
      run_one "${CONFIG}" "${SEED}" "${SPLIT_FILE}" \
        --supa_route_mode bsr \
        --supa_anchor_mode prev_avg \
        --bsr_similarity energy \
        --bsr_grid_size "${BSR_GRID_SIZE}" \
        --bsr_band_edges "${BSR_BAND_EDGES}" \
        --bsr_direction_weight "${BSR_DIRECTION_WEIGHT}" \
        --bsr_energy_tau "${BSR_ENERGY_TAU}" \
        --bsr_recon_ridge "${BSR_RIDGE}" \
        --bsr_band_gate 0 \
        --bsr_classifier_route mean
      ;;

    bsr_hybrid_sent)
      run_one "${CONFIG}" "${SEED}" "${SPLIT_FILE}" \
        --supa_route_mode bsr \
        --supa_anchor_mode sent \
        --bsr_similarity hybrid \
        --bsr_grid_size "${BSR_GRID_SIZE}" \
        --bsr_band_edges "${BSR_BAND_EDGES}" \
        --bsr_direction_weight "${BSR_DIRECTION_WEIGHT}" \
        --bsr_energy_tau "${BSR_ENERGY_TAU}" \
        --bsr_recon_ridge "${BSR_RIDGE}" \
        --bsr_band_gate 0 \
        --bsr_classifier_route mean
      ;;

    bsr_hybrid_nogate_full)
      run_one "${CONFIG}" "${SEED}" "${SPLIT_FILE}" \
        --supa_route_mode bsr \
        --supa_anchor_mode sent \
        --bsr_similarity hybrid \
        --bsr_grid_size "${BSR_GRID_SIZE}" \
        --bsr_band_edges "${BSR_BAND_EDGES}" \
        --bsr_direction_weight "${BSR_DIRECTION_WEIGHT}" \
        --bsr_energy_tau "${BSR_ENERGY_TAU}" \
        --bsr_recon_ridge "${BSR_RIDGE}" \
        --bsr_band_gate 0 \
        --bsr_classifier_route energy_weighted
      ;;

    bsr_gate_sent)
      run_one "${CONFIG}" "${SEED}" "${SPLIT_FILE}" \
        --supa_route_mode bsr \
        --supa_anchor_mode sent \
        --bsr_similarity hybrid \
        --bsr_grid_size "${BSR_GRID_SIZE}" \
        --bsr_band_edges "${BSR_BAND_EDGES}" \
        --bsr_direction_weight "${BSR_DIRECTION_WEIGHT}" \
        --bsr_energy_tau "${BSR_ENERGY_TAU}" \
        --bsr_recon_ridge "${BSR_RIDGE}" \
        --bsr_band_gate 1 \
        --bsr_classifier_route mean
      ;;

    bsr_full)
      run_one "${CONFIG}" "${SEED}" "${SPLIT_FILE}" \
        --supa_route_mode bsr \
        --supa_anchor_mode sent \
        --bsr_similarity hybrid \
        --bsr_grid_size "${BSR_GRID_SIZE}" \
        --bsr_band_edges "${BSR_BAND_EDGES}" \
        --bsr_direction_weight "${BSR_DIRECTION_WEIGHT}" \
        --bsr_energy_tau "${BSR_ENERGY_TAU}" \
        --bsr_recon_ridge "${BSR_RIDGE}" \
        --bsr_band_gate 1 \
        --bsr_classifier_route energy_weighted
      ;;

    *)
      echo "[ERROR] Unknown config: ${CONFIG}" | tee -a "${LOG_DIR}/failed.txt"
      return 2
      ;;
  esac
}

echo "============================================================"
echo "FedSLA-BSR-v1 topology-skew ${CLIENTS}-client runner"
echo "GPU=${GPU}"
echo "DATASET=${DATASET}"
echo "CLIENTS=${CLIENTS}"
echo "SEEDS=${SEEDS}"
echo "ROUNDS=${ROUNDS}"
echo "CONFIGS=${CONFIGS}"
echo "SPLIT_DIR=${SPLIT_DIR}"
echo "RESULT_ROOT=${RESULT_ROOT}"
echo "LOG_DIR=${LOG_DIR}"
echo "============================================================"

failed=0

for seed in ${SEEDS}; do
  SPLIT_FILE="${SPLIT_DIR}/topo_${DATASET}5_seed${seed}.json"

  for config in ${CONFIGS}; do
    if ! run_config "${config}" "${seed}" "${SPLIT_FILE}"; then
      failed=1
    fi
  done
done

echo ""
if [[ "${failed}" -ne 0 ]]; then
  echo "Topology BSR run finished with failures."
  exit 1
fi

echo "Topology BSR run finished successfully."