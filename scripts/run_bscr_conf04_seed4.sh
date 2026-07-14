#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-4}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-topo10_confgate_v1}"
FORCE="${FORCE:-0}"
PEER_LAMBDA_MAX="${PEER_LAMBDA_MAX:-0.25}"
PEER_CONF_THRESHOLD="${PEER_CONF_THRESHOLD:-0.4}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-2}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

SPLIT="./results/canonical_splits/topo_${DATASET}${CLIENTS}_seed${SEED}.json"

if [[ ! -f "${SPLIT}" ]]; then
  echo "[FATAL] Missing split: ${SPLIT}" >&2
  exit 1
fi

run_one() {
  local method="$1"
  local route_mode="$2"
  local strength_mode="$3"
  local conf_threshold="$4"

  local exp="${PREFIX}_${DATASET,,}_${method}_${ROUNDS}r_seed_${SEED}"
  local out="./results/${exp}"
  local log="${PREFIX}_${method}_${ROUNDS}r_seed${SEED}.log"

  if [[ "${FORCE}" == "1" && -d "${out}" ]]; then
    rm -rf "${out}"
  elif [[ "${FORCE}" != "1" && -f "${out}/metrics.csv" ]]; then
    local lines
    lines="$(wc -l < "${out}/metrics.csv")"
    if [[ "${lines}" == "$((ROUNDS + 1))" ]]; then
      echo "[SKIP] Complete: ${out}"
      return
    fi
    echo "[FATAL] Incomplete result exists: ${out}" >&2
    exit 1
  fi

  echo
  echo "============================================================"
  echo "METHOD=${method}"
  echo "EXP=${exp}"
  echo "ROUTE_MODE=${route_mode}"
  echo "STRENGTH_MODE=${strength_mode}"
  echo "PEER_CONF_THRESHOLD=${conf_threshold}"
  echo "============================================================"

  BSR_SAVE_ROUTES=1 \
  BSR_SAVE_ROUTE_EVERY=1 \
  CUDA_VISIBLE_DEVICES="${GPU}" \
  "${PYTHON_BIN}" run_exp.py \
    --exp "${exp}" \
    --seed "${SEED}" \
    --split_file "${SPLIT}" \
    --result_root ./results \
    --use_cuda 1 \
    --gpuid 0 \
    --scenario graph_fl \
    --task graph_cls \
    --dataset "${DATASET}" \
    --simulation graph_fl_topology_skew \
    --clients "${CLIENTS}" \
    --algorithm fedsla \
    --model fedsla_cheb \
    --rounds "${ROUNDS}" \
    --hid_dim 64 \
    --num_layers 2 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 0.0005 \
    --global_epochs 5 \
    --agg_weight sample \
    --graph_data_on_cpu 1 \
    --cache_graph_batches 1 \
    --cheb_k 7 \
    --rank 4 \
    --adapter_alpha 0 \
    --adapter_epochs 0 \
    --local_head 0 \
    --safe_adapter 0 \
    --spectral_update_agg 1 \
    --supa_route_mode "${route_mode}" \
    --supa_anchor_mode sent \
    --supa_layers conv2 \
    --supa_start_round 1 \
    --supa_beta 0.5 \
    --supa_tau 0.5 \
    --supa_include_sample_weight 0 \
    --bsr_grid_size 21 \
    --bsr_band_edges 0,0.6666667,1.3333333,2 \
    --bsr_similarity hybrid \
    --bsr_direction_weight 0.5 \
    --bsr_energy_tau 0.25 \
    --bsr_recon_ridge 0.001 \
    --bsr_band_gate 1 \
    --bsr_classifier_route global \
    --bscr_ema_mu 0.9 \
    --bscr_peer_k -1 \
    --bscr_mutual_topk 1 \
    --bscr_lambda_max 0.5 \
    --bscr_lambda_floor 0.05 \
    --bscr_stability_threshold 0.5 \
    --bscr_alpha_min 0.5 \
    --bscr_alpha_max 0.9 \
    --bscr_agreement_mode hard \
    --bscr_strength_mode "${strength_mode}" \
    --bscr_peer_lambda_max "${PEER_LAMBDA_MAX}" \
    --bscr_peer_conf_threshold "${conf_threshold}" \
    --bscr_warmup_rounds "${WARMUP_ROUNDS}" \
    --bscr_classifier_route global \
    2>&1 | tee "${log}"
}

run_one "global_cheb" "single" "coupled" "0.0"
run_one "hard_bscr" "bscr" "coupled" "0.0"
run_one \
  "conf04_decpeer" \
  "bscr" \
  "decoupled_peer" \
  "${PEER_CONF_THRESHOLD}"

echo "[DONE] Seed-${SEED} confidence-gate validation."