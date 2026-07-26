#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-3}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-topo10_stage2_v1}"
FORCE="${FORCE:-0}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

SPLIT="./results/canonical_splits/topo_${DATASET}${CLIENTS}_seed${SEED}.json"

if [[ ! -f "${SPLIT}" ]]; then
  echo "[FATAL] Missing canonical split: ${SPLIT}" >&2
  exit 1
fi

run_method() {
  local method="$1"
  local route_mode="$2"
  local supa_start="$3"
  local agreement_mode="$4"

  local exp="${PREFIX}_${DATASET,,}_${method}_${ROUNDS}r_seed_${SEED}"
  local out="./results/${exp}"
  local log="${PREFIX}_${method}_${ROUNDS}r_seed${SEED}.log"

  if [[ "${FORCE}" == "1" && -d "${out}" ]]; then
    echo "[REMOVE] ${out}"
    rm -rf "${out}"
  elif [[ "${FORCE}" != "1" && -f "${out}/metrics.csv" ]]; then
    lines="$(wc -l < "${out}/metrics.csv")"
    expected="$((ROUNDS + 1))"
    if [[ "${lines}" == "${expected}" ]]; then
      echo "[SKIP] Complete result exists: ${out}"
      return
    fi
    echo "[FATAL] Incomplete result exists: ${out}" >&2
    echo "Use FORCE=1 to replace it." >&2
    exit 1
  fi

  echo
  echo "================================================================"
  echo "METHOD=${method}"
  echo "EXP=${exp}"
  echo "ROUTE_MODE=${route_mode}"
  echo "SUPA_START_ROUND=${supa_start}"
  echo "AGREEMENT_MODE=${agreement_mode}"
  echo "================================================================"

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
    --supa_start_round "${supa_start}" \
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
    --bscr_agreement_gate 1 \
    --bscr_agreement_mode "${agreement_mode}" \
    --bscr_agreement_margin 0.0 \
    --bscr_agreement_temperature 0.25 \
    --bscr_warmup_rounds 2 \
    --bscr_classifier_route global \
    2>&1 | tee "${log}"
}

# Global-Cheb has no personalized route.
run_method "global_cheb" "single" 1 "hard"

# Align old BSR activation with Hard BSCR's full-routing start:
# Hard uses start_round=1 and warmup=2, so full BSCR starts at round 3.
run_method "bsr" "bsr" 3 "hard"
run_method "uniform_peer" "bsr_uniform_peer" 3 "hard"

if [[ "${RUN_HARD:-0}" == "1" ]]; then
  run_method "hard_bscr" "bscr" 1 "hard"
fi

echo
echo "[DONE] Stage-2 missing baselines completed."