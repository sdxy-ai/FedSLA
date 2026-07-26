#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
ROUNDS="${ROUNDS:-50}"
SEEDS="${SEEDS:-3 4}"
PREFIX="${PREFIX:-topo10_dev}"
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

# Gate-ablation controls.
AGREEMENT_GATE="${AGREEMENT_GATE:-1}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-2}"
FORCE="${FORCE:-0}"

for SEED in ${SEEDS}; do
  EXP="${PREFIX}_${DATASET,,}_bscr_gate${AGREEMENT_GATE}_${ROUNDS}r_seed_${SEED}"
  SPLIT="./results/canonical_splits/topo_${DATASET}${CLIENTS}_seed${SEED}.json"
  OUT_DIR="./results/${EXP}"

  if [[ ! -f "${SPLIT}" ]]; then
    echo "[FATAL] Missing canonical split: ${SPLIT}" >&2
    exit 1
  fi

  if [[ "${FORCE}" != "1" && -f "${OUT_DIR}/metrics.csv" ]]; then
    echo "[SKIP] Existing completed result: ${OUT_DIR}/metrics.csv"
    continue
  fi

  if [[ "${FORCE}" == "1" && -d "${OUT_DIR}" ]]; then
    echo "[REMOVE] ${OUT_DIR}"
    rm -rf "${OUT_DIR}"
  fi

  echo "============================================================"
  echo "EXP=${EXP}"
  echo "SPLIT=${SPLIT}"
  echo "AGREEMENT_GATE=${AGREEMENT_GATE}"
  echo "WARMUP_ROUNDS=${WARMUP_ROUNDS}"
  echo "============================================================"

  BSR_SAVE_ROUTES=1 \
  BSR_SAVE_ROUTE_EVERY=1 \
  CUDA_VISIBLE_DEVICES="${GPU}" \
  "${PYTHON_BIN}" run_exp.py \
    --exp "${EXP}" \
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
    --supa_route_mode bscr \
    --supa_anchor_mode sent \
    --supa_layers conv2 \
    --supa_start_round 1 \
    --supa_beta 0.5 \
    --supa_tau 0.5 \
    --supa_include_sample_weight 0 \
    --bsr_grid_size 21 \
    --bsr_band_edges 0,0.6666667,1.3333333,2 \
    --bsr_recon_ridge 0.001 \
    --bscr_ema_mu 0.9 \
    --bscr_peer_k -1 \
    --bscr_mutual_topk 1 \
    --bscr_lambda_max 0.5 \
    --bscr_lambda_floor 0.05 \
    --bscr_stability_threshold 0.5 \
    --bscr_alpha_min 0.5 \
    --bscr_alpha_max 0.9 \
    --bscr_agreement_gate "${AGREEMENT_GATE}" \
    --bscr_warmup_rounds "${WARMUP_ROUNDS}" \
    --bscr_classifier_route global
done