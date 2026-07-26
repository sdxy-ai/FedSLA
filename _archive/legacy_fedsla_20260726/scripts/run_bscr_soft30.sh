#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-PROTEINS}"
CLIENTS="${CLIENTS:-10}"
SEED="${SEED:-3}"
ROUNDS="${ROUNDS:-30}"
PREFIX="${PREFIX:-topo10_softagree_v1}"
FORCE="${FORCE:-0}"

AGREEMENT_MARGIN="${AGREEMENT_MARGIN:-0.0}"
AGREEMENT_TEMPERATURE="${AGREEMENT_TEMPERATURE:-0.25}"
WARMUP_ROUNDS="${WARMUP_ROUNDS:-2}"

EXP="${PREFIX}_${DATASET,,}_bscr_soft_m0_t025_${ROUNDS}r_seed_${SEED}"
SPLIT="./results/canonical_splits/topo_${DATASET}${CLIENTS}_seed${SEED}.json"
OUT="./results/${EXP}"

if [[ ! -f "${SPLIT}" ]]; then
  echo "[FATAL] Missing split: ${SPLIT}" >&2
  exit 1
fi

if [[ "${FORCE}" == "1" && -d "${OUT}" ]]; then
  echo "[REMOVE] ${OUT}"
  rm -rf "${OUT}"
elif [[ "${FORCE}" != "1" && -f "${OUT}/metrics.csv" ]]; then
  echo "[SKIP] Existing result: ${OUT}/metrics.csv"
  exit 0
fi

echo "============================================================"
echo "EXP=${EXP}"
echo "MODE=soft"
echo "MARGIN=${AGREEMENT_MARGIN}"
echo "TEMPERATURE=${AGREEMENT_TEMPERATURE}"
echo "WARMUP_ROUNDS=${WARMUP_ROUNDS}"
echo "============================================================"

BSR_SAVE_ROUTES=1 \
BSR_SAVE_ROUTE_EVERY=1 \
CUDA_VISIBLE_DEVICES="${GPU}" \
python run_exp.py \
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
  --bscr_agreement_gate 1 \
  --bscr_agreement_mode soft \
  --bscr_agreement_margin "${AGREEMENT_MARGIN}" \
  --bscr_agreement_temperature "${AGREEMENT_TEMPERATURE}" \
  --bscr_warmup_rounds "${WARMUP_ROUNDS}" \
  --bscr_classifier_route global

echo "[DONE] ${OUT}"