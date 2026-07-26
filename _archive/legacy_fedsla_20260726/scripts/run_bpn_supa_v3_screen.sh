#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
SEED="${SEED:-0}"
ROUNDS="${ROUNDS:-30}"
RESULT_ROOT="${RESULT_ROOT:-./results}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-0}"

BETAS=(${BETAS:-0.15 0.25 0.35})
RHOS=(${RHOS:-0.3 0.5})
TAU="${TAU:-0.5}"
FP_MOMENTUM="${FP_MOMENTUM:-0.5}"
CENTER_FP="${CENTER_FP:-1}"

split_file="./results/canonical_splits/bpn_seed${SEED}.json"

for beta in "${BETAS[@]}"; do
  for rho in "${RHOS[@]}"; do
    beta_tag="${beta/./p}"
    rho_tag="${rho/./p}"
    exp="screen_bpn_supa_v3_b${beta_tag}_rho${rho_tag}_seed${SEED}"

    echo "[START] ${exp}"
    rm -rf "${RESULT_ROOT}/${exp}_seed_${SEED}"

    python run_exp.py \
      --exp "${exp}" \
      --seed "${SEED}" \
      --split_file "${split_file}" \
      --result_root "${RESULT_ROOT}" \
      --use_cuda 1 \
      --gpuid "${GPU}" \
      --scenario graph_fl \
      --task graph_cls \
      --dataset BZR,PROTEINS,NCI1 \
      --simulation graph_fl_cross_domain \
      --clients 3 \
      --algorithm fedsla \
      --model fedsla_cheb \
      --rounds "${ROUNDS}" \
      --hid_dim 64 \
      --num_layers 2 \
      --dropout 0.5 \
      --batch_size 32 \
      --local_lr 0.001 \
      --weight_decay 0.0005 \
      --cheb_k 7 \
      --rank 1 \
      --adapter_alpha 0 \
      --adapter_epochs 0 \
      --global_epochs 5 \
      --agg_weight sample \
      --graph_data_on_cpu 1 \
      --cache_graph_batches "${CACHE_GRAPH_BATCHES}" \
      --spectral_update_agg 1 \
      --supa_beta "${beta}" \
      --supa_tau "${TAU}" \
      --supa_start_round 1 \
      --supa_layers conv1,conv2 \
      --supa_normalize l1 \
      --supa_include_sample_weight 1 \
      --supa_center_fingerprint "${CENTER_FP}" \
      --supa_mask_self 0 \
      --supa_adaptive_beta 1 \
      --supa_min_beta 0 \
      --supa_conf_threshold 0 \
      --supa_fingerprint_source client \
      --supa_fp_momentum "${FP_MOMENTUM}" \
      --supa_self_weight "${rho}" \
      --supa_gate_mode entropy_hetero \
      --supa_gate_power 0.5 \
      --supa_blend_scope all \
      --supa_log_fingerprint 1
  done
done

python scripts/analyze_supa_v3_screen.py \
  --root "${RESULT_ROOT}" \
  --seed "${SEED}" \
  --rounds "${ROUNDS}"