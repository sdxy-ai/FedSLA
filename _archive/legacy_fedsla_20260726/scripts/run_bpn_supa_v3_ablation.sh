#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
SEEDS="${SEEDS:-0 1 2}"
ROUNDS="${ROUNDS:-100}"
BETA="${BETA:-0.25}"
RHO="${RHO:-0.5}"
TAU="${TAU:-0.5}"
FP_MOMENTUM="${FP_MOMENTUM:-0.5}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-0}"
FORCE="${FORCE:-0}"

run_one() {
  local method="$1"
  local seed="$2"
  local exp="$3"
  shift 3

  local result_dir="./results/${exp}_seed_${seed}"

  if [[ "${FORCE}" != "1" && -f "${result_dir}/metrics.csv" ]]; then
    local rows
    rows=$(python - <<PY
import pandas as pd
print(len(pd.read_csv("${result_dir}/metrics.csv")))
PY
)
    if [[ "${rows}" == "${ROUNDS}" ]]; then
      echo "[SKIP] ${exp}"
      return
    fi
  fi

  rm -rf "${result_dir}"
  echo "[START] ${method} seed=${seed}"

  python run_exp.py \
    --exp "${exp}" \
    --seed "${seed}" \
    --split_file "./results/canonical_splits/bpn_seed${seed}.json" \
    --result_root ./results \
    --use_cuda 1 \
    --gpuid "${GPU}" \
    --scenario graph_fl \
    --task graph_cls \
    --dataset BZR,PROTEINS,NCI1 \
    --simulation graph_fl_cross_domain \
    --clients 3 \
    --algorithm fedsla \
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
    "$@"
}

for seed in ${SEEDS}; do
  # A0: standard global Chebyshev baseline.
  run_one \
    "Global-Cheb" \
    "${seed}" \
    "strictv3_bpn_global_cheb_seed${seed}" \
    --model global_cheb \
    --spectral_update_agg 0

  # A1: same FedSLA code path, no Adapter and no SUPA.
  run_one \
    "Corrected-alpha0" \
    "${seed}" \
    "strictv3_bpn_alpha0_seed${seed}" \
    --model fedsla_cheb \
    --spectral_update_agg 0

  # A2: correct client anchor, conv2 fingerprint, legacy weighting/gate.
  run_one \
    "Anchor-only" \
    "${seed}" \
    "strictv3_bpn_anchor_only_seed${seed}" \
    --model fedsla_cheb \
    --spectral_update_agg 1 \
    --supa_beta 0.1 \
    --supa_tau "${TAU}" \
    --supa_start_round 1 \
    --supa_layers conv2 \
    --supa_normalize l1 \
    --supa_include_sample_weight 1 \
    --supa_center_fingerprint 1 \
    --supa_mask_self 0 \
    --supa_adaptive_beta 1 \
    --supa_min_beta 0 \
    --supa_conf_threshold 0 \
    --supa_fingerprint_source client \
    --supa_fp_momentum 0 \
    --supa_self_weight -1 \
    --supa_gate_mode entropy \
    --supa_gate_power 1 \
    --supa_blend_scope all \
    --supa_log_fingerprint 1

  # A3: add the private conv1 update norms to the explicit SUF.
  run_one \
    "Two-layer-SUF" \
    "${seed}" \
    "strictv3_bpn_two_layer_suf_seed${seed}" \
    --model fedsla_cheb \
    --spectral_update_agg 1 \
    --supa_beta 0.1 \
    --supa_tau "${TAU}" \
    --supa_start_round 1 \
    --supa_layers conv1,conv2 \
    --supa_normalize l1 \
    --supa_include_sample_weight 1 \
    --supa_center_fingerprint 1 \
    --supa_mask_self 0 \
    --supa_adaptive_beta 1 \
    --supa_min_beta 0 \
    --supa_conf_threshold 0 \
    --supa_fingerprint_source client \
    --supa_fp_momentum 0 \
    --supa_self_weight -1 \
    --supa_gate_mode entropy \
    --supa_gate_power 1 \
    --supa_blend_scope all \
    --supa_log_fingerprint 1

  # A4: full SUPA-v3.
  run_one \
    "SUPA-v3-full" \
    "${seed}" \
    "strictv3_bpn_supa_full_seed${seed}" \
    --model fedsla_cheb \
    --spectral_update_agg 1 \
    --supa_beta "${BETA}" \
    --supa_tau "${TAU}" \
    --supa_start_round 1 \
    --supa_layers conv1,conv2 \
    --supa_normalize l1 \
    --supa_include_sample_weight 1 \
    --supa_center_fingerprint 1 \
    --supa_mask_self 0 \
    --supa_adaptive_beta 1 \
    --supa_min_beta 0 \
    --supa_conf_threshold 0 \
    --supa_fingerprint_source client \
    --supa_fp_momentum "${FP_MOMENTUM}" \
    --supa_self_weight "${RHO}" \
    --supa_gate_mode entropy_hetero \
    --supa_gate_power 0.5 \
    --supa_blend_scope all \
    --supa_log_fingerprint 1
done