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
CENTER_FP="${CENTER_FP:-1}"
CACHE_GRAPH_BATCHES="${CACHE_GRAPH_BATCHES:-0}"
FORCE="${FORCE:-0}"

beta_tag="${BETA/./p}"
rho_tag="${RHO/./p}"

for seed in ${SEEDS}; do
  exp="strictv3_bpn_supa_b${beta_tag}_rho${rho_tag}_seed${seed}"
  result_dir="./results/${exp}_seed_${seed}"

  if [[ "${FORCE}" != "1" && -f "${result_dir}/metrics.csv" ]]; then
    rows=$(python - <<PY
import pandas as pd
print(len(pd.read_csv("${result_dir}/metrics.csv")))
PY
)
    if [[ "${rows}" == "${ROUNDS}" ]]; then
      echo "[SKIP] ${exp}"
      continue
    fi
  fi

  rm -rf "${result_dir}"
  echo "[START] ${exp}"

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
    --supa_beta "${BETA}" \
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
    --supa_self_weight "${RHO}" \
    --supa_gate_mode entropy_hetero \
    --supa_gate_power 0.5 \
    --supa_blend_scope all \
    --supa_log_fingerprint 1
done