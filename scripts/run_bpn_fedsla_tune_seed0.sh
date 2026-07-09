#!/usr/bin/env bash
set -e

DATASET="BZR,PROTEINS,NCI1"
CLIENTS=3
ROUNDS=100
SEED=0

run_fedsla () {
  EXP=$1
  RANK=$2
  K=$3
  ALPHA=$4
  REG=$5

  echo "============================================================"
  echo "Running ${EXP}: rank=${RANK}, K=${K}, alpha=${ALPHA}, reg=${REG}"
  echo "============================================================"

  rm -rf results/${EXP}_seed_${SEED}

  python run_exp.py \
    --exp ${EXP} \
    --seed ${SEED} \
    --algorithm fedsla \
    --model fedsla_cheb \
    --dataset ${DATASET} \
    --simulation graph_fl_cross_domain \
    --clients ${CLIENTS} \
    --rounds ${ROUNDS} \
    --hid_dim 64 \
    --num_layers 2 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 5e-4 \
    --cheb_k ${K} \
    --rank ${RANK} \
    --adapter_alpha ${ALPHA} \
    --adapter_reg ${REG} \
    --adapter_epochs 1 \
    --global_epochs 5 \
    --agg_weight uniform \
    --save_spectral 0 \
    2>&1 | tee logs/${EXP}_seed_${SEED}.log
}

# 当前默认配置的附近搜索
run_fedsla tune_bpn_fedsla_r1_k5_alpha1_reg1e4 1 5 1.0 1e-4
run_fedsla tune_bpn_fedsla_r2_k7_alpha1_reg1e4 2 7 1.0 1e-4
run_fedsla tune_bpn_fedsla_r4_k7_alpha1_reg1e4 4 7 1.0 1e-4
run_fedsla tune_bpn_fedsla_r2_k5_alpha1_reg1e4 2 5 1.0 1e-4

# 降低 adapter 强度
run_fedsla tune_bpn_fedsla_r1_k7_alpha05_reg1e4 1 7 0.5 1e-4
run_fedsla tune_bpn_fedsla_r2_k7_alpha05_reg1e4 2 7 0.5 1e-4

# 增强 adapter 正则
run_fedsla tune_bpn_fedsla_r1_k7_alpha1_reg1e3 1 7 1.0 1e-3
run_fedsla tune_bpn_fedsla_r2_k7_alpha1_reg1e3 2 7 1.0 1e-3