#!/usr/bin/env bash
set -e

mkdir -p logs

ROUNDS=100
DATASET="BZR,PROTEINS,NCI1"
CLIENTS=3

# ============================================================
# 1. 补 BPN seed=1,2 的常规 baseline
# ============================================================

for SEED in 1 2
do
  echo "============================================================"
  echo "BPN missing baseline seed=${SEED}"
  echo "============================================================"

  python run_exp.py \
    --exp main_bpn_local_gin \
    --seed ${SEED} \
    --algorithm local \
    --model gin \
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
    --global_epochs 6 \
    --save_spectral 0 \
    2>&1 | tee logs/main_bpn_local_gin_seed_${SEED}.log

  python run_exp.py \
    --exp main_bpn_fedavg_gin \
    --seed ${SEED} \
    --algorithm fedavg \
    --model gin \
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
    --global_epochs 6 \
    --save_spectral 0 \
    2>&1 | tee logs/main_bpn_fedavg_gin_seed_${SEED}.log

  python run_exp.py \
    --exp main_bpn_fedprox_gin_mu1e1 \
    --seed ${SEED} \
    --algorithm fedprox \
    --model gin \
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
    --fedprox_mu 0.1 \
    --global_epochs 6 \
    --save_spectral 0 \
    2>&1 | tee logs/main_bpn_fedprox_gin_mu1e1_seed_${SEED}.log

  python run_exp.py \
    --exp main_bpn_global_cheb_k7 \
    --seed ${SEED} \
    --algorithm fedsla \
    --model global_cheb \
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
    --cheb_k 7 \
    --adapter_epochs 0 \
    --global_epochs 6 \
    --agg_weight uniform \
    --save_spectral 0 \
    2>&1 | tee logs/main_bpn_global_cheb_k7_seed_${SEED}.log

  python run_exp.py \
    --exp main_bpn_spatial_lora_gin_r1 \
    --seed ${SEED} \
    --algorithm fedsla \
    --model spatial_lora_gin \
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
    --rank 1 \
    --adapter_alpha 1.0 \
    --adapter_reg 1e-4 \
    --adapter_epochs 1 \
    --global_epochs 5 \
    --private_input_layer 1 \
    --agg_weight uniform \
    --save_spectral 0 \
    2>&1 | tee logs/main_bpn_spatial_lora_gin_r1_seed_${SEED}.log
done

# ============================================================
# 2. 补 BPN FedSSP-OpenFGL fix，seed=0,1,2
# ============================================================

for SEED in 0 1 2
do
  echo "============================================================"
  echo "BPN FedSSP-OpenFGL fix seed=${SEED}"
  echo "============================================================"

  rm -rf results/main_bpn_fedssp_full_fix_seed_${SEED}

  python run_exp.py \
    --exp main_bpn_fedssp_full_fix \
    --seed ${SEED} \
    --algorithm fedssp \
    --model fedssp_pyg \
    --dataset ${DATASET} \
    --simulation graph_fl_cross_domain \
    --clients ${CLIENTS} \
    --rounds ${ROUNDS} \
    --hid_dim 64 \
    --num_layers 3 \
    --dropout 0.5 \
    --batch_size 32 \
    --local_lr 0.001 \
    --weight_decay 5e-4 \
    --fedssp_heads 4 \
    --pref_alpha 1.0 \
    --pgpa_tau 1.0 \
    --fedssp_momentum 0.5 \
    --fedssp_share_mode official \
    --fedssp_use_cache 1 \
    --adapter_reg 0.1 \
    --global_epochs 1 \
    --save_spectral 0 \
    2>&1 | tee logs/main_bpn_fedssp_full_fix_seed_${SEED}.log
done

# ============================================================
# 3. 补 BPN FedSLA，seed=0,1,2
# ============================================================

for SEED in 0 1 2
do
  echo "============================================================"
  echo "BPN FedSLA r=1 K=7 seed=${SEED}"
  echo "============================================================"

  rm -rf results/main_bpn_fedsla_r1_k7_seed_${SEED}

  python run_exp.py \
    --exp main_bpn_fedsla_r1_k7 \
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
    --cheb_k 7 \
    --rank 1 \
    --adapter_alpha 1.0 \
    --adapter_reg 1e-4 \
    --adapter_epochs 1 \
    --global_epochs 5 \
    --agg_weight uniform \
    --save_spectral 0 \
    2>&1 | tee logs/main_bpn_fedsla_r1_k7_seed_${SEED}.log
done