#!/usr/bin/env bash
set -e

mkdir -p logs

SEEDS="0 1 2"
ROUNDS=100

SETTINGS=(
"bpn|BZR,PROTEINS,NCI1|3"
"sm3a|MUTAG,COX2,DHFR|3"
"sm3b|AIDS,NCI1,PTC_MR|3"
"sm7|MUTAG,BZR,COX2,DHFR,PTC_MR,AIDS,NCI1|7"
)

for ITEM in "${SETTINGS[@]}"
do
  IFS="|" read TAG DATASET CLIENTS <<< "$ITEM"

  for SEED in ${SEEDS}
  do
    echo "============================================================"
    echo "Setting=${TAG}, Seed=${SEED}"
    echo "============================================================"

    # 1. Local-GIN
    python run_exp.py \
      --exp main_${TAG}_local_gin \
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
      2>&1 | tee logs/main_${TAG}_local_gin_seed_${SEED}.log

    # 2. FedAvg-GIN
    python run_exp.py \
      --exp main_${TAG}_fedavg_gin \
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
      2>&1 | tee logs/main_${TAG}_fedavg_gin_seed_${SEED}.log

    # 3. FedProx-GIN, mu=0.1
    python run_exp.py \
      --exp main_${TAG}_fedprox_gin_mu1e1 \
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
      2>&1 | tee logs/main_${TAG}_fedprox_gin_mu1e1_seed_${SEED}.log

    # 4. Global-Cheb
    python run_exp.py \
      --exp main_${TAG}_global_cheb_k7 \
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
      2>&1 | tee logs/main_${TAG}_global_cheb_k7_seed_${SEED}.log

    # 5. Spatial-LoRA-GIN
    python run_exp.py \
      --exp main_${TAG}_spatial_lora_gin_r1 \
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
      2>&1 | tee logs/main_${TAG}_spatial_lora_gin_r1_seed_${SEED}.log

    # 6. FedSSP-OpenFGL
    python run_exp.py \
      --exp main_${TAG}_fedssp_full \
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
      --fedssp_share_mode official \
      --fedssp_use_cache 1 \
      --adapter_reg 1.0 \
      --global_epochs 6 \
      --save_spectral 0 \
      2>&1 | tee logs/main_${TAG}_fedssp_full_seed_${SEED}.log

    # 7. FedSLA
    python run_exp.py \
      --exp main_${TAG}_fedsla_r1_k7 \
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
      2>&1 | tee logs/main_${TAG}_fedsla_r1_k7_seed_${SEED}.log

  done
done