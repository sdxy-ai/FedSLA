#!/bin/bash

mkdir -p outputs_main

METHODS=("local" "fedavg" "fedprox" "fedsla" "spatial_lora" "full_spectral")
SETTINGS=("single" "cross")
SEEDS=(42 43 44)

for setting in "${SETTINGS[@]}"; do
  for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      echo "Running setting=${setting}, method=${method}, seed=${seed}"

      SETTING=${setting} \
      METHOD=${method} \
      SEED=${seed} \
      CHEB_K=5 \
      ADAPTER_RANK=4 \
      LAMBDA_SPEC=1e-4 \
      NUM_ROUNDS=50 \
      python run_graph_cls_experiment.py \
      > outputs_main/output_${setting}_${method}_seed${seed}.txt 2>&1
    done
  done
done

echo "All main experiments finished."