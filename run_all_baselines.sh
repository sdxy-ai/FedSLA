#!/bin/bash

echo "Running Local single-dataset..."
python run_local_single_dataset.py > output_local_single.txt 2>&1

echo "Running FedAvg single-dataset..."
python run_fedavg_single_dataset.py > output_fedavg_single.txt 2>&1

echo "Running FedProx single-dataset..."
python run_fedprox_single_dataset.py > output_fedprox_single.txt 2>&1

echo "Running Local cross-domain..."
python run_local_cross_domain.py > output_local_cross_domain.txt 2>&1

echo "Running FedAvg cross-domain..."
python run_fedavg_cross_domain.py > output_fedavg_cross_domain.txt 2>&1

echo "Running FedProx cross-domain..."
python run_fedprox_cross_domain.py > output_fedprox_cross_domain.txt 2>&1

echo "All baseline experiments finished."