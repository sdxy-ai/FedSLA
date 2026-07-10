# FedSLA: Federated Graph Learning with Spectral Clustering and Local Adaptation


FedSLA strict BPN speed patch
================================

Replace these files:

1. base.py
   -> openfgl/task/base.py

2. graph_cls.py
   -> openfgl/task/graph_cls.py

3. run_exp.py
   -> run_exp.py

What changes
------------

- Keeps graph-classification datasets on CPU.
- Builds graph subsets only once.
- Pre-collates train/val/test PyG Batch objects once and caches them on the
  selected device for reuse across all local epochs and communication rounds.
- Caches canonical split JSON once per process.
- Keeps masks on CPU and only transfers metric masks during evaluation.
- Uses zero_grad(set_to_none=True) and torch.inference_mode().
- Fixes the effective learning-rate bug by setting both args.local_lr and
  args.lr from --local_lr.

The strict split, batch size, batch order, local epochs, communication rounds,
optimizer type and evaluation metrics are unchanged.

Recommended smoke test
----------------------

python run_exp.py \
  --exp speed_smoke_bpn_fedavg_seed0 \
  --seed 0 \
  --split_file ./results/canonical_splits/bpn_seed0.json \
  --result_root ./results \
  --use_cuda 1 \
  --gpuid 0 \
  --scenario graph_fl \
  --task graph_cls \
  --dataset BZR,PROTEINS,NCI1 \
  --simulation graph_fl_cross_domain \
  --clients 3 \
  --algorithm fedavg \
  --model gin \
  --rounds 3 \
  --hid_dim 64 \
  --num_layers 2 \
  --dropout 0.5 \
  --batch_size 32 \
  --local_lr 0.001 \
  --weight_decay 0.0005 \
  --global_epochs 5 \
  --agg_weight sample \
  --graph_data_on_cpu 1 \
  --cache_graph_batches 1

If GPU memory is insufficient, retain graph_data_on_cpu=1 and use:

  --cache_graph_batches 0

That still removes GPU-side graph collation, but transfers each CPU-collated
batch to the GPU during each pass.


This repository contains the official implementation of **FedSLA**, built on top of the [OpenFGL](https://github.com/your-openfgl-repo) framework.

## Overview
FedSLA addresses [一句话概括你的创新点，如：结构异构场景下的个性化联邦图学习问题]...

## Installation
[你的环境要求，如有变化]

## Quick Start
[你的运行命令，如 python run_fedsla.py ...]

## Acknowledgements
This project is based on [OpenFGL](https://github.com/...), a comprehensive federated graph learning benchmark. We thank the authors for the excellent framework.

## Citation
If you use this code, please cite both our work and OpenFGL:
[你的论文引用]
[OpenFGL引用]



## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.  
The original OpenFGL framework is also under MIT License, copyright [原作者/机构].