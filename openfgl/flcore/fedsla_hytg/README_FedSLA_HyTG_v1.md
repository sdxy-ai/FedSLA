# FedSLA-HyTG v1

This package installs the first executable stage of FedSLA-HyTG:

1. temporal spectral-update fingerprints;
2. dispersion-triggered hierarchical client clustering;
3. one cluster-shared Chebyshev model per client group;
4. private low-rank spectral adapters;
5. validation-Macro-F1 safe fallback through adapter scale 0.

The package does not modify or remove the existing FedSLA/BSCR implementation.

## Install

From the OpenFGL repository root:

```bash
unzip -o ~/Downloads/FedSLA_HyTG_v1.zip -d .
python scripts/patch_fedsla_hytg_v1.py --repo .
```

## Validate

```bash
python -m py_compile \
  openfgl/flcore/fedsla_hytg/client.py \
  openfgl/flcore/fedsla_hytg/server.py \
  openfgl/flcore/fedsla_hytg/utils.py \
  openfgl/utils/basic_utils.py \
  run_exp.py

PYTHONPATH="$PWD" python scripts/test_fedsla_hytg_v1.py
```

## Smoke

```bash
FORCE=1 \
GPU=0 \
DATASET=PROTEINS \
CLIENTS=10 \
SEED=4 \
ROUNDS=3 \
PREFIX=smoke_hytgv1 \
bash scripts/run_fedsla_hytg_v1.sh \
  2>&1 | tee smoke_hytgv1_seed4.log
```

## Development run

```bash
FORCE=1 \
GPU=0 \
DATASET=PROTEINS \
CLIENTS=10 \
SEED=4 \
ROUNDS=30 \
PREFIX=topo10_hytgv1 \
bash scripts/run_fedsla_hytg_v1.sh \
  2>&1 | tee topo10_hytgv1_seed4.log
```

## Analyze

```bash
python scripts/analyze_fedsla_hytg_v1.py \
  --gcfl-dir results/topo10_hytgv1_proteins_gcfl_plus_30r_seed_4 \
  --cluster-dir results/topo10_hytgv1_proteins_hytg_cluster_30r_seed_4 \
  --full-dir results/topo10_hytgv1_proteins_hytg_full_30r_seed_4 \
  --last-window 10 \
  --output-dir results/analysis_topo10_hytgv1_seed4
```

```bash
python scripts/analyze_hytg_clusters.py \
  --result-dir results/topo10_hytgv1_proteins_hytg_full_30r_seed_4 \
  --output-dir results/analysis_topo10_hytgv1_clusters_seed4
```

## Method meanings

- `gcfl_plus`: current OpenFGL GCFL+ with GIN.
- `hytg_cluster`: temporal spectral clustering with Cheb, no adapter.
- `hytg_full`: the same clustering plus private spectral adapter and safe fallback.

All three use the same canonical client split and total local epoch budget.