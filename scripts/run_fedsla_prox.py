#!/usr/bin/env python3
"""FedSLA-Prox minimum implementation.

Only the shared Chebyshev core receives a FedProx penalty during the frozen
FedSLA-XN base-training phase. Private encoder/head and the rank-1 adapter
remain local; aggregation and adapter training are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / 'scripts' / 'run_fedsla_xn.py'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fedsla_prox_utils import (
    clone_state,
    differentiable_prox_squared,
    resolve_shared_parameters,
    squared_state_distance,
    state_l2_norm,
)


def load_base():
    spec = importlib.util.spec_from_file_location('_fedsla_prox_base', BASE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load {BASE_PATH}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_base()
ORIGINAL_TRAIN_BASE = base.train_base


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists()
    with path.open('a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if header:
            writer.writeheader()
        writer.writerow(row)


def scenario_client_count(scenario: str) -> int:
    return {'webkb3': 3, 'twitch6': 6, 'mix6': 6, 'mix10': 10}[scenario]


class ProximalBaseTrainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.call_index = 0
        self.client_count = scenario_client_count(args.scenario)
        self.output = Path(args.result_root) / args.exp_name

    def __call__(self, model, data, train_mask, args):
        round_index = self.call_index // self.client_count
        client_id = self.call_index % self.client_count
        self.call_index += 1

        anchor = clone_state(model.shared_state())
        anchor_norm = state_l2_norm(anchor)
        final_task_loss = float('nan')
        final_prox_squared = 0.0
        final_objective = float('nan')

        if float(args.prox_mu) == 0.0:
            ORIGINAL_TRAIN_BASE(model, data, train_mask, args)
        else:
            model.set_train_scope('base')
            shared = resolve_shared_parameters(model, anchor)
            trainable = [p for p in model.parameters() if p.requires_grad]
            if not trainable:
                raise RuntimeError('base scope has no trainable parameters')
            optimizer = torch.optim.Adam(
                trainable,
                lr=args.local_lr,
                weight_decay=args.weight_decay,
            )
            model.train()
            for _ in range(args.local_epochs):
                optimizer.zero_grad(set_to_none=True)
                _, logits = model(data, gamma=0.0, effective_rank=0)
                task_loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
                prox_squared = differentiable_prox_squared(shared)
                objective = task_loss + 0.5 * float(args.prox_mu) * prox_squared
                if not bool(torch.isfinite(objective)):
                    raise FloatingPointError('non-finite FedSLA-Prox objective')
                objective.backward()
                optimizer.step()
                final_task_loss = float(task_loss.detach().cpu())
                final_prox_squared = float(prox_squared.detach().cpu())
                final_objective = float(objective.detach().cpu())
            model.set_train_scope('all')

        updated = clone_state(model.shared_state())
        drift_squared = squared_state_distance(updated, anchor)
        drift_l2 = math.sqrt(max(0.0, drift_squared))
        relative_drift = drift_l2 / max(anchor_norm, 1e-12)
        append_csv(
            self.output / 'prox_diagnostics.csv',
            {
                'round': round_index,
                'client_id': client_id,
                'scenario': args.scenario,
                'seed': args.seed,
                'prox_mu': args.prox_mu,
                'local_epochs': args.local_epochs,
                'shared_core_params': sum(v.numel() for v in anchor.values()),
                'anchor_l2': anchor_norm,
                'core_drift_l2': drift_l2,
                'core_relative_drift': relative_drift,
                'final_task_loss': final_task_loss,
                'final_prox_squared': final_prox_squared,
                'final_prox_penalty': 0.5 * float(args.prox_mu) * final_prox_squared,
                'final_objective': final_objective,
                'delegated_exact_base': int(float(args.prox_mu) == 0.0),
            },
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-name', required=True)
    parser.add_argument('--result-root', default='./results')
    parser.add_argument('--data-root', default='./data/fedsla_xn')
    parser.add_argument('--scenario', choices=['webkb3','twitch6','mix6','mix10'], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=30)
    parser.add_argument('--use-cuda', type=int, default=1)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--force', type=int, default=0)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--num-layers', type=int, default=2)
    parser.add_argument('--order-count', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--local-epochs', type=int, default=5)
    parser.add_argument('--local-lr', type=float, default=0.01)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--adapter-rank', type=int, default=1)
    parser.add_argument('--adapter-epochs', type=int, default=2)
    parser.add_argument('--adapter-lr', type=float, default=0.01)
    parser.add_argument('--adapter-weight-decay', type=float, default=1e-4)
    parser.add_argument('--adapter-train-gamma', type=float, default=1.0)
    parser.add_argument('--prox-mu', type=float, required=True)
    parser.add_argument('--train-ratio', type=float, default=0.30)
    parser.add_argument('--calibration-ratio', type=float, default=0.10)
    parser.add_argument('--val-ratio', type=float, default=0.20)
    parser.add_argument('--test-ratio', type=float, default=0.40)
    parser.add_argument('--hetero-threshold', type=float, default=0.50)
    return parser


def rewrite_metadata(args: argparse.Namespace) -> None:
    output = Path(args.result_root) / args.exp_name
    common = {
        'method': 'fedsla_prox',
        'base_method': 'always',
        'scenario': args.scenario,
        'seed': int(args.seed),
        'rounds': int(args.rounds),
        'prox_mu': float(args.prox_mu),
        'prox_scope': 'shared_chebyshev_core_only',
        'private_adapter_params': 138,
        'shared_core_params': 8330,
        'output': str(output),
    }
    config_path = output / 'config.json'
    payload = json.loads(config_path.read_text(encoding='utf-8'))
    payload.update(common)
    config_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    complete_path = output / 'run_complete.json'
    complete_path.write_text(json.dumps(common, indent=2, sort_keys=True), encoding='utf-8')
    client_path = output / 'client_metrics.csv'
    if client_path.is_file():
        with client_path.open('r', encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        if rows and 'method' in rows[0]:
            for row in rows:
                row['method'] = 'fedsla_prox'
            with client_path.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


def main() -> None:
    args = build_parser().parse_args()
    if args.prox_mu < 0.0:
        raise ValueError('prox_mu must be non-negative')
    args.use_cuda = bool(args.use_cuda)
    args.force = bool(args.force)
    # Frozen FedSLA-XN helper compatibility.
    args.method = 'always'
    args.gamma_candidates = '0,1'
    args.rank_candidates = '0,1'
    args.rc_delta = 0.05
    args.rc_min_gain = 0.0
    args.bootstrap_samples = 1000
    args.loss_clip = 2.0
    args.require_non_degrading_f1 = True
    args.f1_tolerance = 0.0
    args.fedscope_probe = False
    args.fedscope_every = 2
    args.fedscope_bands = 8
    args.fedscope_degree = 12
    args.fedscope_structure_probes = 8

    trainer = ProximalBaseTrainer(args)
    base.train_base = trainer
    try:
        base.run(args)
    finally:
        base.train_base = ORIGINAL_TRAIN_BASE
    rewrite_metadata(args)
    print(f'[FEDSLA-PROX DONE] mu={args.prox_mu:g}')


if __name__ == '__main__':
    main()
