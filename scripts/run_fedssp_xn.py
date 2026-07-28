#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from openfgl.flcore.fedsla_xn import build_scenario_clients, masked_metrics
from openfgl.flcore.fedsla_xn.data import ClientGraph, save_split_manifest
from openfgl.flcore.fedssp_xn import FedSSPXNModel, load_or_build_eigenpairs

TensorState = Dict[str, torch.Tensor]


@dataclass
class RuntimeClient:
    graph: ClientGraph
    state: TensorState
    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    current_mean: torch.Tensor


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def cpu_state(model: torch.nn.Module) -> TensorState:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def weighted_average_states(
    states: Sequence[TensorState], weights: Sequence[float]
) -> TensorState:
    if not states:
        raise ValueError("cannot average empty states")
    tensor_weights = torch.tensor(weights, dtype=torch.float64)
    tensor_weights /= tensor_weights.sum().clamp_min(1e-12)
    keys = tuple(states[0])
    if any(tuple(state) != keys for state in states):
        raise RuntimeError("shared-state keys differ")
    result: TensorState = {}
    for key in keys:
        reference = states[0][key]
        accumulator = torch.zeros_like(reference, dtype=torch.float64)
        for weight, state in zip(tensor_weights.tolist(), states):
            accumulator.add_(state[key].to(torch.float64), alpha=float(weight))
        result[key] = accumulator.to(reference.dtype)
    return result


def weighted_average_vectors(
    vectors: Sequence[torch.Tensor], weights: Sequence[float]
) -> torch.Tensor:
    tensor_weights = torch.tensor(weights, dtype=torch.float64)
    tensor_weights /= tensor_weights.sum().clamp_min(1e-12)
    result = torch.zeros_like(vectors[0], dtype=torch.float64)
    for weight, vector in zip(tensor_weights.tolist(), vectors):
        result.add_(vector.to(torch.float64), alpha=float(weight))
    return result.to(vectors[0].dtype)


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if header:
            writer.writeheader()
        writer.writerow(row)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def model_for_client(graph: ClientGraph, args: argparse.Namespace) -> FedSSPXNModel:
    return FedSSPXNModel(
        input_dim=graph.num_features,
        hidden_dim=args.hidden_dim,
        output_dim=graph.num_classes,
        num_layers=args.num_layers,
        heads=args.heads,
        dropout=args.dropout,
        edge_chunk_size=args.edge_chunk_size,
        gain_activation=args.gain_activation,
    )


def evaluate(
    model: FedSSPXNModel,
    data,
    mask: torch.Tensor,
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
) -> Dict[str, float]:
    previous = model.training
    model.eval()
    with torch.no_grad():
        _, logits = model(
            data,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            apply_preference=True,
        )
        result = masked_metrics(logits, data.y, mask)
    model.train(previous)
    return result


def train_local(
    model: FedSSPXNModel,
    data,
    train_mask: torch.Tensor,
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
    global_consensus: Optional[torch.Tensor],
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.local_lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    ema_mean = torch.zeros(args.hidden_dim, device=data.x.device)
    final_task = float("nan")
    final_consensus = 0.0
    final_total = float("nan")

    for _ in range(args.local_epochs):
        optimizer.zero_grad(set_to_none=True)
        representation, logits = model(
            data,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            apply_preference=True,
        )
        task_loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
        batch_mean = representation[train_mask].mean(dim=0)
        if global_consensus is None:
            consensus_loss = torch.zeros((), device=task_loss.device)
        else:
            consensus_loss = 0.5 * torch.mean(
                (batch_mean - global_consensus.to(batch_mean)) ** 2
            )
        total = task_loss + float(args.tau_weight) * consensus_loss
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("non-finite FedSSP-XN objective")
        total.backward()
        optimizer.step()
        ema_mean = (
            (1.0 - float(args.momentum)) * ema_mean
            + float(args.momentum) * batch_mean.detach()
        )
        final_task = float(task_loss.detach().cpu())
        final_consensus = float(consensus_loss.detach().cpu())
        final_total = float(total.detach().cpu())

    return ema_mean.detach().cpu(), {
        "task_loss": final_task,
        "consensus_loss": final_consensus,
        "total_loss": final_total,
    }


def initialize_clients(
    graphs: Sequence[ClientGraph], args: argparse.Namespace
) -> Tuple[List[RuntimeClient], TensorState]:
    seed_everything(args.seed + 910001)
    template = model_for_client(graphs[0], args)
    shared_state = template.shared_state()
    del template

    clients: List[RuntimeClient] = []
    for graph in graphs:
        seed_everything(args.seed * 100003 + graph.client_id * 1009 + 71)
        model = model_for_client(graph, args)
        model.load_shared_state(shared_state)
        eigenvalues, eigenvectors, _ = load_or_build_eigenpairs(
            edge_index=graph.data.edge_index,
            num_nodes=int(graph.data.num_nodes),
            dataset_name=graph.dataset_name,
            rank=args.eigen_rank,
            cache_root=args.spectral_cache_root,
            force=False,
            spectrum_mode=args.spectrum_mode,
        )
        clients.append(
            RuntimeClient(
                graph=graph,
                state=cpu_state(model),
                eigenvalues=eigenvalues,
                eigenvectors=eigenvectors,
                current_mean=torch.zeros(args.hidden_dim),
            )
        )
        del model
    return clients, shared_state


def run(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}"
        if args.use_cuda and torch.cuda.is_available()
        else "cpu"
    )
    output = Path(args.result_root) / args.exp_name
    if output.exists() and args.force:
        shutil.rmtree(output)
    if output.exists() and (output / "run_complete.json").is_file() and not args.force:
        print(f"[SKIP COMPLETE] {output}")
        return
    output.mkdir(parents=True, exist_ok=True)

    config = dict(vars(args))
    config.update(
        {
            "method": "fedssp_xn_adapted",
            "official_reference": "OakleyTan/FedSSP",
            "shared_scope": "eig_encoder_and_filter_encoder",
            "private_scope": "input_head_attention_decoder_convs_preference",
            "spectral_approximation": "cached_truncated_normalized_laplacian_eigenpairs",
            "spectrum_mode": args.spectrum_mode,
            "gain_activation": args.gain_activation,
            "selection_metric": "mean_val_macro_f1",
        }
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )

    graphs = build_scenario_clients(
        args.scenario,
        data_root=args.data_root,
        seed=args.seed,
        train_ratio=args.train_ratio,
        calibration_ratio=args.calibration_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    save_split_manifest(graphs, output / "split_manifest.json")
    clients, global_shared = initialize_clients(graphs, args)
    global_consensus: Optional[torch.Tensor] = None

    parameter_counts = model_for_client(graphs[0], args).parameter_counts()
    config.update(
        {
            "shared_parameter_count": parameter_counts["shared"],
            "mandatory_private_shell_params_client0": parameter_counts["mandatory_private_shell"],
            "method_private_parameter_count_client0": parameter_counts["method_private"],
            "private_parameter_count_client0": parameter_counts["private"],
            "total_parameter_count_client0": parameter_counts["total"],
            "upload_parameter_count": parameter_counts["shared"],
        }
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )

    print("=" * 78)
    print("FedSSP-XN adapted cross-network node-classification baseline")
    print(
        f"scenario={args.scenario} seed={args.seed} rounds={args.rounds} "
        f"device={device} eigen_rank={args.eigen_rank}"
    )
    print(
        f"shared_params={parameter_counts['shared']} "
        f"method_private_client0={parameter_counts['method_private']} "
        f"private_total_client0={parameter_counts['private']}"
    )
    print("=" * 78)

    metrics_path = output / "metrics.csv"
    clients_path = output / "client_metrics.csv"
    diagnostics_path = output / "fedssp_diagnostics.csv"

    for round_index in range(args.rounds):
        shared_uploads: List[TensorState] = []
        means: List[torch.Tensor] = []
        weights: List[float] = []
        round_rows: List[Dict[str, object]] = []

        for runtime in clients:
            graph = runtime.graph
            seed_everything(
                args.seed * 100003
                + round_index * 1009
                + graph.client_id * 17
                + 97
            )
            model = model_for_client(graph, args).to(device)
            model.load_state_dict(runtime.state, strict=True)
            model.load_shared_state(global_shared)
            data = graph.data.to(device)
            eigenvalues = runtime.eigenvalues.to(device)
            eigenvectors = runtime.eigenvectors.to(device)

            current_mean, losses = train_local(
                model,
                data,
                graph.train_mask.to(device),
                eigenvalues,
                eigenvectors,
                global_consensus,
                args,
            )
            val = evaluate(
                model,
                data,
                graph.val_mask.to(device),
                eigenvalues,
                eigenvectors,
            )
            test = evaluate(
                model,
                data,
                graph.test_mask.to(device),
                eigenvalues,
                eigenvectors,
            )

            runtime.state = cpu_state(model)
            runtime.current_mean = current_mean
            shared_uploads.append(model.shared_state())
            means.append(current_mean)
            weights.append(float(graph.train_count))

            row: Dict[str, object] = {
                "round": int(round_index),
                "client_id": int(graph.client_id),
                "dataset": graph.dataset_name,
                "method": "fedssp_xn_adapted",
                "homophily": float(graph.homophily),
                "train_count": int(graph.train_mask.sum()),
                "val_count": int(graph.val_mask.sum()),
                "test_count": int(graph.test_mask.sum()),
                "val_macro_f1": float(val["macro_f1"]),
                "val_accuracy": float(val["accuracy"]),
                "val_loss": float(val["loss"]),
                "test_macro_f1": float(test["macro_f1"]),
                "test_accuracy": float(test["accuracy"]),
                "test_loss": float(test["loss"]),
                "shared_parameter_count": int(parameter_counts["shared"]),
                "mandatory_private_shell_params": int(
                    model.parameter_counts()["mandatory_private_shell"]
                ),
                "method_private_parameter_count": int(
                    model.parameter_counts()["method_private"]
                ),
                "private_parameter_count": int(
                    model.parameter_counts()["private"]
                ),
                "eigen_rank": int(runtime.eigenvalues.numel()),
            }
            append_csv(clients_path, row)
            round_rows.append(row)
            append_csv(
                diagnostics_path,
                {
                    "round": int(round_index),
                    "client_id": int(graph.client_id),
                    "dataset": graph.dataset_name,
                    "task_loss": losses["task_loss"],
                    "consensus_loss": losses["consensus_loss"],
                    "total_loss": losses["total_loss"],
                    "current_mean_l2": float(torch.linalg.vector_norm(current_mean)),
                    "global_consensus_l2": float(
                        torch.linalg.vector_norm(global_consensus)
                        if global_consensus is not None
                        else 0.0
                    ),
                },
            )

            model.cpu()
            graph.data = data.cpu()
            del model, data, eigenvalues, eigenvectors
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        global_shared = weighted_average_states(shared_uploads, weights)
        global_consensus = weighted_average_vectors(means, weights)

        val_values = [float(row["val_macro_f1"]) for row in round_rows]
        test_values = [float(row["test_macro_f1"]) for row in round_rows]
        summary = {
            "round": int(round_index),
            "mean_val_macro_f1": mean(val_values),
            "mean_test_macro_f1": mean(test_values),
            "worst_test_macro_f1": min(test_values),
            "mean_test_accuracy": mean(
                float(row["test_accuracy"]) for row in round_rows
            ),
            "mean_homo_test_macro_f1": mean(
                float(row["test_macro_f1"])
                for row in round_rows
                if float(row["homophily"]) >= args.hetero_threshold
            ),
            "mean_hetero_test_macro_f1": mean(
                float(row["test_macro_f1"])
                for row in round_rows
                if float(row["homophily"]) < args.hetero_threshold
            ),
        }
        append_csv(metrics_path, summary)
        print(
            f"round={round_index:03d} val_f1={summary['mean_val_macro_f1']:.4f} "
            f"test_f1={summary['mean_test_macro_f1']:.4f} "
            f"worst={summary['worst_test_macro_f1']:.4f}"
        )

    completion = {
        "method": "fedssp_xn_adapted",
        "scenario": args.scenario,
        "seed": int(args.seed),
        "rounds": int(args.rounds),
        "shared_parameter_count": int(parameter_counts["shared"]),
        "upload_parameter_count": int(parameter_counts["shared"]),
        "official_reference": "OakleyTan/FedSSP",
    }
    (output / "run_complete.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"[FEDSSP-XN DONE] {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--result-root", default="./results")
    parser.add_argument("--data-root", default="./data/fedsla_xn")
    parser.add_argument(
        "--spectral-cache-root",
        default="./data/fedsla_xn/fedssp_xn_spectra",
    )
    parser.add_argument("--scenario", choices=["mix6", "mix10"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--use-cuda", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--force", type=int, default=0)

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--eigen-rank", type=int, default=64)
    parser.add_argument("--edge-chunk-size", type=int, default=65536)
    parser.add_argument(
        "--spectrum-mode", choices=["low", "balanced"], default="balanced"
    )
    parser.add_argument(
        "--gain-activation", choices=["none", "tanh"], default="none"
    )

    # Official FedSSP defaults used in the user's earlier strict comparison.
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--local-lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--tau-weight", type=float, default=100.0)
    parser.add_argument("--momentum", type=float, default=0.5)

    parser.add_argument("--train-ratio", type=float, default=0.30)
    parser.add_argument("--calibration-ratio", type=float, default=0.10)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.40)
    parser.add_argument("--hetero-threshold", type=float, default=0.50)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    arguments.use_cuda = bool(arguments.use_cuda)
    arguments.force = bool(arguments.force)
    run(arguments)
