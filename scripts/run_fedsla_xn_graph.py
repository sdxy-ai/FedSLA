#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = REPO_ROOT / "scripts" / "run_fedsla_xn.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pfedgraph_core_utils import (
    TensorState,
    build_personalized_aggregates,
    clone_state,
    cosine_similarity_matrix,
    graph_row_statistics,
    infer_collaboration_graph,
    state_vectors,
)


def _load_base():
    spec = importlib.util.spec_from_file_location("_fedsla_xn_graph_base", BASE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = _load_base()


@dataclass
class RuntimeClient:
    graph: object
    state: TensorState
    incoming_core_state: TensorState
    selected_gamma: float = 0.0
    selected_rank: int = 0


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return float(sum(vals) / len(vals)) if vals else 0.0


def count_state_params(state: Mapping[str, torch.Tensor]) -> int:
    return int(sum(int(value.numel()) for value in state.values()))


def count_private_shell_params(model: torch.nn.Module) -> int:
    prefix = getattr(model, "SHARED_PREFIX", "shared_layers.")
    return int(sum(
        int(parameter.numel())
        for name, parameter in model.named_parameters()
        if not name.startswith(prefix)
    ))


def shared_named_parameters(model: torch.nn.Module) -> Dict[str, torch.nn.Parameter]:
    prefix = getattr(model, "SHARED_PREFIX", "shared_layers.")
    adapter_token = getattr(model, "ADAPTER_TOKEN", ".private_adapter.")
    result = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.startswith(prefix) and adapter_token not in name
    }
    if not result:
        raise RuntimeError("No shared-core parameters found")
    return result


def flatten_shared_parameters(model: torch.nn.Module) -> torch.Tensor:
    parameters = shared_named_parameters(model)
    return torch.cat([parameters[name].reshape(-1) for name in sorted(parameters)], dim=0)


def flatten_anchor_state(anchor: Mapping[str, torch.Tensor], model: torch.nn.Module) -> torch.Tensor:
    parameters = shared_named_parameters(model)
    if set(parameters) != set(anchor):
        raise RuntimeError(
            "Incoming-core state mismatch: "
            f"missing={sorted(set(parameters)-set(anchor))}, "
            f"extra={sorted(set(anchor)-set(parameters))}"
        )
    first = next(iter(parameters.values()))
    return torch.cat([
        anchor[name].detach().to(device=first.device, dtype=first.dtype).reshape(-1)
        for name in sorted(parameters)
    ], dim=0)


def train_graph_regularized_base(
    model: torch.nn.Module,
    data,
    train_mask: torch.Tensor,
    incoming_core_state: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    *,
    round_index: int,
) -> Dict[str, float]:
    if args.graph_lambda < 0.0:
        raise ValueError("--graph-lambda must be non-negative")

    # Exact degeneration to the frozen FedSLA-XN base stage.
    if args.graph_lambda == 0.0 or round_index == 0:
        base.train_base(model, data, train_mask, args)
        return {
            "mean_train_task_loss": float("nan"),
            "mean_train_core_cosine": float("nan"),
            "mean_train_similarity_reward": 0.0,
            "mean_train_total_loss": float("nan"),
        }

    model.set_train_scope("base")
    model.train()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.local_lr,
        weight_decay=args.weight_decay,
    )
    anchor = flatten_anchor_state(incoming_core_state, model)
    task_losses: List[float] = []
    cosines: List[float] = []
    rewards: List[float] = []
    total_losses: List[float] = []

    try:
        for _ in range(args.local_epochs):
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(data, gamma=0.0, effective_rank=0)
            task_loss = F.cross_entropy(logits[train_mask], data.y[train_mask])
            current = flatten_shared_parameters(model)
            cosine = F.cosine_similarity(
                current.unsqueeze(0), anchor.unsqueeze(0), dim=1, eps=1e-12
            ).squeeze(0)
            reward = 0.5 * float(args.graph_lambda) * cosine
            total_loss = task_loss - reward
            total_loss.backward()
            optimizer.step()
            task_losses.append(float(task_loss.detach().cpu()))
            cosines.append(float(cosine.detach().cpu()))
            rewards.append(float(reward.detach().cpu()))
            total_losses.append(float(total_loss.detach().cpu()))
    finally:
        model.set_train_scope("all")

    return {
        "mean_train_task_loss": mean(task_losses),
        "mean_train_core_cosine": mean(cosines),
        "mean_train_similarity_reward": mean(rewards),
        "mean_train_total_loss": mean(total_losses),
    }


def initialize_runtime_clients(graphs: Sequence, args: argparse.Namespace) -> Tuple[List[RuntimeClient], TensorState]:
    original_method = getattr(args, "method", None)
    args.method = "always" if args.adapter_enabled else "shared"
    try:
        clients, shared_state = base.initialize_runtime_clients(graphs, args)
    finally:
        args.method = original_method
    if shared_state is None:
        raise RuntimeError("Missing initial shared state")
    return [
        RuntimeClient(
            graph=runtime.graph,
            state=clone_state(runtime.state),
            incoming_core_state=clone_state(shared_state),
        )
        for runtime in clients
    ], clone_state(shared_state)


def prepare_output(args: argparse.Namespace) -> Path:
    output = Path(args.result_root) / args.exp_name
    if output.exists():
        if args.force:
            shutil.rmtree(output)
        elif all((output / name).is_file() for name in [
            "metrics.csv", "client_metrics.csv", "collaboration_graph.csv", "run_complete.json"
        ]):
            raise FileExistsError(f"Complete output exists: {output}")
        else:
            raise RuntimeError(f"Incomplete output exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    return output


def fixed_personalization(model, data, calibration_mask, args):
    base_metrics = base.evaluate_candidate(model, data, calibration_mask, gamma=0.0, rank=0)
    if not args.adapter_enabled:
        record = {
            "rank": 0.0,
            "gamma": 0.0,
            "calibration_loss": float(base_metrics["loss"]),
            "calibration_macro_f1": float(base_metrics["macro_f1"]),
            "paired_mean_gain": 0.0,
            "paired_lcb": float("nan"),
        }
        return 0, 0.0, record, []
    selected = base.evaluate_candidate(
        model,
        data,
        calibration_mask,
        gamma=args.adapter_gamma,
        rank=args.adapter_rank,
    )
    record = {
        "rank": float(args.adapter_rank),
        "gamma": float(args.adapter_gamma),
        "calibration_loss": float(selected["loss"]),
        "calibration_macro_f1": float(selected["macro_f1"]),
        "paired_mean_gain": float(base_metrics["loss"] - selected["loss"]),
        "paired_lcb": float("nan"),
    }
    return args.adapter_rank, args.adapter_gamma, record, [record]


def run(args: argparse.Namespace) -> None:
    args.method = "fedsla_xn_graph"
    if args.graph_alpha < 0.0:
        raise ValueError("--graph-alpha must be non-negative")
    if args.adapter_enabled and args.adapter_rank <= 0:
        raise ValueError("--adapter-rank must be positive")
    if not 0.0 <= args.adapter_gamma <= 1.0:
        raise ValueError("--adapter-gamma must be in [0,1]")

    base.seed_everything(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}" if args.use_cuda and torch.cuda.is_available() else "cpu"
    )
    output = prepare_output(args)
    (output / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8"
    )

    graphs = base.build_scenario_clients(
        args.scenario,
        data_root=args.data_root,
        seed=args.seed,
        train_ratio=args.train_ratio,
        calibration_ratio=args.calibration_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    base.save_split_manifest(graphs, output / "split_manifest.json")
    clients, initial_shared_state = initialize_runtime_clients(graphs, args)

    core_params = count_state_params(initial_shared_state)
    train_counts = [float(runtime.graph.train_count) for runtime in clients]
    sample_prior = torch.tensor(train_counts, dtype=torch.float64)
    sample_prior = sample_prior / sample_prior.sum()
    previous_graph = sample_prior.unsqueeze(0).repeat(len(clients), 1)

    client_csv = output / "client_metrics.csv"
    metrics_csv = output / "metrics.csv"
    route_csv = output / "collaboration_graph.csv"
    cumulative_upload_params = 0
    cumulative_download_params = 0

    print("=" * 80)
    print("FedSLA-XN + pFedGraph collaboration")
    print(
        f"scenario={args.scenario} seed={args.seed} alpha={args.graph_alpha:g} "
        f"lambda={args.graph_lambda:g} adapter={int(args.adapter_enabled)} "
        f"rank={args.adapter_rank} gamma={args.adapter_gamma:g}"
    )
    print(f"device={device} rounds={args.rounds} clients={len(clients)} core={core_params}")
    print("=" * 80)

    for round_index in range(args.rounds):
        uploads: List[TensorState] = []
        incoming_snapshots: List[TensorState] = []
        round_rows: List[Dict[str, object]] = []
        train_stats_rows: List[Dict[str, float]] = []

        for runtime in clients:
            graph = runtime.graph
            construction_seed = (
                args.seed * 100003 + round_index * 1009 + graph.client_id * 17 + 53
            )
            base.seed_everything(construction_seed)
            model = base.model_for_client(
                graph, args, "lowrank" if args.adapter_enabled else "none"
            ).to(device)
            model.load_state_dict(runtime.state, strict=True)
            model.load_shared_state(runtime.incoming_core_state)
            incoming_snapshot = clone_state(runtime.incoming_core_state)
            incoming_snapshots.append(incoming_snapshot)

            base_training_seed = (
                args.seed * 10_000_019
                + round_index * 100_003
                + graph.client_id * 1_009
                + 701
            )
            base.seed_everything(base_training_seed)
            data = graph.data.to(device)
            train_mask = graph.train_mask.to(device)
            calibration_mask = graph.calibration_mask.to(device)
            val_mask = graph.val_mask.to(device)
            test_mask = graph.test_mask.to(device)

            train_stats = train_graph_regularized_base(
                model,
                data,
                train_mask,
                runtime.incoming_core_state,
                args,
                round_index=round_index,
            )
            train_stats_rows.append(train_stats)
            shared_after_base = model.shared_state()

            if args.adapter_enabled:
                base.seed_everything(base_training_seed + 5_000_003)
                base.train_adapter(model, data, train_mask, args)

            selected_rank, selected_gamma, selected_record, candidates = fixed_personalization(
                model, data, calibration_mask, args
            )
            base_val = base.evaluate_candidate(model, data, val_mask, gamma=0.0, rank=0)
            selected_val = base.evaluate_candidate(
                model, data, val_mask, gamma=selected_gamma, rank=selected_rank
            )
            base_test = base.evaluate_candidate(model, data, test_mask, gamma=0.0, rank=0)
            selected_test = base.evaluate_candidate(
                model, data, test_mask, gamma=selected_gamma, rank=selected_rank
            )

            runtime.state = base.cpu_state(model)
            runtime.selected_gamma = float(selected_gamma)
            runtime.selected_rank = int(selected_rank)
            uploads.append(shared_after_base)
            adapter_params = int(model.effective_adapter_parameter_count(selected_rank))

            row: Dict[str, object] = {
                "round": int(round_index),
                "client_id": int(graph.client_id),
                "dataset": str(graph.dataset_name),
                "scenario": str(args.scenario),
                "seed": int(args.seed),
                "method": "fedsla_xn_graph",
                "graph_alpha": float(args.graph_alpha),
                "graph_lambda": float(args.graph_lambda),
                "similarity_source": str(args.similarity_source),
                "adapter_enabled": int(args.adapter_enabled),
                "adapter_rank": int(args.adapter_rank),
                "adapter_gamma": float(args.adapter_gamma),
                "homophily": float(graph.homophily),
                "heterophily": float(graph.heterophily),
                "label_high_frequency_ratio": float(graph.label_high_frequency_ratio),
                "train_count": int(graph.train_mask.sum()),
                "calibration_count": int(graph.calibration_mask.sum()),
                "val_count": int(graph.val_mask.sum()),
                "test_count": int(graph.test_mask.sum()),
                "selected_rank": int(selected_rank),
                "selected_gamma": float(selected_gamma),
                "effective_adapter_params": adapter_params,
                "private_trainable_adapter_params": adapter_params,
                "personalized_core_params": int(core_params),
                "shared_core_params": int(core_params),
                "private_shell_params": int(count_private_shell_params(model)),
                "upload_params": int(core_params),
                "download_params": int(core_params),
                "base_training_seed": int(base_training_seed),
                "incoming_core_digest": str(base.tensor_state_digest(incoming_snapshot)),
                "shared_upload_digest": str(base.tensor_state_digest(shared_after_base)),
                **train_stats,
                "calibration_macro_f1": float(selected_record["calibration_macro_f1"]),
                "calibration_loss": float(selected_record["calibration_loss"]),
                "paired_mean_gain": float(selected_record.get("paired_mean_gain", 0.0)),
                "paired_lcb": float("nan"),
                "base_val_macro_f1": float(base_val["macro_f1"]),
                "val_macro_f1": float(selected_val["macro_f1"]),
                "val_macro_f1_gain": float(selected_val["macro_f1"] - base_val["macro_f1"]),
                "base_test_macro_f1": float(base_test["macro_f1"]),
                "test_macro_f1": float(selected_test["macro_f1"]),
                "test_macro_f1_gain": float(selected_test["macro_f1"] - base_test["macro_f1"]),
                "base_test_accuracy": float(base_test["accuracy"]),
                "test_accuracy": float(selected_test["accuracy"]),
                "candidate_metrics": json.dumps(candidates, sort_keys=True, separators=(",", ":"), allow_nan=True),
            }
            append_csv(client_csv, row)
            round_rows.append(row)

            if os.environ.get("XN_SAVE_GRAPH_STATES", "0") == "1":
                state_dir = output / "graph_states"
                state_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "round": int(round_index),
                        "client_id": int(graph.client_id),
                        "incoming_core_state": incoming_snapshot,
                        "full_state": runtime.state,
                        "shared_upload_state": shared_after_base,
                    },
                    state_dir / f"round_{round_index:03d}_client_{graph.client_id:03d}.pt",
                )

            model.cpu()
            graph.data = data.cpu()
            del model, data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        vectors = state_vectors(
            uploads,
            similarity_source=args.similarity_source,
            initial_state=initial_shared_state,
            incoming_states=incoming_snapshots,
        )
        similarity = cosine_similarity_matrix(vectors)
        collaboration_graph, sample_prior = infer_collaboration_graph(
            similarity, train_counts, alpha=args.graph_alpha
        )
        aggregates = build_personalized_aggregates(
            uploads,
            collaboration_graph,
            raw_sample_counts_for_alpha_zero=train_counts,
            alpha=args.graph_alpha,
        )

        route_stats = []
        for target, runtime in enumerate(clients):
            stats = graph_row_statistics(
                collaboration_graph,
                similarity,
                target=target,
                previous_weights=previous_graph,
            )
            route_stats.append(stats)
            for source, source_runtime in enumerate(clients):
                append_csv(
                    route_csv,
                    {
                        "round": int(round_index),
                        "scenario": str(args.scenario),
                        "seed": int(args.seed),
                        "method": "fedsla_xn_graph",
                        "graph_alpha": float(args.graph_alpha),
                        "graph_lambda": float(args.graph_lambda),
                        "adapter_rank": int(args.adapter_rank),
                        "adapter_gamma": float(args.adapter_gamma),
                        "similarity_source": str(args.similarity_source),
                        "target_client_id": int(target),
                        "target_dataset": str(runtime.graph.dataset_name),
                        "target_homophily": float(runtime.graph.homophily),
                        "source_client_id": int(source),
                        "source_dataset": str(source_runtime.graph.dataset_name),
                        "source_homophily": float(source_runtime.graph.homophily),
                        "sample_prior": float(sample_prior[source]),
                        "similarity": float(similarity[target, source]),
                        "weight": float(collaboration_graph[target, source]),
                        "is_self": int(target == source),
                        "same_homophily_regime": int(
                            (runtime.graph.homophily < args.hetero_threshold)
                            == (source_runtime.graph.homophily < args.hetero_threshold)
                        ),
                    },
                )
            runtime.incoming_core_state = clone_state(aggregates[target])

        previous_graph = collaboration_graph.clone()
        val_values = [float(row["val_macro_f1"]) for row in round_rows]
        test_values = [float(row["test_macro_f1"]) for row in round_rows]
        hetero_rows = [row for row in round_rows if float(row["homophily"]) < args.hetero_threshold]
        homo_rows = [row for row in round_rows if float(row["homophily"]) >= args.hetero_threshold]
        round_upload_params = core_params * len(clients)
        round_download_params = core_params * len(clients)
        cumulative_upload_params += round_upload_params
        cumulative_download_params += round_download_params

        summary = {
            "round": int(round_index),
            "scenario": str(args.scenario),
            "seed": int(args.seed),
            "method": "fedsla_xn_graph",
            "graph_alpha": float(args.graph_alpha),
            "graph_lambda": float(args.graph_lambda),
            "adapter_rank": int(args.adapter_rank),
            "adapter_gamma": float(args.adapter_gamma),
            "similarity_source": str(args.similarity_source),
            "mean_val_macro_f1": mean(val_values),
            "mean_test_macro_f1": mean(test_values),
            "worst_test_macro_f1": min(test_values),
            "mean_hetero_test_macro_f1": mean(float(row["test_macro_f1"]) for row in hetero_rows),
            "mean_homo_test_macro_f1": mean(float(row["test_macro_f1"]) for row in homo_rows),
            "activation_rate": mean(1.0 if int(row["selected_rank"]) > 0 else 0.0 for row in round_rows),
            "mean_selected_gamma": mean(float(row["selected_gamma"]) for row in round_rows),
            "mean_selected_rank": mean(float(row["selected_rank"]) for row in round_rows),
            "mean_client_test_gain": mean(float(row["test_macro_f1_gain"]) for row in round_rows),
            "negative_transfer_rate": mean(
                1.0 if float(row["test_macro_f1_gain"]) < 0.0 else 0.0
                for row in round_rows
                if int(row["selected_rank"]) > 0
            ),
            "mean_train_task_loss": mean(
                float(row["mean_train_task_loss"])
                for row in train_stats_rows
                if not math.isnan(float(row["mean_train_task_loss"]))
            ),
            "mean_train_core_cosine": mean(
                float(row["mean_train_core_cosine"])
                for row in train_stats_rows
                if not math.isnan(float(row["mean_train_core_cosine"]))
            ),
            "mean_train_similarity_reward": mean(float(row["mean_train_similarity_reward"]) for row in train_stats_rows),
            "mean_train_total_loss": mean(
                float(row["mean_train_total_loss"])
                for row in train_stats_rows
                if not math.isnan(float(row["mean_train_total_loss"]))
            ),
            "mean_self_weight": mean(row["self_weight"] for row in route_stats),
            "mean_off_diagonal_mass": mean(row["off_diagonal_mass"] for row in route_stats),
            "mean_route_entropy": mean(row["normalized_entropy"] for row in route_stats),
            "mean_effective_neighbors": mean(row["effective_neighbors"] for row in route_stats),
            "mean_weighted_similarity": mean(row["weighted_similarity"] for row in route_stats),
            "mean_route_l1_change": mean(row["route_l1_change"] for row in route_stats),
            "mean_positive_edge_count": mean(row["positive_edge_count"] for row in route_stats),
            "private_trainable_adapter_params": int(round_rows[0]["private_trainable_adapter_params"]),
            "personalized_core_params": int(core_params),
            "shared_core_params": int(core_params),
            "round_upload_params": int(round_upload_params),
            "round_download_params": int(round_download_params),
            "cumulative_upload_params": int(cumulative_upload_params),
            "cumulative_download_params": int(cumulative_download_params),
        }
        append_csv(metrics_csv, summary)
        print(
            f"round={round_index:03d} val_f1={summary['mean_val_macro_f1']:.4f} "
            f"test_f1={summary['mean_test_macro_f1']:.4f} "
            f"worst={summary['worst_test_macro_f1']:.4f} "
            f"self={summary['mean_self_weight']:.3f} neff={summary['mean_effective_neighbors']:.2f}"
        )

    (output / "run_complete.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "method": "fedsla_xn_graph",
                "scenario": args.scenario,
                "seed": args.seed,
                "rounds": args.rounds,
                "graph_alpha": args.graph_alpha,
                "graph_lambda": args.graph_lambda,
                "similarity_source": args.similarity_source,
                "adapter_enabled": args.adapter_enabled,
                "adapter_rank": args.adapter_rank,
                "adapter_gamma": args.adapter_gamma,
                "shared_core_params": core_params,
                "private_trainable_adapter_params": (
                    args.adapter_rank * args.num_layers * (args.order_count + args.hidden_dim)
                    if args.adapter_enabled else 0
                ),
                "output": str(output),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"[DONE] {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--result-root", default="./results")
    parser.add_argument("--data-root", default="./data/fedsla_xn")
    parser.add_argument("--scenario", choices=["webkb3", "twitch6", "mix6", "mix10"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--use-cuda", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--force", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--order-count", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--local-lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--adapter-enabled", type=int, default=1)
    parser.add_argument("--adapter-rank", type=int, default=1)
    parser.add_argument("--adapter-epochs", type=int, default=2)
    parser.add_argument("--adapter-lr", type=float, default=0.01)
    parser.add_argument("--adapter-weight-decay", type=float, default=1e-4)
    parser.add_argument("--adapter-train-gamma", type=float, default=1.0)
    parser.add_argument("--adapter-gamma", type=float, default=1.0)
    parser.add_argument("--graph-alpha", type=float, default=0.0)
    parser.add_argument("--graph-lambda", type=float, default=0.0)
    parser.add_argument(
        "--similarity-source",
        choices=["parameters", "delta_initial", "delta_incoming"],
        default="delta_initial",
    )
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
    arguments.adapter_enabled = bool(arguments.adapter_enabled)
    # Compatibility fields consumed by the frozen base helpers.
    arguments.method = "fedsla_xn_graph"
    arguments.gamma_candidates = f"0,{arguments.adapter_gamma:g}"
    arguments.rank_candidates = f"0,{arguments.adapter_rank}"
    arguments.rc_delta = 0.05
    arguments.rc_min_gain = 0.0
    arguments.bootstrap_samples = 1000
    arguments.loss_clip = 2.0
    arguments.require_non_degrading_f1 = True
    arguments.f1_tolerance = 0.0
    arguments.fedscope_probe = False
    arguments.fedscope_every = 2
    arguments.fedscope_bands = 8
    arguments.fedscope_degree = 12
    arguments.fedscope_structure_probes = 8
    run(arguments)
