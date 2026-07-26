#!/usr/bin/env python3
"""pFedGraph-Core for FedSLA-XN cross-network node classification.

Cross-network adaptation
------------------------
- Input encoder and classifier head stay private.
- Only the same-shaped Chebyshev propagation core is uploaded.
- The server infers a client collaboration graph using uploaded core
  similarities and local training sample counts.
- Each client receives one personalized aggregated core.
- The private semantic shell is never aggregated.
- No labels, calibration metrics, validation metrics, or test metrics enter
  collaboration-graph inference.

The paper-faithful client objective is:
    task_loss - 0.5 * lambda * cosine(local_core, incoming_aggregate_core)

At alpha=0 and lambda=0 this implementation exactly degenerates to the frozen
Shared-Cheb/FedAvg-Core protocol.
"""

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

from scripts.pfedgraph_core_utils import (  # noqa: E402
    TensorState,
    build_personalized_aggregates,
    clone_state,
    cosine_similarity_matrix,
    graph_row_statistics,
    infer_collaboration_graph,
    state_vectors,
)


def load_base_runner():
    spec = importlib.util.spec_from_file_location(
        "_pfedgraph_frozen_fedsla_xn",
        BASE_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_base_runner()


@dataclass
class PFedGraphRuntimeClient:
    graph: object
    state: TensorState
    incoming_core_state: TensorState


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def arithmetic_mean(values: Iterable[float]) -> float:
    resolved = list(values)
    return float(sum(resolved) / len(resolved)) if resolved else 0.0


def count_state_parameters(
    state: Mapping[str, torch.Tensor],
) -> int:
    return int(sum(int(value.numel()) for value in state.values()))


def count_private_shell_parameters(
    model: torch.nn.Module,
) -> int:
    shared_prefix = getattr(model, "SHARED_PREFIX", "shared_layers.")
    return int(
        sum(
            int(parameter.numel())
            for name, parameter in model.named_parameters()
            if not name.startswith(shared_prefix)
        )
    )


def shared_named_parameters(
    model: torch.nn.Module,
) -> Dict[str, torch.nn.Parameter]:
    shared_prefix = getattr(model, "SHARED_PREFIX", "shared_layers.")
    adapter_token = getattr(model, "ADAPTER_TOKEN", ".private_adapter.")
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.startswith(shared_prefix)
        and adapter_token not in name
    }
    if not parameters:
        raise RuntimeError("No differentiable shared-core parameters found")
    return parameters


def flatten_shared_parameters(
    model: torch.nn.Module,
) -> torch.Tensor:
    parameters = shared_named_parameters(model)
    return torch.cat(
        [
            parameters[name].reshape(-1)
            for name in sorted(parameters)
        ],
        dim=0,
    )


def flatten_anchor_state(
    anchor: Mapping[str, torch.Tensor],
    model: torch.nn.Module,
) -> torch.Tensor:
    parameters = shared_named_parameters(model)
    if set(parameters) != set(anchor):
        missing = sorted(set(parameters) - set(anchor))
        extra = sorted(set(anchor) - set(parameters))
        raise RuntimeError(
            f"incoming core mismatch: missing={missing}, extra={extra}"
        )
    first = next(iter(parameters.values()))
    return torch.cat(
        [
            anchor[name]
            .detach()
            .to(device=first.device, dtype=first.dtype)
            .reshape(-1)
            for name in sorted(parameters)
        ],
        dim=0,
    )


def train_pfedgraph_core(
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

    # This branch is deliberately the exact frozen Shared-Cheb arithmetic path.
    if args.graph_lambda == 0.0 or round_index == 0:
        base.train_base(
            model,
            data,
            train_mask,
            args,
        )
        return {
            "mean_train_task_loss": float("nan"),
            "mean_train_core_cosine": float("nan"),
            "mean_train_similarity_reward": 0.0,
            "mean_train_total_loss": float("nan"),
        }

    model.set_train_scope("base")
    model.train()
    trainable = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(
        trainable,
        lr=args.local_lr,
        weight_decay=args.weight_decay,
    )
    anchor_vector = flatten_anchor_state(
        incoming_core_state,
        model,
    )

    task_losses: List[float] = []
    cosines: List[float] = []
    rewards: List[float] = []
    total_losses: List[float] = []

    try:
        for _ in range(args.local_epochs):
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(
                data,
                gamma=0.0,
                effective_rank=0,
            )
            task_loss = F.cross_entropy(
                logits[train_mask],
                data.y[train_mask],
            )
            current_vector = flatten_shared_parameters(model)
            cosine = F.cosine_similarity(
                current_vector.unsqueeze(0),
                anchor_vector.unsqueeze(0),
                dim=1,
                eps=1e-12,
            ).squeeze(0)
            similarity_reward = (
                0.5 * args.graph_lambda * cosine
            )
            total_loss = task_loss - similarity_reward
            total_loss.backward()
            optimizer.step()

            task_losses.append(float(task_loss.detach().cpu()))
            cosines.append(float(cosine.detach().cpu()))
            rewards.append(
                float(similarity_reward.detach().cpu())
            )
            total_losses.append(float(total_loss.detach().cpu()))
    finally:
        model.set_train_scope("all")

    return {
        "mean_train_task_loss": arithmetic_mean(task_losses),
        "mean_train_core_cosine": arithmetic_mean(cosines),
        "mean_train_similarity_reward": arithmetic_mean(rewards),
        "mean_train_total_loss": arithmetic_mean(total_losses),
    }


def initialize_runtime_clients(
    graphs: Sequence,
    args: argparse.Namespace,
) -> Tuple[
    List[PFedGraphRuntimeClient],
    TensorState,
]:
    original_method = args.method
    args.method = "shared"
    try:
        base_clients, shared_state = (
            base.initialize_runtime_clients(graphs, args)
        )
    finally:
        args.method = original_method

    if shared_state is None:
        raise RuntimeError("pFedGraph-Core requires a shared core")
    clients = [
        PFedGraphRuntimeClient(
            graph=runtime.graph,
            state=clone_state(runtime.state),
            incoming_core_state=clone_state(shared_state),
        )
        for runtime in base_clients
    ]
    return clients, clone_state(shared_state)


def prepare_output(args: argparse.Namespace) -> Path:
    output = Path(args.result_root) / args.exp_name
    if output.exists():
        if args.force:
            shutil.rmtree(output)
        elif (
            (output / "metrics.csv").is_file()
            and (output / "client_metrics.csv").is_file()
            and (output / "collaboration_graph.csv").is_file()
            and (output / "run_complete.json").is_file()
        ):
            raise FileExistsError(
                f"Complete output exists: {output}. "
                "Use --force 1 to overwrite."
            )
        else:
            raise RuntimeError(
                f"Incomplete output exists: {output}. "
                "Use --force 1 or remove it."
            )
    output.mkdir(parents=True, exist_ok=False)
    return output


def run(args: argparse.Namespace) -> None:
    args.method = "pfedgraph"
    if args.graph_alpha < 0.0:
        raise ValueError("--graph-alpha must be non-negative")

    base.seed_everything(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}"
        if args.use_cuda and torch.cuda.is_available()
        else "cpu"
    )
    output = prepare_output(args)
    (output / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True),
        encoding="utf-8",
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
    base.save_split_manifest(
        graphs,
        output / "split_manifest.json",
    )
    clients, initial_shared_state = initialize_runtime_clients(
        graphs,
        args,
    )

    client_csv = output / "client_metrics.csv"
    metrics_csv = output / "metrics.csv"
    graph_csv = output / "collaboration_graph.csv"

    shared_core_params = count_state_parameters(
        initial_shared_state
    )
    upload_bytes_fp32 = shared_core_params * 4
    sample_counts = [
        float(runtime.graph.train_count)
        for runtime in clients
    ]
    prior = torch.tensor(
        sample_counts,
        dtype=torch.float64,
    )
    prior = prior / prior.sum()
    previous_graph = prior.unsqueeze(0).repeat(
        len(clients),
        1,
    )
    cumulative_upload_params = 0
    cumulative_download_params = 0

    print("=" * 78)
    print("pFedGraph-Core for FedSLA-XN")
    print(
        f"scenario={args.scenario} seed={args.seed} "
        f"alpha={args.graph_alpha:g} "
        f"lambda={args.graph_lambda:g} "
        f"similarity={args.similarity_source}"
    )
    print(
        f"device={device} rounds={args.rounds} "
        f"clients={len(clients)} "
        f"shared_core_params={shared_core_params}"
    )
    for runtime in clients:
        graph = runtime.graph
        print(
            f"client={graph.client_id} "
            f"dataset={graph.dataset_name} "
            f"nodes={graph.data.num_nodes} "
            f"edges={graph.data.edge_index.size(1)} "
            f"features={graph.num_features} "
            f"classes={graph.num_classes} "
            f"homophily={graph.homophily:.4f}"
        )
    print("=" * 78)

    for round_index in range(args.rounds):
        uploads: List[TensorState] = []
        incoming_snapshots: List[TensorState] = []
        round_rows: List[Dict[str, object]] = []
        train_stats_rows: List[Dict[str, float]] = []

        for runtime in clients:
            graph = runtime.graph
            construction_seed = (
                args.seed * 100003
                + round_index * 1009
                + graph.client_id * 17
                + 53
            )
            base.seed_everything(construction_seed)
            model = base.model_for_client(
                graph,
                args,
                "none",
            ).to(device)
            model.load_state_dict(runtime.state, strict=True)
            model.load_shared_state(
                runtime.incoming_core_state
            )
            incoming_snapshots.append(
                clone_state(runtime.incoming_core_state)
            )
            incoming_digest = base.tensor_state_digest(
                runtime.incoming_core_state
            )

            training_seed = (
                args.seed * 10_000_019
                + round_index * 100_003
                + graph.client_id * 1_009
                + 701
            )
            base.seed_everything(training_seed)

            data = graph.data.to(device)
            train_mask = graph.train_mask.to(device)
            calibration_mask = graph.calibration_mask.to(device)
            val_mask = graph.val_mask.to(device)
            test_mask = graph.test_mask.to(device)

            train_stats = train_pfedgraph_core(
                model,
                data,
                train_mask,
                runtime.incoming_core_state,
                args,
                round_index=round_index,
            )
            train_stats_rows.append(train_stats)

            calibration = base.evaluate_candidate(
                model,
                data,
                calibration_mask,
                gamma=0.0,
                rank=0,
            )
            val = base.evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=0.0,
                rank=0,
            )
            test = base.evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=0.0,
                rank=0,
            )

            full_state = base.cpu_state(model)
            upload_state = model.shared_state()
            upload_digest = base.tensor_state_digest(
                upload_state
            )
            private_shell_params = (
                count_private_shell_parameters(model)
            )

            runtime.state = full_state
            uploads.append(upload_state)

            row: Dict[str, object] = {
                "round": int(round_index),
                "client_id": int(graph.client_id),
                "dataset": str(graph.dataset_name),
                "scenario": str(args.scenario),
                "seed": int(args.seed),
                "method": "pfedgraph",
                "graph_alpha": float(args.graph_alpha),
                "graph_lambda": float(args.graph_lambda),
                "similarity_source": str(
                    args.similarity_source
                ),
                "homophily": float(graph.homophily),
                "heterophily": float(graph.heterophily),
                "label_high_frequency_ratio": float(
                    graph.label_high_frequency_ratio
                ),
                "train_count": int(graph.train_mask.sum()),
                "calibration_count": int(
                    graph.calibration_mask.sum()
                ),
                "val_count": int(graph.val_mask.sum()),
                "test_count": int(graph.test_mask.sum()),
                "selected_rank": 0,
                "selected_gamma": 0.0,
                "effective_adapter_params": 0,
                "personalized_core_params": int(
                    shared_core_params
                ),
                "private_shell_params": int(
                    private_shell_params
                ),
                "shared_core_params": int(
                    shared_core_params
                ),
                "upload_params": int(shared_core_params),
                "download_params": int(shared_core_params),
                "upload_bytes_fp32": int(upload_bytes_fp32),
                "download_bytes_fp32": int(
                    upload_bytes_fp32
                ),
                "base_training_seed": int(training_seed),
                "incoming_core_digest": str(
                    incoming_digest
                ),
                "shared_upload_digest": str(
                    upload_digest
                ),
                "mean_train_task_loss": float(
                    train_stats[
                        "mean_train_task_loss"
                    ]
                ),
                "mean_train_core_cosine": float(
                    train_stats[
                        "mean_train_core_cosine"
                    ]
                ),
                "mean_train_similarity_reward": float(
                    train_stats[
                        "mean_train_similarity_reward"
                    ]
                ),
                "mean_train_total_loss": float(
                    train_stats[
                        "mean_train_total_loss"
                    ]
                ),
                "calibration_macro_f1": float(
                    calibration["macro_f1"]
                ),
                "calibration_loss": float(
                    calibration["loss"]
                ),
                "paired_mean_gain": 0.0,
                "paired_lcb": float("nan"),
                "base_val_macro_f1": float(
                    val["macro_f1"]
                ),
                "val_macro_f1": float(val["macro_f1"]),
                "val_macro_f1_gain": 0.0,
                "base_test_macro_f1": float(
                    test["macro_f1"]
                ),
                "test_macro_f1": float(
                    test["macro_f1"]
                ),
                "test_macro_f1_gain": 0.0,
                "base_test_accuracy": float(
                    test["accuracy"]
                ),
                "test_accuracy": float(
                    test["accuracy"]
                ),
                "candidate_metrics": "[]",
            }
            append_csv(client_csv, row)
            round_rows.append(row)

            if (
                os.environ.get(
                    "XN_SAVE_PFEDGRAPH_STATES",
                    "0",
                )
                == "1"
            ):
                state_dir = output / "pfedgraph_states"
                state_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                torch.save(
                    {
                        "round": int(round_index),
                        "client_id": int(graph.client_id),
                        "incoming_core_state": (
                            incoming_snapshots[-1]
                        ),
                        "full_state": full_state,
                        "shared_upload_state": upload_state,
                    },
                    state_dir
                    / (
                        f"round_{round_index:03d}_"
                        f"client_{graph.client_id:03d}.pt"
                    ),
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
        collaboration_graph, sample_prior = (
            infer_collaboration_graph(
                similarity,
                sample_counts,
                alpha=args.graph_alpha,
            )
        )
        personalized_aggregates = (
            build_personalized_aggregates(
                uploads,
                collaboration_graph,
                raw_sample_counts_for_alpha_zero=(
                    sample_counts
                ),
                alpha=args.graph_alpha,
            )
        )

        route_rows: List[Dict[str, float]] = []
        for target, runtime in enumerate(clients):
            stats = graph_row_statistics(
                collaboration_graph,
                similarity,
                target=target,
                previous_weights=previous_graph,
            )
            route_rows.append(stats)
            for source, source_runtime in enumerate(clients):
                append_csv(
                    graph_csv,
                    {
                        "round": int(round_index),
                        "scenario": str(args.scenario),
                        "seed": int(args.seed),
                        "graph_alpha": float(
                            args.graph_alpha
                        ),
                        "graph_lambda": float(
                            args.graph_lambda
                        ),
                        "similarity_source": str(
                            args.similarity_source
                        ),
                        "target_client_id": int(target),
                        "target_dataset": str(
                            runtime.graph.dataset_name
                        ),
                        "target_homophily": float(
                            runtime.graph.homophily
                        ),
                        "source_client_id": int(source),
                        "source_dataset": str(
                            source_runtime.graph.dataset_name
                        ),
                        "source_homophily": float(
                            source_runtime.graph.homophily
                        ),
                        "sample_prior": float(
                            sample_prior[source]
                        ),
                        "similarity": float(
                            similarity[target, source]
                        ),
                        "weight": float(
                            collaboration_graph[
                                target,
                                source,
                            ]
                        ),
                        "is_self": int(target == source),
                        "same_homophily_regime": int(
                            (
                                runtime.graph.homophily
                                < args.hetero_threshold
                            )
                            == (
                                source_runtime.graph.homophily
                                < args.hetero_threshold
                            )
                        ),
                    },
                )
            runtime.incoming_core_state = clone_state(
                personalized_aggregates[target]
            )

        previous_graph = collaboration_graph.clone()

        round_upload_params = (
            shared_core_params * len(clients)
        )
        round_download_params = (
            shared_core_params * len(clients)
        )
        cumulative_upload_params += round_upload_params
        cumulative_download_params += round_download_params

        val_values = [
            float(row["val_macro_f1"])
            for row in round_rows
        ]
        test_values = [
            float(row["test_macro_f1"])
            for row in round_rows
        ]
        hetero_rows = [
            row
            for row in round_rows
            if float(row["homophily"])
            < args.hetero_threshold
        ]
        homo_rows = [
            row
            for row in round_rows
            if float(row["homophily"])
            >= args.hetero_threshold
        ]

        summary: Dict[str, object] = {
            "round": int(round_index),
            "scenario": str(args.scenario),
            "seed": int(args.seed),
            "method": "pfedgraph",
            "graph_alpha": float(args.graph_alpha),
            "graph_lambda": float(args.graph_lambda),
            "similarity_source": str(
                args.similarity_source
            ),
            "mean_val_macro_f1": arithmetic_mean(
                val_values
            ),
            "mean_test_macro_f1": arithmetic_mean(
                test_values
            ),
            "worst_test_macro_f1": min(test_values),
            "mean_hetero_test_macro_f1": (
                arithmetic_mean(
                    float(row["test_macro_f1"])
                    for row in hetero_rows
                )
            ),
            "mean_homo_test_macro_f1": (
                arithmetic_mean(
                    float(row["test_macro_f1"])
                    for row in homo_rows
                )
            ),
            "activation_rate": 1.0,
            "mean_selected_gamma": 0.0,
            "mean_selected_rank": 0.0,
            "mean_client_test_gain": 0.0,
            "negative_transfer_rate": 0.0,
            "mean_train_task_loss": arithmetic_mean(
                float(row["mean_train_task_loss"])
                for row in train_stats_rows
                if not math.isnan(
                    float(row["mean_train_task_loss"])
                )
            ),
            "mean_train_core_cosine": arithmetic_mean(
                float(row["mean_train_core_cosine"])
                for row in train_stats_rows
                if not math.isnan(
                    float(row["mean_train_core_cosine"])
                )
            ),
            "mean_train_similarity_reward": (
                arithmetic_mean(
                    float(
                        row[
                            "mean_train_similarity_reward"
                        ]
                    )
                    for row in train_stats_rows
                )
            ),
            "mean_train_total_loss": arithmetic_mean(
                float(row["mean_train_total_loss"])
                for row in train_stats_rows
                if not math.isnan(
                    float(row["mean_train_total_loss"])
                )
            ),
            "mean_self_weight": arithmetic_mean(
                row["self_weight"] for row in route_rows
            ),
            "mean_max_weight": arithmetic_mean(
                row["max_weight"] for row in route_rows
            ),
            "mean_off_diagonal_mass": (
                arithmetic_mean(
                    row["off_diagonal_mass"]
                    for row in route_rows
                )
            ),
            "mean_route_entropy": arithmetic_mean(
                row["normalized_entropy"]
                for row in route_rows
            ),
            "mean_effective_neighbors": (
                arithmetic_mean(
                    row["effective_neighbors"]
                    for row in route_rows
                )
            ),
            "mean_weighted_similarity": (
                arithmetic_mean(
                    row["weighted_similarity"]
                    for row in route_rows
                )
            ),
            "mean_route_l1_change": (
                arithmetic_mean(
                    row["route_l1_change"]
                    for row in route_rows
                )
            ),
            "mean_positive_edge_count": (
                arithmetic_mean(
                    row["positive_edge_count"]
                    for row in route_rows
                )
            ),
            "personalized_core_params": int(
                shared_core_params
            ),
            "shared_core_params": int(
                shared_core_params
            ),
            "round_upload_params": int(
                round_upload_params
            ),
            "round_download_params": int(
                round_download_params
            ),
            "cumulative_upload_params": int(
                cumulative_upload_params
            ),
            "cumulative_download_params": int(
                cumulative_download_params
            ),
        }
        append_csv(metrics_csv, summary)

        print(
            f"round={round_index:03d} "
            f"val_f1="
            f"{float(summary['mean_val_macro_f1']):.4f} "
            f"test_f1="
            f"{float(summary['mean_test_macro_f1']):.4f} "
            f"worst="
            f"{float(summary['worst_test_macro_f1']):.4f} "
            f"self="
            f"{float(summary['mean_self_weight']):.3f} "
            f"neff="
            f"{float(summary['mean_effective_neighbors']):.2f}"
        )

    completion = {
        "status": "PASS",
        "method": "pfedgraph",
        "scenario": args.scenario,
        "seed": args.seed,
        "rounds": args.rounds,
        "graph_alpha": args.graph_alpha,
        "graph_lambda": args.graph_lambda,
        "similarity_source": args.similarity_source,
        "shared_core_params": shared_core_params,
        "personalized_core_params": shared_core_params,
        "output": str(output),
    }
    (output / "run_complete.json").write_text(
        json.dumps(
            completion,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"[DONE] {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", required=True)
    parser.add_argument(
        "--result-root",
        default="./results",
    )
    parser.add_argument(
        "--data-root",
        default="./data/fedsla_xn",
    )
    parser.add_argument(
        "--scenario",
        choices=[
            "webkb3",
            "twitch6",
            "mix6",
            "mix10",
        ],
        required=True,
    )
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
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4,
    )
    parser.add_argument("--adapter-rank", type=int, default=1)

    parser.add_argument(
        "--graph-alpha",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--graph-lambda",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--similarity-source",
        choices=[
            "parameters",
            "delta_initial",
            "delta_incoming",
        ],
        default="delta_initial",
    )

    parser.add_argument("--train-ratio", type=float, default=0.30)
    parser.add_argument(
        "--calibration-ratio",
        type=float,
        default=0.10,
    )
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.40)
    parser.add_argument(
        "--hetero-threshold",
        type=float,
        default=0.50,
    )
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    arguments.use_cuda = bool(arguments.use_cuda)
    arguments.force = bool(arguments.force)
    arguments.method = "pfedgraph"
    run(arguments)
