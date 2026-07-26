#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from openfgl.flcore.fedsla_xn import (
    CrossNetworkSpectralGNN,
    build_scenario_clients,
    masked_metrics,
    paired_bootstrap_lcb,
)
from openfgl.flcore.fedsla_xn.data import ClientGraph, save_split_manifest
from openfgl.flcore.fedsla_xn.fedscope_probe import collect_fedscope_probe


TensorState = Dict[str, torch.Tensor]


@dataclass
class RuntimeClient:
    graph: ClientGraph
    state: TensorState
    selected_gamma: float = 0.0
    selected_rank: int = 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def cpu_state(model: torch.nn.Module) -> TensorState:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


ADAPTER_TOKEN = ".private_adapter."


def non_adapter_cpu_state(
    model: torch.nn.Module,
) -> TensorState:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if ADAPTER_TOKEN not in name
    }


def load_non_adapter_state(
    model: torch.nn.Module,
    state: TensorState,
) -> None:
    own = model.state_dict()
    expected = {
        name
        for name in own
        if ADAPTER_TOKEN not in name
    }
    if set(state) != expected:
        missing = sorted(expected - set(state))
        extra = sorted(set(state) - expected)
        raise RuntimeError(
            "non-adapter state mismatch "
            f"missing={missing} extra={extra}"
        )
    with torch.no_grad():
        for name, value in state.items():
            own[name].copy_(
                value.to(
                    device=own[name].device,
                    dtype=own[name].dtype,
                )
            )


def tensor_state_digest(
    state: TensorState,
) -> str:
    hasher = hashlib.sha256()
    for name in sorted(state):
        value = (
            state[name]
            .detach()
            .cpu()
            .contiguous()
        )
        hasher.update(name.encode("utf-8"))
        hasher.update(str(tuple(value.shape)).encode("utf-8"))
        hasher.update(str(value.dtype).encode("utf-8"))
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()[:20]


def weighted_average_states(
    states: Sequence[TensorState],
    weights: Sequence[float],
) -> TensorState:
    if not states:
        raise ValueError("cannot average empty states")
    weight_tensor = torch.tensor(weights, dtype=torch.float64)
    weight_tensor = weight_tensor / weight_tensor.sum().clamp_min(1e-12)
    keys = tuple(states[0].keys())
    if any(tuple(state.keys()) != keys for state in states):
        raise RuntimeError("shared-state keys differ across clients")
    result: TensorState = {}
    for key in keys:
        reference = states[0][key]
        accumulator = torch.zeros_like(reference, dtype=torch.float64)
        for weight, state in zip(weight_tensor.tolist(), states):
            accumulator.add_(state[key].to(torch.float64), alpha=float(weight))
        result[key] = accumulator.to(reference.dtype)
    return result


def model_for_client(
    client: ClientGraph,
    args: argparse.Namespace,
    adapter_mode: str,
) -> CrossNetworkSpectralGNN:
    return CrossNetworkSpectralGNN(
        input_dim=client.num_features,
        hidden_dim=args.hidden_dim,
        output_dim=client.num_classes,
        num_layers=args.num_layers,
        order_count=args.order_count,
        dropout=args.dropout,
        adapter_mode=adapter_mode,
        adapter_rank=args.adapter_rank,
    )


def adapter_mode_for_method(method: str) -> str:
    if method in {"local", "shared"}:
        return "none"
    if method == "oracle":
        return "full"
    if method in {"always", "rc"}:
        return "lowrank"
    raise ValueError(f"unsupported method={method}")


def initialize_runtime_clients(
    graphs: Sequence[ClientGraph],
    args: argparse.Namespace,
) -> Tuple[List[RuntimeClient], Optional[TensorState]]:
    """Create method-independent base initialization.

    Every method first creates a canonical no-adapter model. All non-adapter
    parameters are copied into the method-specific architecture. This prevents
    an optional adapter module from changing private encoder/head or shared
    propagation initialization through RNG consumption.
    """
    adapter_mode = adapter_mode_for_method(args.method)

    seed_everything(args.seed + 700001)
    template = model_for_client(
        graphs[0],
        args,
        "none",
    )
    shared_state = template.shared_state()
    del template

    clients: List[RuntimeClient] = []
    for graph in graphs:
        canonical_seed = (
            args.seed * 100003
            + graph.client_id * 1009
            + 31
        )

        seed_everything(canonical_seed)
        canonical = model_for_client(
            graph,
            args,
            "none",
        )
        canonical.load_shared_state(shared_state)
        canonical_base_state = (
            non_adapter_cpu_state(canonical)
        )
        del canonical

        # Construction seed is intentionally irrelevant because every
        # non-adapter tensor is overwritten from the canonical model.
        seed_everything(canonical_seed + 1)
        model = model_for_client(
            graph,
            args,
            adapter_mode,
        )
        load_non_adapter_state(
            model,
            canonical_base_state,
        )

        clients.append(
            RuntimeClient(
                graph=graph,
                state=cpu_state(model),
            )
        )
        del model

    return (
        clients,
        None
        if args.method == "local"
        else shared_state,
    )


def train_base(
    model: CrossNetworkSpectralGNN,
    data,
    train_mask: torch.Tensor,
    args: argparse.Namespace,
) -> None:
    model.set_train_scope("base")
    model.train()
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(
        parameters,
        lr=args.local_lr,
        weight_decay=args.weight_decay,
    )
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


        if args.method == "fedprox":

            loss = fedprox_loss(
                task_loss,
                model.shared_state(),
                global_shared_state,
                args.fedprox_mu,
            )

        else:

            loss = task_loss
        loss.backward()
        optimizer.step()
    model.set_train_scope("all")


def train_adapter(
    model: CrossNetworkSpectralGNN,
    data,
    train_mask: torch.Tensor,
    args: argparse.Namespace,
) -> None:
    if not model.adapter_parameter_names() or args.adapter_epochs <= 0:
        return
    model.set_train_scope("adapter")
    model.eval()
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(
        parameters,
        lr=args.adapter_lr,
        weight_decay=args.adapter_weight_decay,
    )
    for _ in range(args.adapter_epochs):
        optimizer.zero_grad(set_to_none=True)
        _, logits = model(
            data,
            gamma=args.adapter_train_gamma,
            effective_rank=args.adapter_rank,
        )
        loss = F.cross_entropy(
            logits[train_mask],
            data.y[train_mask],
        )
        loss.backward()
        optimizer.step()
    model.set_train_scope("all")


def evaluate_candidate(
    model: CrossNetworkSpectralGNN,
    data,
    mask: torch.Tensor,
    *,
    gamma: float,
    rank: int,
) -> Dict[str, float]:
    previous = bool(model.training)
    model.eval()
    with torch.no_grad():
        _, logits = model(
            data,
            gamma=gamma,
            effective_rank=rank,
        )
        metrics = masked_metrics(
            logits,
            data.y,
            mask,
        )
    model.train(previous)
    return metrics


def paired_loss_differences(
    model: CrossNetworkSpectralGNN,
    data,
    mask: torch.Tensor,
    *,
    gamma: float,
    rank: int,
) -> torch.Tensor:
    previous = bool(model.training)
    model.eval()
    with torch.no_grad():
        _, base_logits = model(
            data,
            gamma=0.0,
            effective_rank=0,
        )
        _, personalized_logits = model(
            data,
            gamma=gamma,
            effective_rank=rank,
        )
        base_losses = F.cross_entropy(
            base_logits[mask],
            data.y[mask],
            reduction="none",
        )
        personalized_losses = F.cross_entropy(
            personalized_logits[mask],
            data.y[mask],
            reduction="none",
        )
    model.train(previous)
    return (base_losses - personalized_losses).detach().cpu()


def parse_float_candidates(raw: str) -> Tuple[float, ...]:
    values = {0.0}
    for token in str(raw).split(","):
        token = token.strip()
        if token:
            value = float(token)
            if not 0.0 <= value <= 1.0:
                raise ValueError("gamma candidates must be in [0,1]")
            values.add(value)
    return tuple(sorted(values))


def parse_rank_candidates(raw: str, maximum: int) -> Tuple[int, ...]:
    values = {0, int(maximum)}
    for token in str(raw).split(","):
        token = token.strip()
        if token:
            values.add(max(0, min(int(token), int(maximum))))
    return tuple(sorted(values))


def choose_personalization(
    model: CrossNetworkSpectralGNN,
    data,
    calibration_mask: torch.Tensor,
    args: argparse.Namespace,
    client_id: int,
    round_index: int,
) -> Tuple[int, float, Dict[str, float], List[Dict[str, float]]]:
    base = evaluate_candidate(
        model,
        data,
        calibration_mask,
        gamma=0.0,
        rank=0,
    )
    gammas = parse_float_candidates(args.gamma_candidates)

    if args.method == "oracle":
        records: List[Dict[str, float]] = []
        for gamma in gammas:
            metrics = evaluate_candidate(
                model,
                data,
                calibration_mask,
                gamma=gamma,
                rank=args.adapter_rank,
            )
            records.append(
                {
                    "rank": float(args.adapter_rank),
                    "gamma": float(gamma),
                    "calibration_loss": float(metrics["loss"]),
                    "calibration_macro_f1": float(metrics["macro_f1"]),
                    "paired_mean_gain": float(base["loss"] - metrics["loss"]),
                    "paired_lcb": float("nan"),
                }
            )
        selected = max(
            records,
            key=lambda item: (
                item["calibration_macro_f1"],
                -item["calibration_loss"],
                -item["gamma"],
            ),
        )
        return (
            int(args.adapter_rank),
            float(selected["gamma"]),
            selected,
            records,
        )

    if args.method == "always":
        gamma = max(gammas)
        metrics = evaluate_candidate(
            model,
            data,
            calibration_mask,
            gamma=gamma,
            rank=args.adapter_rank,
        )
        selected = {
            "rank": float(args.adapter_rank),
            "gamma": float(gamma),
            "calibration_loss": float(metrics["loss"]),
            "calibration_macro_f1": float(metrics["macro_f1"]),
            "paired_mean_gain": float(base["loss"] - metrics["loss"]),
            "paired_lcb": float("nan"),
        }
        return args.adapter_rank, gamma, selected, [selected]

    if args.method != "rc":
        return 0, 0.0, {
            "rank": 0.0,
            "gamma": 0.0,
            "calibration_loss": float(base["loss"]),
            "calibration_macro_f1": float(base["macro_f1"]),
            "paired_mean_gain": 0.0,
            "paired_lcb": float("nan"),
        }, []

    ranks = parse_rank_candidates(args.rank_candidates, args.adapter_rank)
    specifications = [
        (rank, gamma)
        for rank in ranks
        for gamma in gammas
        if rank > 0 and gamma > 0.0
    ]
    records = []
    for rank, gamma in specifications:
        metrics = evaluate_candidate(
            model,
            data,
            calibration_mask,
            gamma=gamma,
            rank=rank,
        )
        differences = paired_loss_differences(
            model,
            data,
            calibration_mask,
            gamma=gamma,
            rank=rank,
        )
        stats = paired_bootstrap_lcb(
            differences,
            delta=args.rc_delta,
            candidate_count=max(1, len(specifications)),
            bootstrap_samples=args.bootstrap_samples,
            clip=args.loss_clip,
            seed=(
                args.seed * 1_000_003
                + client_id * 10_007
                + round_index * 101
                + rank * 17
                + int(round(gamma * 1_000_000))
            ),
        )
        records.append(
            {
                "rank": float(rank),
                "gamma": float(gamma),
                "calibration_loss": float(metrics["loss"]),
                "calibration_macro_f1": float(metrics["macro_f1"]),
                "paired_mean_gain": float(stats["mean"]),
                "paired_gain_std": float(stats["std"]),
                "paired_lcb": float(stats["lcb"]),
                "paired_n": float(stats["n"]),
                "familywise_alpha": float(stats["alpha"]),
            }
        )

    passing = [
        item
        for item in records
        if item["paired_lcb"] > args.rc_min_gain
        and (
            not args.require_non_degrading_f1
            or item["calibration_macro_f1"] + args.f1_tolerance
            >= base["macro_f1"]
        )
    ]
    if not passing:
        selected = {
            "rank": 0.0,
            "gamma": 0.0,
            "calibration_loss": float(base["loss"]),
            "calibration_macro_f1": float(base["macro_f1"]),
            "paired_mean_gain": 0.0,
            "paired_lcb": float("-inf"),
        }
        return 0, 0.0, selected, records

    minimum_rank = min(int(item["rank"]) for item in passing)
    selected = max(
        [item for item in passing if int(item["rank"]) == minimum_rank],
        key=lambda item: (
            item["paired_lcb"],
            item["calibration_macro_f1"],
            -item["calibration_loss"],
            -item["gamma"],
        ),
    )
    return (
        int(selected["rank"]),
        float(selected["gamma"]),
        selected,
        records,
    )


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def mean(values: Iterable[float]) -> float:
    resolved = list(values)
    return float(sum(resolved) / len(resolved)) if resolved else 0.0


def run(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}"
        if args.use_cuda and torch.cuda.is_available()
        else "cpu"
    )
    output = Path(args.result_root) / args.exp_name
    if output.exists() and args.force:
        import shutil
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    config_path = output / "config.json"
    config_path.write_text(
        json.dumps(vars(args), indent=2, sort_keys=True),
        encoding="utf-8",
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

    print("=" * 72)
    print("FedSLA-XN cross-network node-classification audit")
    print(f"method={args.method} scenario={args.scenario} seed={args.seed}")
    print(f"device={device} rounds={args.rounds} clients={len(graphs)}")
    for graph in graphs:
        print(
            f"client={graph.client_id} dataset={graph.dataset_name} "
            f"nodes={graph.data.num_nodes} edges={graph.data.edge_index.size(1)} "
            f"features={graph.num_features} classes={graph.num_classes} "
            f"homophily={graph.homophily:.4f}"
        )
    print("=" * 72)

    clients, global_shared_state = initialize_runtime_clients(graphs, args)
    client_csv = output / "client_metrics.csv"
    metrics_csv = output / "metrics.csv"
    fedscope_csv = output / "fedscope_probe.csv"

    for round_index in range(args.rounds):
        shared_uploads: List[TensorState] = []
        upload_weights: List[float] = []
        round_rows: List[Dict[str, object]] = []

        for runtime in clients:
            graph = runtime.graph
            seed_everything(
                args.seed * 100003
                + round_index * 1009
                + graph.client_id * 17
                + 53
            )
            model = model_for_client(
                graph,
                args,
                adapter_mode_for_method(args.method),
            ).to(device)
            model.load_state_dict(
                runtime.state,
                strict=True,
            )
            if global_shared_state is not None:
                model.load_shared_state(
                    global_shared_state
                )

            # Reset after method-specific model construction. Base-stage
            # dropout must use the same random stream for local/shared/oracle.
            base_training_seed = (
                args.seed * 10_000_019
                + round_index * 100_003
                + graph.client_id * 1_009
                + 701
            )
            seed_everything(
                base_training_seed
            )

            data = graph.data.to(device)
            train_mask = graph.train_mask.to(device)
            calibration_mask = graph.calibration_mask.to(device)
            val_mask = graph.val_mask.to(device)
            test_mask = graph.test_mask.to(device)

            train_base(
                model,
                data,
                train_mask,
                args,
            )
            shared_after_base = model.shared_state()
            non_adapter_after_base = (
                non_adapter_cpu_state(model)
            )
            base_state_digest = (
                tensor_state_digest(
                    non_adapter_after_base
                )
            )
            shared_upload_digest = (
                tensor_state_digest(
                    shared_after_base
                )
            )

            if (
                os.environ.get(
                    "XN_SAVE_PARITY_STATES",
                    "0",
                )
                == "1"
            ):
                parity_dir = (
                    output / "parity_states"
                )
                parity_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                torch.save(
                    {
                        "round": int(
                            round_index
                        ),
                        "client_id": int(
                            graph.client_id
                        ),
                        "dataset": str(
                            graph.dataset_name
                        ),
                        "base_training_seed": int(
                            base_training_seed
                        ),
                        "non_adapter_state": (
                            non_adapter_after_base
                        ),
                        "shared_upload_state": (
                            shared_after_base
                        ),
                    },
                    parity_dir
                    / (
                        f"round_{round_index:03d}_"
                        f"client_{graph.client_id:03d}.pt"
                    ),
                )

            adapter_snapshot = model.adapter_state()

            if (
                args.fedscope_probe
                and args.method == "oracle"
                and round_index % args.fedscope_every == 0
            ):
                probe = collect_fedscope_probe(
                    model,
                    data,
                    calibration_mask,
                    band_count=args.fedscope_bands,
                    degree=args.fedscope_degree,
                    structural_probe_count=(
                        args.fedscope_structure_probes
                    ),
                    structural_seed=(
                        args.seed * 1_000_003
                        + graph.client_id * 10_007
                    ),
                )
                append_csv(
                    fedscope_csv,
                    {
                        "round": int(round_index),
                        "client_id": int(graph.client_id),
                        "dataset": str(graph.dataset_name),
                        "scenario": str(args.scenario),
                        "seed": int(args.seed),
                        "homophily": float(graph.homophily),
                        "label_high_frequency_ratio": float(
                            graph.label_high_frequency_ratio
                        ),
                        "band_centers": json.dumps(
                            probe["band_centers"],
                            separators=(",", ":"),
                        ),
                        "task_signature": json.dumps(
                            probe["task_signature"],
                            separators=(",", ":"),
                        ),
                        "structure_signature": json.dumps(
                            probe["structure_signature"],
                            separators=(",", ":"),
                        ),
                        "task_entropy": float(
                            probe["task_entropy"]
                        ),
                        "task_high_mass": float(
                            probe["task_high_mass"]
                        ),
                        "task_centroid": float(
                            probe["task_centroid"]
                        ),
                        "gradient_band_matrix": json.dumps(
                            probe["gradient_band_matrix"],
                            separators=(",", ":"),
                        ),
                        "gradient_norm": float(
                            probe["gradient_norm"]
                        ),
                    },
                )

            if args.method in {
                "oracle",
                "always",
                "rc",
            }:
                # Adapter optimization receives its own RNG stream and cannot
                # perturb a later base-training stream.
                adapter_training_seed = (
                    base_training_seed
                    + 5_000_003
                )
                seed_everything(
                    adapter_training_seed
                )
                train_adapter(
                    model,
                    data,
                    train_mask,
                    args,
                )

            selected_rank, selected_gamma, selected_record, candidates = (
                choose_personalization(
                    model,
                    data,
                    calibration_mask,
                    args,
                    graph.client_id,
                    round_index,
                )
            )
            if args.method == "rc" and selected_rank == 0:
                model.load_adapter_state(adapter_snapshot)

            base_val = evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=0.0,
                rank=0,
            )
            selected_val = evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=selected_gamma,
                rank=selected_rank,
            )
            base_test = evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=0.0,
                rank=0,
            )
            selected_test = evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=selected_gamma,
                rank=selected_rank,
            )

            runtime.state = cpu_state(model)
            runtime.selected_gamma = float(selected_gamma)
            runtime.selected_rank = int(selected_rank)

            if args.method != "local":
                shared_uploads.append(shared_after_base)
                upload_weights.append(float(graph.train_count))

            row: Dict[str, object] = {
                "round": int(round_index),
                "client_id": int(graph.client_id),
                "dataset": graph.dataset_name,
                "method": args.method,
                "homophily": float(graph.homophily),
                "heterophily": float(graph.heterophily),
                "label_high_frequency_ratio": float(
                    graph.label_high_frequency_ratio
                ),
                "train_count": int(graph.train_mask.sum()),
                "calibration_count": int(graph.calibration_mask.sum()),
                "val_count": int(graph.val_mask.sum()),
                "test_count": int(graph.test_mask.sum()),
                "selected_rank": int(selected_rank),
                "selected_gamma": float(selected_gamma),
                "effective_adapter_params": int(
                    model.effective_adapter_parameter_count(selected_rank)
                ),
                "base_training_seed": int(
                    base_training_seed
                ),
                "base_state_digest": str(
                    base_state_digest
                ),
                "shared_upload_digest": str(
                    shared_upload_digest
                ),
                "calibration_macro_f1": float(
                    selected_record["calibration_macro_f1"]
                ),
                "calibration_loss": float(selected_record["calibration_loss"]),
                "paired_mean_gain": float(
                    selected_record.get("paired_mean_gain", 0.0)
                ),
                "paired_lcb": float(
                    selected_record.get("paired_lcb", float("nan"))
                ),
                "base_val_macro_f1": float(base_val["macro_f1"]),
                "val_macro_f1": float(selected_val["macro_f1"]),
                "val_macro_f1_gain": float(
                    selected_val["macro_f1"] - base_val["macro_f1"]
                ),
                "base_test_macro_f1": float(base_test["macro_f1"]),
                "test_macro_f1": float(selected_test["macro_f1"]),
                "test_macro_f1_gain": float(
                    selected_test["macro_f1"] - base_test["macro_f1"]
                ),
                "base_test_accuracy": float(base_test["accuracy"]),
                "test_accuracy": float(selected_test["accuracy"]),
                "candidate_metrics": json.dumps(
                    candidates,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=True,
                ),
            }
            append_csv(client_csv, row)
            round_rows.append(row)

            model.cpu()
            graph.data = data.cpu()
            del model, data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if args.method != "local":
            global_shared_state = weighted_average_states(
                shared_uploads,
                upload_weights,
            )

        val_values = [float(row["val_macro_f1"]) for row in round_rows]
        test_values = [float(row["test_macro_f1"]) for row in round_rows]
        hetero_rows = [
            row for row in round_rows if float(row["homophily"]) < args.hetero_threshold
        ]
        homo_rows = [
            row for row in round_rows if float(row["homophily"]) >= args.hetero_threshold
        ]
        summary = {
            "round": int(round_index),
            "mean_val_macro_f1": mean(val_values),
            "mean_test_macro_f1": mean(test_values),
            "worst_test_macro_f1": min(test_values),
            "mean_hetero_test_macro_f1": mean(
                float(row["test_macro_f1"]) for row in hetero_rows
            ),
            "mean_homo_test_macro_f1": mean(
                float(row["test_macro_f1"]) for row in homo_rows
            ),
            "activation_rate": mean(
                1.0 if int(row["selected_rank"]) > 0 else 0.0
                for row in round_rows
            ),
            "mean_selected_gamma": mean(
                float(row["selected_gamma"]) for row in round_rows
            ),
            "mean_selected_rank": mean(
                float(row["selected_rank"]) for row in round_rows
            ),
            "mean_client_test_gain": mean(
                float(row["test_macro_f1_gain"]) for row in round_rows
            ),
            "negative_transfer_rate": mean(
                1.0
                if int(row["selected_rank"]) > 0
                and float(row["test_macro_f1_gain"]) < 0.0
                else 0.0
                for row in round_rows
                if int(row["selected_rank"]) > 0
            ),
        }
        append_csv(metrics_csv, summary)
        print(
            f"round={round_index:03d} "
            f"val_f1={summary['mean_val_macro_f1']:.4f} "
            f"test_f1={summary['mean_test_macro_f1']:.4f} "
            f"worst={summary['worst_test_macro_f1']:.4f} "
            f"activation={summary['activation_rate']:.3f}"
        )

    print(f"[DONE] {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--result-root", default="./results")
    parser.add_argument("--data-root", default="./data/fedsla_xn")
    parser.add_argument(
        "--scenario",
        choices=["webkb3", "twitch6", "mix6", "mix10"],
        required=True,
    )
    parser.add_argument(
        "--method",
        choices=["local", "shared", "fedprox", "ditto", "pfedgraph", "oracle", "always", "rc"],
        required=True,
    )

    parser.add_argument(
        "--fedprox-mu",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--ditto-lambda",
        type=float,
        default=0.01,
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
    parser.add_argument("--weight-decay", type=float, default=5e-4)

    parser.add_argument("--adapter-rank", type=int, default=1)
    parser.add_argument("--adapter-epochs", type=int, default=2)
    parser.add_argument("--adapter-lr", type=float, default=0.01)
    parser.add_argument("--adapter-weight-decay", type=float, default=1e-4)
    parser.add_argument("--adapter-train-gamma", type=float, default=1.0)
    parser.add_argument("--gamma-candidates", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--rank-candidates", default="0,1,2,4")

    parser.add_argument("--rc-delta", type=float, default=0.05)
    parser.add_argument("--rc-min-gain", type=float, default=0.0)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--loss-clip", type=float, default=2.0)
    parser.add_argument("--require-non-degrading-f1", type=int, default=1)
    parser.add_argument("--f1-tolerance", type=float, default=0.0)

    parser.add_argument("--fedscope-probe", type=int, default=0)
    parser.add_argument("--fedscope-every", type=int, default=2)
    parser.add_argument("--fedscope-bands", type=int, default=8)
    parser.add_argument("--fedscope-degree", type=int, default=12)
    parser.add_argument(
        "--fedscope-structure-probes",
        type=int,
        default=8,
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
    arguments.fedscope_probe = bool(arguments.fedscope_probe)
    arguments.require_non_degrading_f1 = bool(
        arguments.require_non_degrading_f1
    )
    run(arguments)
