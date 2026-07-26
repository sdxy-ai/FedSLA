#!/usr/bin/env python3
"""Fair FedProx-Core baseline for FedSLA-XN cross-network node classification.

This runner intentionally reuses the frozen 2026-07-24 FedSLA-XN implementation
for data construction, model construction, initialization, metrics, aggregation,
and CSV formatting.  It changes only the local shared-core objective:

    L_i = L_task + 0.5 * mu * ||Theta_i_core - Theta_global_core||_2^2

Private encoders and private classification heads are trained locally but are
never included in the proximal term or server aggregation.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_RUNNER_PATH = REPO_ROOT / "scripts" / "run_fedsla_xn.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_frozen_runner():
    if not BASE_RUNNER_PATH.is_file():
        raise FileNotFoundError(
            f"Frozen FedSLA-XN runner not found: {BASE_RUNNER_PATH}"
        )
    module_name = "_fedsla_xn_frozen_runner"
    spec = importlib.util.spec_from_file_location(module_name, BASE_RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {BASE_RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


base = _load_frozen_runner()
TensorState = Dict[str, torch.Tensor]


def shared_named_parameters(
    model: torch.nn.Module,
) -> Dict[str, torch.nn.Parameter]:
    """Return exactly the communication-core parameters with gradients."""
    shared_prefix = getattr(model, "SHARED_PREFIX", "shared_layers.")
    adapter_token = getattr(model, "ADAPTER_TOKEN", ".private_adapter.")
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.startswith(shared_prefix) and adapter_token not in name
    }
    if not parameters:
        raise RuntimeError("No shared-core parameters were found")
    return parameters


def validate_anchor(
    model: torch.nn.Module,
    anchor_state: Mapping[str, torch.Tensor],
) -> Dict[str, torch.nn.Parameter]:
    parameters = shared_named_parameters(model)
    parameter_keys = set(parameters)
    anchor_keys = set(anchor_state)
    if parameter_keys != anchor_keys:
        missing = sorted(parameter_keys - anchor_keys)
        extra = sorted(anchor_keys - parameter_keys)
        raise RuntimeError(
            "FedProx anchor mismatch: "
            f"missing={missing}, extra={extra}"
        )
    return parameters


def shared_core_proximal_penalty(
    model: torch.nn.Module,
    anchor_state: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Differentiable squared L2 distance on the shared core only."""
    parameters = validate_anchor(model, anchor_state)
    first = next(iter(parameters.values()))
    penalty = first.new_zeros(())
    for name, parameter in parameters.items():
        anchor = anchor_state[name].to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        penalty = penalty + torch.sum((parameter - anchor) ** 2)
    return penalty


def _mean(values: Iterable[float]) -> float:
    resolved = list(values)
    return float(sum(resolved) / len(resolved)) if resolved else 0.0


def train_fedprox_core(
    model: torch.nn.Module,
    data,
    train_mask: torch.Tensor,
    global_shared_state: TensorState,
    args: argparse.Namespace,
) -> Dict[str, float]:
    """Train one client while anchoring only its communication core.

    For mu == 0, the arithmetic path is intentionally identical to the frozen
    Shared-Cheb local update: the proximal expression is not inserted into the
    autograd graph.  This enables exact state-digest parity checks.
    """
    if args.fedprox_mu < 0.0:
        raise ValueError("--fedprox-mu must be non-negative")

    validate_anchor(model, global_shared_state)

    # The mu=0 degeneration test must execute the exact frozen Shared-Cheb
    # training function, not merely an algebraically equivalent reimplementation.
    # This removes Python/autograd path differences. Separate GPU processes can
    # still differ by a few ulps in sparse reductions, so the parity checker uses
    # tensor allclose rather than SHA equality by default.
    if args.fedprox_mu == 0.0:
        base.train_base(
            model,
            data,
            train_mask,
            args,
        )
        return {
            "mean_train_task_loss": float("nan"),
            "mean_train_raw_prox_penalty": 0.0,
            "mean_train_weighted_prox_term": 0.0,
            "mean_train_total_loss": float("nan"),
            "last_train_task_loss": float("nan"),
            "last_train_raw_prox_penalty": 0.0,
            "last_train_weighted_prox_term": 0.0,
            "last_train_total_loss": float("nan"),
        }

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

    task_losses: List[float] = []
    raw_penalties: List[float] = []
    weighted_prox_terms: List[float] = []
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

            raw_penalty = shared_core_proximal_penalty(
                model,
                global_shared_state,
            )
            weighted_prox = 0.5 * args.fedprox_mu * raw_penalty
            total_loss = task_loss + weighted_prox

            total_loss.backward()
            optimizer.step()

            task_losses.append(float(task_loss.detach().cpu()))
            raw_penalties.append(float(raw_penalty.detach().cpu()))
            weighted_prox_terms.append(float(weighted_prox.detach().cpu()))
            total_losses.append(float(total_loss.detach().cpu()))
    finally:
        model.set_train_scope("all")

    return {
        "mean_train_task_loss": _mean(task_losses),
        "mean_train_raw_prox_penalty": _mean(raw_penalties),
        "mean_train_weighted_prox_term": _mean(weighted_prox_terms),
        "mean_train_total_loss": _mean(total_losses),
        "last_train_task_loss": task_losses[-1] if task_losses else 0.0,
        "last_train_raw_prox_penalty": (
            raw_penalties[-1] if raw_penalties else 0.0
        ),
        "last_train_weighted_prox_term": (
            weighted_prox_terms[-1] if weighted_prox_terms else 0.0
        ),
        "last_train_total_loss": total_losses[-1] if total_losses else 0.0,
    }


def initialize_like_shared(
    graphs: Sequence,
    args: argparse.Namespace,
):
    """Reuse the frozen method-independent Shared-Cheb initialization."""
    original_method = args.method
    args.method = "shared"
    try:
        clients, global_shared_state = base.initialize_runtime_clients(
            graphs,
            args,
        )
    finally:
        args.method = original_method
    if global_shared_state is None:
        raise RuntimeError("FedProx-Core requires a global shared state")
    return clients, global_shared_state


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def count_state_parameters(state: Mapping[str, torch.Tensor]) -> int:
    return int(sum(int(value.numel()) for value in state.values()))


def prepare_output(args: argparse.Namespace) -> Path:
    output = Path(args.result_root) / args.exp_name
    if output.exists():
        if args.force:
            shutil.rmtree(output)
        elif (
            (output / "metrics.csv").is_file()
            and (output / "client_metrics.csv").is_file()
            and (output / "run_complete.json").is_file()
        ):
            raise FileExistsError(
                f"Complete output already exists: {output}. "
                "Use --force 1 to overwrite."
            )
        else:
            raise RuntimeError(
                f"Incomplete output directory exists: {output}. "
                "Use --force 1 or remove it manually."
            )
    output.mkdir(parents=True, exist_ok=False)
    return output


def run(args: argparse.Namespace) -> None:
    args.method = "fedprox"
    base.seed_everything(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}"
        if args.use_cuda and torch.cuda.is_available()
        else "cpu"
    )
    output = prepare_output(args)

    config_path = output / "config.json"
    config_path.write_text(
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
    base.save_split_manifest(graphs, output / "split_manifest.json")

    clients, global_shared_state = initialize_like_shared(graphs, args)
    shared_core_params = count_state_parameters(global_shared_state)
    shared_core_bytes_fp32 = 4 * shared_core_params

    print("=" * 78)
    print("FedProx-Core for FedSLA-XN cross-network node classification")
    print(
        f"method=fedprox scenario={args.scenario} seed={args.seed} "
        f"mu={args.fedprox_mu:g}"
    )
    print(
        f"device={device} rounds={args.rounds} clients={len(graphs)} "
        f"shared_core_params={shared_core_params}"
    )
    for graph in graphs:
        print(
            f"client={graph.client_id} dataset={graph.dataset_name} "
            f"nodes={graph.data.num_nodes} "
            f"edges={graph.data.edge_index.size(1)} "
            f"features={graph.num_features} "
            f"classes={graph.num_classes} "
            f"homophily={graph.homophily:.4f}"
        )
    print("=" * 78)

    client_csv = output / "client_metrics.csv"
    metrics_csv = output / "metrics.csv"
    cumulative_upload_params = 0
    cumulative_download_params = 0

    for round_index in range(args.rounds):
        shared_uploads: List[TensorState] = []
        upload_weights: List[float] = []
        round_rows: List[Dict[str, object]] = []

        global_digest_before = base.tensor_state_digest(
            global_shared_state
        )

        for runtime in clients:
            graph = runtime.graph

            # Match the frozen Shared-Cheb model-construction RNG stream.
            base.seed_everything(
                args.seed * 100003
                + round_index * 1009
                + graph.client_id * 17
                + 53
            )
            model = base.model_for_client(
                graph,
                args,
                "none",
            ).to(device)
            model.load_state_dict(runtime.state, strict=True)
            model.load_shared_state(global_shared_state)

            # Match the frozen Shared-Cheb local-training RNG stream.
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

            train_stats = train_fedprox_core(
                model,
                data,
                train_mask,
                global_shared_state,
                args,
            )

            shared_after_base = model.shared_state()
            non_adapter_after_base = base.non_adapter_cpu_state(model)
            base_state_digest = base.tensor_state_digest(
                non_adapter_after_base
            )
            shared_upload_digest = base.tensor_state_digest(
                shared_after_base
            )

            if os.environ.get("XN_SAVE_PARITY_STATES", "0") == "1":
                parity_dir = output / "parity_states"
                parity_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "round": int(round_index),
                        "client_id": int(graph.client_id),
                        "dataset": str(graph.dataset_name),
                        "base_training_seed": int(base_training_seed),
                        "non_adapter_state": non_adapter_after_base,
                        "shared_upload_state": shared_after_base,
                    },
                    parity_dir
                    / (
                        f"round_{round_index:03d}_"
                        f"client_{graph.client_id:03d}.pt"
                    ),
                )

            calibration = base.evaluate_candidate(
                model,
                data,
                calibration_mask,
                gamma=0.0,
                rank=0,
            )
            val_metrics = base.evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=0.0,
                rank=0,
            )
            test_metrics = base.evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=0.0,
                rank=0,
            )

            runtime.state = base.cpu_state(model)
            runtime.selected_gamma = 0.0
            runtime.selected_rank = 0

            shared_uploads.append(shared_after_base)
            upload_weights.append(float(graph.train_count))

            row: Dict[str, object] = {
                "round": int(round_index),
                "client_id": int(graph.client_id),
                "dataset": str(graph.dataset_name),
                "scenario": str(args.scenario),
                "seed": int(args.seed),
                "method": "fedprox",
                "fedprox_mu": float(args.fedprox_mu),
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
                "personalized_core_params": 0,
                "shared_core_params": int(shared_core_params),
                "upload_params": int(shared_core_params),
                "upload_bytes_fp32": int(shared_core_bytes_fp32),
                "base_training_seed": int(base_training_seed),
                "global_core_digest_before": str(
                    global_digest_before
                ),
                "base_state_digest": str(base_state_digest),
                "shared_upload_digest": str(shared_upload_digest),
                "mean_train_task_loss": float(
                    train_stats["mean_train_task_loss"]
                ),
                "mean_train_raw_prox_penalty": float(
                    train_stats[
                        "mean_train_raw_prox_penalty"
                    ]
                ),
                "mean_train_weighted_prox_term": float(
                    train_stats[
                        "mean_train_weighted_prox_term"
                    ]
                ),
                "mean_train_total_loss": float(
                    train_stats["mean_train_total_loss"]
                ),
                "last_train_task_loss": float(
                    train_stats["last_train_task_loss"]
                ),
                "last_train_raw_prox_penalty": float(
                    train_stats[
                        "last_train_raw_prox_penalty"
                    ]
                ),
                "last_train_weighted_prox_term": float(
                    train_stats[
                        "last_train_weighted_prox_term"
                    ]
                ),
                "last_train_total_loss": float(
                    train_stats["last_train_total_loss"]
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
                    val_metrics["macro_f1"]
                ),
                "val_macro_f1": float(
                    val_metrics["macro_f1"]
                ),
                "val_macro_f1_gain": 0.0,
                "base_test_macro_f1": float(
                    test_metrics["macro_f1"]
                ),
                "test_macro_f1": float(
                    test_metrics["macro_f1"]
                ),
                "test_macro_f1_gain": 0.0,
                "base_test_accuracy": float(
                    test_metrics["accuracy"]
                ),
                "test_accuracy": float(
                    test_metrics["accuracy"]
                ),
                "candidate_metrics": "[]",
            }
            append_csv(client_csv, row)
            round_rows.append(row)

            model.cpu()
            graph.data = data.cpu()
            del model, data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        global_shared_state = base.weighted_average_states(
            shared_uploads,
            upload_weights,
        )
        global_digest_after = base.tensor_state_digest(
            global_shared_state
        )

        round_upload_params = shared_core_params * len(graphs)
        round_download_params = shared_core_params * len(graphs)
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
            if float(row["homophily"]) < args.hetero_threshold
        ]
        homo_rows = [
            row
            for row in round_rows
            if float(row["homophily"]) >= args.hetero_threshold
        ]

        summary: Dict[str, object] = {
            "round": int(round_index),
            "scenario": str(args.scenario),
            "seed": int(args.seed),
            "method": "fedprox",
            "fedprox_mu": float(args.fedprox_mu),
            "mean_val_macro_f1": _mean(val_values),
            "mean_test_macro_f1": _mean(test_values),
            "worst_test_macro_f1": min(test_values),
            "mean_hetero_test_macro_f1": _mean(
                float(row["test_macro_f1"])
                for row in hetero_rows
            ),
            "mean_homo_test_macro_f1": _mean(
                float(row["test_macro_f1"])
                for row in homo_rows
            ),
            "activation_rate": 0.0,
            "mean_selected_gamma": 0.0,
            "mean_selected_rank": 0.0,
            "mean_client_test_gain": 0.0,
            "negative_transfer_rate": 0.0,
            "mean_train_task_loss": _mean(
                float(row["mean_train_task_loss"])
                for row in round_rows
            ),
            "mean_train_raw_prox_penalty": _mean(
                float(row["mean_train_raw_prox_penalty"])
                for row in round_rows
            ),
            "mean_train_weighted_prox_term": _mean(
                float(row["mean_train_weighted_prox_term"])
                for row in round_rows
            ),
            "mean_train_total_loss": _mean(
                float(row["mean_train_total_loss"])
                for row in round_rows
            ),
            "shared_core_params": int(shared_core_params),
            "round_upload_params": int(round_upload_params),
            "round_download_params": int(round_download_params),
            "cumulative_upload_params": int(
                cumulative_upload_params
            ),
            "cumulative_download_params": int(
                cumulative_download_params
            ),
            "global_core_digest_before": str(
                global_digest_before
            ),
            "global_core_digest_after": str(
                global_digest_after
            ),
        }
        append_csv(metrics_csv, summary)

        print(
            f"round={round_index:03d} "
            f"val_f1={summary['mean_val_macro_f1']:.4f} "
            f"test_f1={summary['mean_test_macro_f1']:.4f} "
            f"worst={summary['worst_test_macro_f1']:.4f} "
            f"task={summary['mean_train_task_loss']:.4f} "
            f"prox={summary['mean_train_weighted_prox_term']:.6f}"
        )

    completion = {
        "status": "PASS",
        "method": "fedprox",
        "scenario": args.scenario,
        "seed": args.seed,
        "rounds": args.rounds,
        "fedprox_mu": args.fedprox_mu,
        "shared_core_params": shared_core_params,
        "output": str(output),
    }
    (output / "run_complete.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True),
        encoding="utf-8",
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--use-cuda", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--force", type=int, default=0)

    # Keep architecture and base optimization identical to Shared-Cheb.
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--order-count", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--local-lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)

    # Required by the reused model constructor, although no adapter is built.
    parser.add_argument("--adapter-rank", type=int, default=1)

    parser.add_argument("--fedprox-mu", type=float, default=0.01)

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
    arguments.method = "fedprox"
    run(arguments)
