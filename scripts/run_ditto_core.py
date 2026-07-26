#!/usr/bin/env python3
"""Fair Ditto-Core baseline for FedSLA-XN cross-network node classification.

Adaptation used in this codebase
--------------------------------
Each client keeps one private semantic shell (input encoder and classifier head),
one federated Chebyshev propagation core, and one private personalized copy of
the complete propagation core.

Per communication round:
1. Load the current server core and run the exact frozen Shared-Cheb base update
   for `local_epochs`. The resulting shared core is uploaded.
2. Preserve the updated private semantic shell from step 1.
3. Swap in the client's private personalized core, freeze the semantic shell,
   and optimize only the personalized core for `personal_epochs`:

       L_personal = L_task
                    + 0.5 * lambda
                      * ||Theta_personal - Theta_server||_2^2

4. Evaluate the personalized core and keep it locally.

The private encoder, private head, and personalized core are never uploaded.
The server aggregates only the same shared Chebyshev core as Shared-Cheb.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import sys
from dataclasses import dataclass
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
    module_name = "_ditto_fedsla_xn_frozen_runner"
    spec = importlib.util.spec_from_file_location(
        module_name,
        BASE_RUNNER_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {BASE_RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


base = _load_frozen_runner()
TensorState = Dict[str, torch.Tensor]


@dataclass
class DittoRuntimeClient:
    graph: object
    global_branch_state: TensorState
    personal_core_state: TensorState


def clone_state(
    state: Mapping[str, torch.Tensor],
) -> TensorState:
    return {
        name: value.detach().cpu().clone()
        for name, value in state.items()
    }


def shared_named_parameters(
    model: torch.nn.Module,
) -> Dict[str, torch.nn.Parameter]:
    shared_prefix = getattr(model, "SHARED_PREFIX", "shared_layers.")
    adapter_token = getattr(model, "ADAPTER_TOKEN", ".private_adapter.")
    result = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.startswith(shared_prefix)
        and adapter_token not in name
    }
    if not result:
        raise RuntimeError("No shared-core parameters were found")
    return result


def validate_core_state(
    model: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
) -> Dict[str, torch.nn.Parameter]:
    parameters = shared_named_parameters(model)
    if set(parameters) != set(state):
        missing = sorted(set(parameters) - set(state))
        extra = sorted(set(state) - set(parameters))
        raise RuntimeError(
            "Ditto core-state mismatch: "
            f"missing={missing}, extra={extra}"
        )
    return parameters


def shared_core_distance(
    model: torch.nn.Module,
    anchor_state: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    parameters = validate_core_state(model, anchor_state)
    first = next(iter(parameters.values()))
    penalty = first.new_zeros(())
    for name, parameter in parameters.items():
        anchor = anchor_state[name].to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        penalty = penalty + torch.sum((parameter - anchor) ** 2)
    return penalty


def set_personal_core_scope(model: torch.nn.Module) -> None:
    core_names = set(shared_named_parameters(model))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in core_names)


def restore_all_trainable(model: torch.nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(True)


def _mean(values: Iterable[float]) -> float:
    resolved = list(values)
    return float(sum(resolved) / len(resolved)) if resolved else 0.0


def train_personal_core(
    model: torch.nn.Module,
    data,
    train_mask: torch.Tensor,
    server_anchor_state: TensorState,
    args: argparse.Namespace,
) -> Dict[str, float]:
    if args.ditto_lambda < 0.0:
        raise ValueError("--ditto-lambda must be non-negative")
    if args.personal_epochs < 0:
        raise ValueError("--personal-epochs must be non-negative")

    validate_core_state(model, server_anchor_state)
    if args.personal_epochs == 0:
        raw_penalty = shared_core_distance(
            model,
            server_anchor_state,
        )
        return {
            "mean_personal_task_loss": float("nan"),
            "mean_personal_raw_penalty": float(
                raw_penalty.detach().cpu()
            ),
            "mean_personal_weighted_penalty": (
                0.5
                * args.ditto_lambda
                * float(raw_penalty.detach().cpu())
            ),
            "mean_personal_total_loss": float("nan"),
        }

    set_personal_core_scope(model)
    # Match the FedSLA-XN adapter stage: frozen semantic shell and no dropout.
    model.eval()
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(
        parameters,
        lr=args.personal_lr,
        weight_decay=args.personal_weight_decay,
    )

    task_losses: List[float] = []
    raw_penalties: List[float] = []
    weighted_penalties: List[float] = []
    total_losses: List[float] = []

    try:
        for _ in range(args.personal_epochs):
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
            raw_penalty = shared_core_distance(
                model,
                server_anchor_state,
            )
            weighted_penalty = (
                0.5 * args.ditto_lambda * raw_penalty
            )
            total_loss = task_loss + weighted_penalty
            total_loss.backward()
            optimizer.step()

            task_losses.append(float(task_loss.detach().cpu()))
            raw_penalties.append(
                float(raw_penalty.detach().cpu())
            )
            weighted_penalties.append(
                float(weighted_penalty.detach().cpu())
            )
            total_losses.append(float(total_loss.detach().cpu()))
    finally:
        restore_all_trainable(model)

    return {
        "mean_personal_task_loss": _mean(task_losses),
        "mean_personal_raw_penalty": _mean(raw_penalties),
        "mean_personal_weighted_penalty": _mean(
            weighted_penalties
        ),
        "mean_personal_total_loss": _mean(total_losses),
    }


def initialize_runtime_clients(
    graphs: Sequence,
    args: argparse.Namespace,
) -> Tuple[List[DittoRuntimeClient], TensorState]:
    original_method = args.method
    args.method = "shared"
    try:
        base_clients, global_shared_state = (
            base.initialize_runtime_clients(graphs, args)
        )
    finally:
        args.method = original_method

    if global_shared_state is None:
        raise RuntimeError("Ditto-Core requires a global shared state")

    clients = [
        DittoRuntimeClient(
            graph=runtime.graph,
            global_branch_state=clone_state(runtime.state),
            personal_core_state=clone_state(global_shared_state),
        )
        for runtime in base_clients
    ]
    return clients, clone_state(global_shared_state)


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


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
    args.method = "ditto"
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
    base.save_split_manifest(graphs, output / "split_manifest.json")

    clients, global_shared_state = initialize_runtime_clients(
        graphs,
        args,
    )
    shared_core_params = count_state_parameters(global_shared_state)
    shared_core_bytes_fp32 = 4 * shared_core_params

    print("=" * 78)
    print("Ditto-Core for FedSLA-XN cross-network node classification")
    print(
        f"method=ditto scenario={args.scenario} seed={args.seed} "
        f"lambda={args.ditto_lambda:g}"
    )
    print(
        f"device={device} rounds={args.rounds} clients={len(graphs)} "
        f"shared_core_params={shared_core_params} "
        f"personal_epochs={args.personal_epochs}"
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
            model.load_state_dict(
                runtime.global_branch_state,
                strict=True,
            )
            model.load_shared_state(global_shared_state)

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

            # Exact Shared-Cheb global branch.
            base.train_base(
                model,
                data,
                train_mask,
                args,
            )
            global_branch_state = base.cpu_state(model)
            shared_upload_state = model.shared_state()
            global_branch_digest = base.tensor_state_digest(
                global_branch_state
            )
            shared_upload_digest = base.tensor_state_digest(
                shared_upload_state
            )

            global_calibration = base.evaluate_candidate(
                model,
                data,
                calibration_mask,
                gamma=0.0,
                rank=0,
            )
            global_val = base.evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=0.0,
                rank=0,
            )
            global_test = base.evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=0.0,
                rank=0,
            )

            # Personalized core uses the updated local semantic shell but keeps
            # its own persistent complete propagation core.
            personal_start_digest = base.tensor_state_digest(
                runtime.personal_core_state
            )
            model.load_shared_state(runtime.personal_core_state)

            personal_training_seed = (
                base_training_seed + 7_000_003
            )
            base.seed_everything(personal_training_seed)
            personal_train_stats = train_personal_core(
                model,
                data,
                train_mask,
                global_shared_state,
                args,
            )

            personal_core_state = model.shared_state()
            personal_end_digest = base.tensor_state_digest(
                personal_core_state
            )
            personal_calibration = base.evaluate_candidate(
                model,
                data,
                calibration_mask,
                gamma=0.0,
                rank=0,
            )
            personal_val = base.evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=0.0,
                rank=0,
            )
            personal_test = base.evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=0.0,
                rank=0,
            )
            final_distance = float(
                shared_core_distance(
                    model,
                    global_shared_state,
                ).detach().cpu()
            )

            private_shell_params = count_private_shell_parameters(
                model
            )

            runtime.global_branch_state = global_branch_state
            runtime.personal_core_state = clone_state(
                personal_core_state
            )
            shared_uploads.append(shared_upload_state)
            upload_weights.append(float(graph.train_count))

            if os.environ.get("XN_SAVE_DITTO_STATES", "0") == "1":
                state_dir = output / "ditto_states"
                state_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "round": int(round_index),
                        "client_id": int(graph.client_id),
                        "global_branch_state": global_branch_state,
                        "shared_upload_state": shared_upload_state,
                        "personal_core_state": personal_core_state,
                        "server_anchor_state": clone_state(
                            global_shared_state
                        ),
                    },
                    state_dir
                    / (
                        f"round_{round_index:03d}_"
                        f"client_{graph.client_id:03d}.pt"
                    ),
                )

            row: Dict[str, object] = {
                "round": int(round_index),
                "client_id": int(graph.client_id),
                "dataset": str(graph.dataset_name),
                "scenario": str(args.scenario),
                "seed": int(args.seed),
                "method": "ditto",
                "ditto_lambda": float(args.ditto_lambda),
                "personal_epochs": int(args.personal_epochs),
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
                "private_shell_params": int(private_shell_params),
                "total_local_private_params": int(
                    private_shell_params + shared_core_params
                ),
                "shared_core_params": int(shared_core_params),
                "upload_params": int(shared_core_params),
                "upload_bytes_fp32": int(shared_core_bytes_fp32),
                "base_training_seed": int(base_training_seed),
                "personal_training_seed": int(
                    personal_training_seed
                ),
                "global_core_digest_before": str(
                    global_digest_before
                ),
                "global_branch_digest": str(
                    global_branch_digest
                ),
                "shared_upload_digest": str(
                    shared_upload_digest
                ),
                "personal_start_digest": str(
                    personal_start_digest
                ),
                "personal_end_digest": str(personal_end_digest),
                "mean_personal_task_loss": float(
                    personal_train_stats[
                        "mean_personal_task_loss"
                    ]
                ),
                "mean_personal_raw_penalty": float(
                    personal_train_stats[
                        "mean_personal_raw_penalty"
                    ]
                ),
                "mean_personal_weighted_penalty": float(
                    personal_train_stats[
                        "mean_personal_weighted_penalty"
                    ]
                ),
                "mean_personal_total_loss": float(
                    personal_train_stats[
                        "mean_personal_total_loss"
                    ]
                ),
                "personal_distance_to_server_core": float(
                    final_distance
                ),
                "global_calibration_macro_f1": float(
                    global_calibration["macro_f1"]
                ),
                "calibration_macro_f1": float(
                    personal_calibration["macro_f1"]
                ),
                "calibration_loss": float(
                    personal_calibration["loss"]
                ),
                "paired_mean_gain": float(
                    global_calibration["loss"]
                    - personal_calibration["loss"]
                ),
                "paired_lcb": float("nan"),
                "base_val_macro_f1": float(
                    global_val["macro_f1"]
                ),
                "val_macro_f1": float(
                    personal_val["macro_f1"]
                ),
                "val_macro_f1_gain": float(
                    personal_val["macro_f1"]
                    - global_val["macro_f1"]
                ),
                "base_test_macro_f1": float(
                    global_test["macro_f1"]
                ),
                "test_macro_f1": float(
                    personal_test["macro_f1"]
                ),
                "test_macro_f1_gain": float(
                    personal_test["macro_f1"]
                    - global_test["macro_f1"]
                ),
                "base_test_accuracy": float(
                    global_test["accuracy"]
                ),
                "test_accuracy": float(
                    personal_test["accuracy"]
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
        active_gains = [
            float(row["test_macro_f1_gain"])
            for row in round_rows
        ]

        summary: Dict[str, object] = {
            "round": int(round_index),
            "scenario": str(args.scenario),
            "seed": int(args.seed),
            "method": "ditto",
            "ditto_lambda": float(args.ditto_lambda),
            "personal_epochs": int(args.personal_epochs),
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
            "activation_rate": 1.0,
            "mean_selected_gamma": 0.0,
            "mean_selected_rank": 0.0,
            "mean_client_test_gain": _mean(active_gains),
            "negative_transfer_rate": _mean(
                1.0 if gain < 0.0 else 0.0
                for gain in active_gains
            ),
            "mean_personal_task_loss": _mean(
                float(row["mean_personal_task_loss"])
                for row in round_rows
            ),
            "mean_personal_raw_penalty": _mean(
                float(row["mean_personal_raw_penalty"])
                for row in round_rows
            ),
            "mean_personal_weighted_penalty": _mean(
                float(row["mean_personal_weighted_penalty"])
                for row in round_rows
            ),
            "mean_personal_total_loss": _mean(
                float(row["mean_personal_total_loss"])
                for row in round_rows
            ),
            "mean_personal_distance_to_server_core": _mean(
                float(row["personal_distance_to_server_core"])
                for row in round_rows
            ),
            "personalized_core_params": int(
                shared_core_params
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
            f"gain={summary['mean_client_test_gain']:+.4f} "
            f"penalty={summary['mean_personal_weighted_penalty']:.6f}"
        )

    completion = {
        "status": "PASS",
        "method": "ditto",
        "scenario": args.scenario,
        "seed": args.seed,
        "rounds": args.rounds,
        "ditto_lambda": args.ditto_lambda,
        "personal_epochs": args.personal_epochs,
        "shared_core_params": shared_core_params,
        "personalized_core_params": shared_core_params,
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

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--order-count", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--local-lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)

    parser.add_argument("--adapter-rank", type=int, default=1)
    parser.add_argument("--personal-epochs", type=int, default=2)
    parser.add_argument("--personal-lr", type=float, default=0.01)
    parser.add_argument(
        "--personal-weight-decay",
        type=float,
        default=1e-4,
    )
    parser.add_argument("--ditto-lambda", type=float, default=0.01)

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
    arguments.method = "ditto"
    run(arguments)
