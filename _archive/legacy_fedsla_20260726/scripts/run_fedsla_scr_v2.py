#!/usr/bin/env python3
"""FedSLA-SCR-v2 minimum implementation.

v2 keeps the validated v1 safety gate, but replaces structure-only candidate
routing with multiplicative fusion of:

1. a fixed client structure-spectral histogram; and
2. a dynamic signed task-frequency demand summary extracted from the private
   rank-1 spectral adapter.

Only the 2K normalized task summary and the shared Chebyshev core are uploaded.
The adapter factors, encoder, classifier, labels, and calibration losses remain
local.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "scripts" / "run_fedsla_xn.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fedsla_scr_utils import spectral_summary
from scripts.fedsla_scr_v2_utils import (
    TensorState,
    adapter_task_demand_summary,
    aggregate_states,
    build_structure_task_route,
    clone_state,
    route_statistics,
)


def load_base():
    specification = importlib.util.spec_from_file_location(
        "_fedsla_scr_v2_base",
        BASE_PATH,
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Cannot load {BASE_PATH}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


base = load_base()


@dataclass
class RuntimeClient:
    graph: object
    state: TensorState
    incoming_global: TensorState
    incoming_candidate: TensorState
    task_summary: Optional[torch.Tensor] = None
    incoming_route_metadata: Dict[str, float] = field(
        default_factory=dict
    )


def append_csv(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open(
        "a",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(row.keys()),
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def average(values: Iterable[float]) -> float:
    resolved = list(values)
    return (
        float(sum(resolved) / len(resolved))
        if resolved
        else 0.0
    )


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(
        True,
        warn_only=False,
    )


def initialize_clients(
    graphs: Sequence,
    args: argparse.Namespace,
):
    previous_method = getattr(args, "method", None)
    args.method = "always"
    try:
        base_clients, initial_shared = (
            base.initialize_runtime_clients(graphs, args)
        )
    finally:
        args.method = previous_method
    if initial_shared is None:
        raise RuntimeError("missing initial shared core")

    clients = [
        RuntimeClient(
            graph=runtime.graph,
            state=clone_state(runtime.state),
            incoming_global=clone_state(initial_shared),
            incoming_candidate=clone_state(initial_shared),
            incoming_route_metadata={
                "task_active": 0.0,
                "task_temperature": 0.0,
                "median_task_jsd": 0.0,
                "route_l1_from_structure": 0.0,
                "self_weight": 0.0,
                "effective_neighbors": 0.0,
            },
        )
        for runtime in base_clients
    ]
    return clients, clone_state(initial_shared)


def evaluate_core(
    model,
    data,
    mask: torch.Tensor,
    core: TensorState,
    *,
    gamma: float,
    rank: int,
):
    model.load_shared_state(dict(core))
    previous = bool(model.training)
    model.eval()
    with torch.no_grad():
        _, logits = model(
            data,
            gamma=gamma,
            effective_rank=rank,
        )
        metrics = base.masked_metrics(
            logits,
            data.y,
            mask,
        )
        losses = F.cross_entropy(
            logits[mask],
            data.y[mask],
            reduction="none",
        )
    model.train(previous)
    return metrics, losses.detach().cpu()


def choose_core(
    model,
    data,
    calibration_mask: torch.Tensor,
    test_mask: torch.Tensor,
    runtime: RuntimeClient,
    args: argparse.Namespace,
    round_index: int,
):
    metadata = runtime.incoming_route_metadata
    common = {
        "incoming_task_active": int(
            metadata.get("task_active", 0.0)
        ),
        "incoming_task_temperature": float(
            metadata.get("task_temperature", 0.0)
        ),
        "incoming_median_task_jsd": float(
            metadata.get("median_task_jsd", 0.0)
        ),
        "incoming_route_l1_from_structure": float(
            metadata.get("route_l1_from_structure", 0.0)
        ),
        "incoming_self_weight": float(
            metadata.get("self_weight", 0.0)
        ),
        "incoming_effective_neighbors": float(
            metadata.get("effective_neighbors", 0.0)
        ),
    }

    if args.scr_mix == 0.0 or round_index == 0:
        model.load_shared_state(runtime.incoming_global)
        return clone_state(runtime.incoming_global), {
            "decision": "degenerate_global",
            "accepted": 0,
            "calibration_lcb": 0.0,
            "calibration_mean_loss_gain": 0.0,
            "calibration_gain_std": 0.0,
            "calibration_n": 0,
            "global_calibration_macro_f1": float("nan"),
            "candidate_calibration_macro_f1": float("nan"),
            "candidate_test_macro_f1_gain_diagnostic": 0.0,
            **common,
        }

    global_calibration, global_losses = evaluate_core(
        model,
        data,
        calibration_mask,
        runtime.incoming_global,
        gamma=1.0,
        rank=1,
    )
    candidate_calibration, candidate_losses = evaluate_core(
        model,
        data,
        calibration_mask,
        runtime.incoming_candidate,
        gamma=1.0,
        rank=1,
    )
    global_test, _ = evaluate_core(
        model,
        data,
        test_mask,
        runtime.incoming_global,
        gamma=1.0,
        rank=1,
    )
    candidate_test, _ = evaluate_core(
        model,
        data,
        test_mask,
        runtime.incoming_candidate,
        gamma=1.0,
        rank=1,
    )

    statistics = base.paired_bootstrap_lcb(
        global_losses - candidate_losses,
        delta=args.gate_delta,
        candidate_count=1,
        bootstrap_samples=args.gate_bootstrap_samples,
        clip=args.gate_loss_clip,
        seed=(
            args.seed * 1_000_003
            + runtime.graph.client_id * 10_007
            + round_index * 101
            + 97
        ),
    )

    if not args.gate_enabled:
        accepted = True
        decision = "ungated_candidate"
    elif round_index < args.gate_warmup:
        accepted = False
        decision = "warmup_global"
    else:
        accepted = (
            float(statistics["lcb"]) > args.gate_min_gain
            and float(candidate_calibration["macro_f1"])
            + args.gate_f1_tolerance
            >= float(global_calibration["macro_f1"])
        )
        decision = (
            "safe_accept"
            if accepted
            else "safe_reject"
        )

    selected = (
        runtime.incoming_candidate
        if accepted
        else runtime.incoming_global
    )
    model.load_shared_state(selected)

    return clone_state(selected), {
        "decision": decision,
        "accepted": int(accepted),
        "calibration_lcb": float(statistics["lcb"]),
        "calibration_mean_loss_gain": float(
            statistics["mean"]
        ),
        "calibration_gain_std": float(
            statistics["std"]
        ),
        "calibration_n": int(statistics["n"]),
        "global_calibration_macro_f1": float(
            global_calibration["macro_f1"]
        ),
        "candidate_calibration_macro_f1": float(
            candidate_calibration["macro_f1"]
        ),
        "candidate_test_macro_f1_gain_diagnostic": float(
            candidate_test["macro_f1"]
            - global_test["macro_f1"]
        ),
        **common,
    }


def prepare_output(args: argparse.Namespace) -> Path:
    output = Path(args.result_root) / args.exp_name
    if output.exists():
        if args.force:
            shutil.rmtree(output)
        elif (output / "run_complete.json").is_file():
            raise FileExistsError(output)
        else:
            raise RuntimeError(
                f"incomplete output exists: {output}"
            )
    output.mkdir(parents=True)
    return output


def run(args: argparse.Namespace) -> None:
    args.method = "fedsla_scr_v2"
    seed_all(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}"
        if args.use_cuda and torch.cuda.is_available()
        else "cpu"
    )
    output = prepare_output(args)
    (output / "config.json").write_text(
        json.dumps(
            vars(args),
            indent=2,
            sort_keys=True,
        ),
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
    clients, _ = initialize_clients(graphs, args)

    structure_summaries = []
    for graph in graphs:
        summary = spectral_summary(
            graph.data,
            degree=args.spectral_degree,
            bands=args.spectral_bands,
            probes=args.spectral_probes,
            seed=(
                args.spectral_seed
                + graph.client_id * 1009
            ),
        )
        structure_summaries.append(summary)
        append_csv(
            output / "spectral_summaries.csv",
            {
                "client_id": graph.client_id,
                "dataset": graph.dataset_name,
                "scenario": args.scenario,
                "seed": args.seed,
                "num_nodes": graph.data.num_nodes,
                "num_edges": graph.data.edge_index.size(1),
                "homophily_diagnostic": graph.homophily,
                "spectral_entropy": summary["entropy"],
                "spectral_centroid": summary["centroid"],
                "spectral_low_mass": summary["low_mass"],
                "spectral_high_mass": summary["high_mass"],
                "moments": json.dumps(
                    summary["moments"].tolist()
                ),
                "band_centers": json.dumps(
                    summary["centers"].tolist()
                ),
                "histogram": json.dumps(
                    summary["histogram"].tolist()
                ),
            },
        )

    structure_histograms = torch.stack(
        [
            summary["histogram"]
            for summary in structure_summaries
        ]
    )
    sample_counts = [
        float(graph.train_count)
        for graph in graphs
    ]

    print("=" * 80)
    print(
        "FedSLA-SCR-v2 "
        f"scenario={args.scenario} seed={args.seed} "
        f"rounds={args.rounds} mix={args.scr_mix:g} "
        f"structure_temp={args.spectral_temperature:g} "
        f"topk={args.spectral_topk} "
        f"task_power={args.task_power:g} "
        f"task_ema={args.task_ema:g} "
        f"gate={int(args.gate_enabled)}"
    )
    print("=" * 80)

    for round_index in range(args.rounds):
        uploads: List[TensorState] = []
        round_rows: List[Dict[str, object]] = []
        gate_rows: List[Dict[str, object]] = []
        task_rows: List[Dict[str, object]] = []
        task_summaries: List[torch.Tensor] = []

        for runtime in clients:
            graph = runtime.graph
            seed_all(
                args.seed * 100003
                + round_index * 1009
                + graph.client_id * 17
                + 53
            )
            model = base.model_for_client(
                graph,
                args,
                "lowrank",
            ).to(device)
            model.load_state_dict(
                runtime.state,
                strict=True,
            )

            data = graph.data.to(device)
            train_mask = graph.train_mask.to(device)
            calibration_mask = (
                graph.calibration_mask.to(device)
            )
            val_mask = graph.val_mask.to(device)
            test_mask = graph.test_mask.to(device)

            _, gate = choose_core(
                model,
                data,
                calibration_mask,
                test_mask,
                runtime,
                args,
                round_index,
            )
            gate_row = {
                "round": round_index,
                "client_id": graph.client_id,
                "dataset": graph.dataset_name,
                "scenario": args.scenario,
                "seed": args.seed,
                "method": "fedsla_scr_v2",
                "scr_mix": args.scr_mix,
                "spectral_temperature": (
                    args.spectral_temperature
                ),
                "spectral_topk": args.spectral_topk,
                "task_power": args.task_power,
                "task_ema": args.task_ema,
                "task_temperature_scale": (
                    args.task_temperature_scale
                ),
                "gate_enabled": int(args.gate_enabled),
                **gate,
            }
            append_csv(
                output / "gate_decisions.csv",
                gate_row,
            )
            gate_rows.append(gate_row)

            training_seed = (
                args.seed * 10_000_019
                + round_index * 100_003
                + graph.client_id * 1_009
                + 701
            )
            seed_all(training_seed)
            base.train_base(
                model,
                data,
                train_mask,
                args,
            )
            shared_upload = model.shared_state()

            seed_all(training_seed + 5_000_003)
            base.train_adapter(
                model,
                data,
                train_mask,
                args,
            )

            task = adapter_task_demand_summary(
                model,
                effective_rank=1,
                previous=runtime.task_summary,
                ema_decay=args.task_ema,
            )
            runtime.task_summary = task["summary"].clone()
            task_summaries.append(task["summary"].clone())
            task_row = {
                "round": round_index,
                "client_id": graph.client_id,
                "dataset": graph.dataset_name,
                "scenario": args.scenario,
                "seed": args.seed,
                "informative": int(task["informative"]),
                "raw_energy": task["raw_energy"],
                "positive_mass": task["positive_mass"],
                "negative_mass": task["negative_mass"],
                "task_entropy": task["entropy"],
                "task_order_centroid": task[
                    "order_centroid"
                ],
                "task_l1_change": task["l1_change"],
                "task_summary_upload_floats": task[
                    "upload_floats"
                ],
                "task_summary": json.dumps(
                    task["summary"].tolist(),
                    separators=(",", ":"),
                ),
            }
            append_csv(
                output / "task_demand_summaries.csv",
                task_row,
            )
            task_rows.append(task_row)

            base_val = base.evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=0.0,
                rank=0,
            )
            personalized_val = base.evaluate_candidate(
                model,
                data,
                val_mask,
                gamma=1.0,
                rank=1,
            )
            base_test = base.evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=0.0,
                rank=0,
            )
            personalized_test = base.evaluate_candidate(
                model,
                data,
                test_mask,
                gamma=1.0,
                rank=1,
            )

            runtime.state = base.cpu_state(model)
            uploads.append(shared_upload)

            row = {
                "round": round_index,
                "client_id": graph.client_id,
                "dataset": graph.dataset_name,
                "scenario": args.scenario,
                "seed": args.seed,
                "method": "fedsla_scr_v2",
                "scr_mix": args.scr_mix,
                "spectral_temperature": (
                    args.spectral_temperature
                ),
                "spectral_topk": args.spectral_topk,
                "task_power": args.task_power,
                "task_ema": args.task_ema,
                "gate_enabled": int(args.gate_enabled),
                "gate_accepted": gate["accepted"],
                "gate_calibration_lcb": gate[
                    "calibration_lcb"
                ],
                "gate_test_gain_diagnostic": gate[
                    "candidate_test_macro_f1_gain_diagnostic"
                ],
                "incoming_task_active": gate[
                    "incoming_task_active"
                ],
                "incoming_route_l1_from_structure": gate[
                    "incoming_route_l1_from_structure"
                ],
                "homophily": graph.homophily,
                "train_count": int(train_mask.sum()),
                "selected_rank": 1,
                "selected_gamma": 1.0,
                "effective_adapter_params": (
                    model.effective_adapter_parameter_count(1)
                ),
                "task_summary_upload_floats": task[
                    "upload_floats"
                ],
                "shared_core_params": sum(
                    value.numel()
                    for value in shared_upload.values()
                ),
                "upload_params": sum(
                    value.numel()
                    for value in shared_upload.values()
                ),
                "base_val_macro_f1": base_val["macro_f1"],
                "val_macro_f1": personalized_val[
                    "macro_f1"
                ],
                "val_macro_f1_gain": (
                    personalized_val["macro_f1"]
                    - base_val["macro_f1"]
                ),
                "base_test_macro_f1": base_test[
                    "macro_f1"
                ],
                "test_macro_f1": personalized_test[
                    "macro_f1"
                ],
                "test_macro_f1_gain": (
                    personalized_test["macro_f1"]
                    - base_test["macro_f1"]
                ),
                "test_accuracy": personalized_test[
                    "accuracy"
                ],
            }
            append_csv(
                output / "client_metrics.csv",
                row,
            )
            round_rows.append(row)

            model.cpu()
            graph.data = data.cpu()
            del model, data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        global_state = base.weighted_average_states(
            uploads,
            sample_counts,
        )
        task_matrix = torch.stack(task_summaries, dim=0)
        routing = build_structure_task_route(
            structure_histograms,
            task_matrix,
            sample_counts,
            structure_temperature=(
                args.spectral_temperature
            ),
            topk=args.spectral_topk,
            mix_strength=args.scr_mix,
            task_power=args.task_power,
            task_temperature_scale=(
                args.task_temperature_scale
            ),
            task_temperature_minimum=(
                args.task_temperature_minimum
            ),
            task_jsd_activation_threshold=(
                args.task_jsd_activation_threshold
            ),
        )
        mixed_route = routing["mixed_route"]
        candidates = [
            aggregate_states(uploads, mixed_route[index])
            for index in range(len(clients))
        ]
        route_stats = [
            route_statistics(mixed_route, index)
            for index in range(len(clients))
        ]

        for target, runtime in enumerate(clients):
            runtime.incoming_global = clone_state(
                global_state
            )
            runtime.incoming_candidate = clone_state(
                candidates[target]
            )
            runtime.incoming_route_metadata = {
                "task_active": float(
                    routing["task_active"]
                ),
                "task_temperature": float(
                    routing["task_temperature"]
                ),
                "median_task_jsd": float(
                    routing["median_task_jsd"]
                ),
                "route_l1_from_structure": float(
                    torch.sum(
                        torch.abs(
                            routing["mixed_route"][target]
                            - routing[
                                "structure_only_mixed_route"
                            ][target]
                        )
                    )
                ),
                "self_weight": float(
                    route_stats[target]["self_weight"]
                ),
                "effective_neighbors": float(
                    route_stats[target][
                        "effective_neighbors"
                    ]
                ),
            }

            for source, source_runtime in enumerate(clients):
                append_csv(
                    output / "joint_spectral_routes.csv",
                    {
                        "route_built_round": round_index,
                        "applies_to_round": round_index + 1,
                        "scenario": args.scenario,
                        "seed": args.seed,
                        "target_client_id": target,
                        "target_dataset": runtime.graph.dataset_name,
                        "source_client_id": source,
                        "source_dataset": (
                            source_runtime.graph.dataset_name
                        ),
                        "sample_prior": float(
                            routing["prior"][source]
                        ),
                        "structure_jsd": float(
                            routing["structure_jsd"][
                                target,
                                source,
                            ]
                        ),
                        "task_jsd": float(
                            routing["task_jsd"][
                                target,
                                source,
                            ]
                        ),
                        "structure_compatibility": float(
                            routing[
                                "structure_compatibility"
                            ][target, source]
                        ),
                        "task_compatibility": float(
                            routing["task_compatibility"][
                                target,
                                source,
                            ]
                        ),
                        "joint_compatibility": float(
                            routing["joint_compatibility"][
                                target,
                                source,
                            ]
                        ),
                        "structure_only_weight": float(
                            routing[
                                "structure_only_mixed_route"
                            ][target, source]
                        ),
                        "joint_route_weight": float(
                            mixed_route[target, source]
                        ),
                        "task_active": int(
                            routing["task_active"]
                        ),
                        "task_temperature": float(
                            routing["task_temperature"]
                        ),
                        "median_task_jsd": float(
                            routing["median_task_jsd"]
                        ),
                        "is_self": int(target == source),
                        "same_homophily_regime_diagnostic": int(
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

        accepted = [
            row for row in gate_rows
            if row["accepted"] == 1
        ]
        rejected = [
            row for row in gate_rows
            if row["accepted"] == 0
        ]
        false_accept = [
            row for row in accepted
            if row[
                "candidate_test_macro_f1_gain_diagnostic"
            ]
            < 0.0
        ]
        false_reject = [
            row for row in rejected
            if row["decision"] == "safe_reject"
            and row[
                "candidate_test_macro_f1_gain_diagnostic"
            ]
            > 0.0
        ]

        summary = {
            "round": round_index,
            "scenario": args.scenario,
            "seed": args.seed,
            "method": "fedsla_scr_v2",
            "scr_mix": args.scr_mix,
            "spectral_temperature": (
                args.spectral_temperature
            ),
            "spectral_topk": args.spectral_topk,
            "task_power": args.task_power,
            "task_ema": args.task_ema,
            "task_temperature_scale": (
                args.task_temperature_scale
            ),
            "gate_enabled": int(args.gate_enabled),
            "mean_val_macro_f1": average(
                row["val_macro_f1"]
                for row in round_rows
            ),
            "mean_test_macro_f1": average(
                row["test_macro_f1"]
                for row in round_rows
            ),
            "worst_test_macro_f1": min(
                row["test_macro_f1"]
                for row in round_rows
            ),
            "mean_client_adapter_gain": average(
                row["test_macro_f1_gain"]
                for row in round_rows
            ),
            "gate_accept_rate": average(
                row["accepted"]
                for row in gate_rows
            ),
            "mean_gate_lcb": average(
                row["calibration_lcb"]
                for row in gate_rows
            ),
            "mean_candidate_test_gain_diagnostic": average(
                row[
                    "candidate_test_macro_f1_gain_diagnostic"
                ]
                for row in gate_rows
            ),
            "false_accept_rate_diagnostic": (
                len(false_accept) / len(accepted)
                if accepted
                else 0.0
            ),
            "false_reject_rate_diagnostic": (
                len(false_reject) / len(rejected)
                if rejected
                else 0.0
            ),
            "task_informative_rate": average(
                row["informative"] for row in task_rows
            ),
            "mean_task_entropy": average(
                row["task_entropy"] for row in task_rows
            ),
            "mean_task_l1_change": average(
                row["task_l1_change"] for row in task_rows
            ),
            "task_active": int(routing["task_active"]),
            "task_temperature": float(
                routing["task_temperature"]
            ),
            "median_task_jsd": float(
                routing["median_task_jsd"]
            ),
            "mean_route_l1_from_structure": float(
                routing["mean_route_l1_from_structure"]
            ),
            "mean_self_weight": average(
                value["self_weight"]
                for value in route_stats
            ),
            "mean_effective_neighbors": average(
                value["effective_neighbors"]
                for value in route_stats
            ),
            "mean_route_entropy": average(
                value["normalized_entropy"]
                for value in route_stats
            ),
            "mean_positive_edge_count": average(
                value["positive_edge_count"]
                for value in route_stats
            ),
            "task_summary_upload_floats_per_client": int(
                task_rows[0][
                    "task_summary_upload_floats"
                ]
            ),
        }
        append_csv(output / "metrics.csv", summary)
        print(
            f"round={round_index:03d} "
            f"val={summary['mean_val_macro_f1']:.4f} "
            f"test={summary['mean_test_macro_f1']:.4f} "
            f"worst={summary['worst_test_macro_f1']:.4f} "
            f"gate={summary['gate_accept_rate']:.3f} "
            f"task_jsd={summary['median_task_jsd']:.6f} "
            f"route_l1={summary['mean_route_l1_from_structure']:.3f}"
        )

    (output / "run_complete.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "method": "fedsla_scr_v2",
                "scenario": args.scenario,
                "seed": args.seed,
                "rounds": args.rounds,
                "scr_mix": args.scr_mix,
                "spectral_temperature": (
                    args.spectral_temperature
                ),
                "spectral_topk": args.spectral_topk,
                "task_power": args.task_power,
                "task_ema": args.task_ema,
                "task_temperature_scale": (
                    args.task_temperature_scale
                ),
                "gate_enabled": args.gate_enabled,
                "private_adapter_params": 138,
                "task_summary_upload_floats": (
                    2 * args.order_count
                ),
                "shared_core_params": 8330,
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
    parser.add_argument(
        "--data-root",
        default="./data/fedsla_xn",
    )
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
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4,
    )

    parser.add_argument("--adapter-rank", type=int, default=1)
    parser.add_argument("--adapter-epochs", type=int, default=2)
    parser.add_argument("--adapter-lr", type=float, default=0.01)
    parser.add_argument(
        "--adapter-weight-decay",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--adapter-train-gamma",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--adapter-gamma",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--spectral-degree",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--spectral-bands",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--spectral-probes",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--spectral-seed",
        type=int,
        default=20260726,
    )
    parser.add_argument(
        "--spectral-temperature",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--spectral-topk",
        type=int,
        default=3,
    )
    parser.add_argument("--scr-mix", type=float, default=0.5)

    parser.add_argument("--task-power", type=float, default=1.0)
    parser.add_argument("--task-ema", type=float, default=0.8)
    parser.add_argument(
        "--task-temperature-scale",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--task-temperature-minimum",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--task-jsd-activation-threshold",
        type=float,
        default=1e-6,
    )

    parser.add_argument("--gate-enabled", type=int, default=1)
    parser.add_argument("--gate-warmup", type=int, default=5)
    parser.add_argument("--gate-delta", type=float, default=0.05)
    parser.add_argument("--gate-min-gain", type=float, default=0.0)
    parser.add_argument(
        "--gate-bootstrap-samples",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--gate-loss-clip",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--gate-f1-tolerance",
        type=float,
        default=0.0,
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
    arguments.gate_enabled = bool(arguments.gate_enabled)
    arguments.method = "fedsla_scr_v2"

    # Compatibility fields used by the frozen FedSLA-XN helper functions.
    arguments.gamma_candidates = "0,1"
    arguments.rank_candidates = "0,1"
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
