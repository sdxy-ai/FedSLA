#!/usr/bin/env python3
"""CPU lockstep proof: alpha=0, lambda=0 equals Shared-Cheb."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Mapping

import torch


ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "scripts" / "run_fedsla_xn.py"
PFED_PATH = ROOT / "scripts" / "run_pfedgraph_core.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_module("_pfed_lockstep_base", BASE_PATH)
pfed = load_module("_pfed_lockstep_runner", PFED_PATH)
from scripts.pfedgraph_core_utils import (  # noqa: E402
    build_personalized_aggregates,
    clone_state,
    cosine_similarity_matrix,
    infer_collaboration_graph,
    state_vectors,
)


TensorState = Dict[str, torch.Tensor]


def compare_states(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    *,
    round_index: int,
    client_id: int,
    scope: str,
    rows: List[Dict[str, object]],
) -> bool:
    if set(left) != set(right):
        return False
    passed_all = True
    for name in sorted(left):
        a = left[name].detach().cpu()
        b = right[name].detach().cpu()
        passed = torch.equal(a, b)
        difference = (
            a.to(torch.float64) - b.to(torch.float64)
        ).abs()
        max_abs = float(difference.max()) if difference.numel() else 0.0
        rows.append(
            {
                "round": round_index,
                "client_id": client_id,
                "scope": scope,
                "tensor": name,
                "max_abs_diff": max_abs,
                "status": "PASS" if passed else "FAIL",
            }
        )
        passed_all = passed_all and passed
    return passed_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="mix6")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--data-root", default="./data/fedsla_xn")
    parser.add_argument(
        "--output",
        default="results/pfedgraph_fedavg_lockstep.csv",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--order-count", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--local-lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--adapter-rank", type=int, default=1)
    parser.add_argument("--graph-alpha", type=float, default=0.0)
    parser.add_argument("--graph-lambda", type=float, default=0.0)
    parser.add_argument(
        "--similarity-source",
        default="delta_initial",
    )
    parser.add_argument("--train-ratio", type=float, default=0.30)
    parser.add_argument("--calibration-ratio", type=float, default=0.10)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.40)
    parser.add_argument("--hetero-threshold", type=float, default=0.50)
    args = parser.parse_args()
    args.method = "shared"
    args.use_cuda = False
    args.gpu = 0

    if args.graph_alpha != 0.0 or args.graph_lambda != 0.0:
        raise ValueError("Lockstep requires alpha=0 and lambda=0")

    base.seed_everything(args.seed)
    graphs = base.build_scenario_clients(
        args.scenario,
        data_root=args.data_root,
        seed=args.seed,
        train_ratio=args.train_ratio,
        calibration_ratio=args.calibration_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    shared_clients, initial_global = (
        base.initialize_runtime_clients(graphs, args)
    )
    if initial_global is None:
        raise RuntimeError("Missing initial global state")

    args.method = "pfedgraph"
    pfed_clients, pfed_initial = (
        pfed.initialize_runtime_clients(graphs, args)
    )
    # Force exact common initialization from the frozen Shared path.
    for shared_runtime, pfed_runtime in zip(
        shared_clients,
        pfed_clients,
    ):
        pfed_runtime.state = clone_state(shared_runtime.state)
        pfed_runtime.incoming_core_state = clone_state(
            initial_global
        )
    pfed_initial = clone_state(initial_global)
    shared_global = clone_state(initial_global)

    rows: List[Dict[str, object]] = []
    overall = True
    sample_counts = [
        float(graph.train_count) for graph in graphs
    ]

    for round_index in range(args.rounds):
        shared_uploads = []
        pfed_uploads = []
        incoming_snapshots = []
        weights = []

        for shared_runtime, pfed_runtime in zip(
            shared_clients,
            pfed_clients,
        ):
            graph = shared_runtime.graph
            client_id = int(graph.client_id)
            construction_seed = (
                args.seed * 100003
                + round_index * 1009
                + client_id * 17
                + 53
            )

            base.seed_everything(construction_seed)
            shared_model = base.model_for_client(
                graph,
                args,
                "none",
            )
            shared_model.load_state_dict(
                shared_runtime.state,
                strict=True,
            )
            shared_model.load_shared_state(shared_global)

            base.seed_everything(construction_seed)
            pfed_model = base.model_for_client(
                graph,
                args,
                "none",
            )
            pfed_model.load_state_dict(
                pfed_runtime.state,
                strict=True,
            )
            pfed_model.load_shared_state(
                pfed_runtime.incoming_core_state
            )
            incoming_snapshots.append(
                clone_state(
                    pfed_runtime.incoming_core_state
                )
            )

            data = graph.data
            training_seed = (
                args.seed * 10_000_019
                + round_index * 100_003
                + client_id * 1_009
                + 701
            )
            base.seed_everything(training_seed)
            base.train_base(
                shared_model,
                data,
                graph.train_mask,
                args,
            )
            base.seed_everything(training_seed)
            pfed.train_pfedgraph_core(
                pfed_model,
                data,
                graph.train_mask,
                pfed_runtime.incoming_core_state,
                args,
                round_index=round_index,
            )

            shared_state = base.cpu_state(shared_model)
            pfed_state = base.cpu_state(pfed_model)
            shared_upload = shared_model.shared_state()
            pfed_upload = pfed_model.shared_state()

            overall = compare_states(
                shared_state,
                pfed_state,
                round_index=round_index,
                client_id=client_id,
                scope="client_state",
                rows=rows,
            ) and overall
            overall = compare_states(
                shared_upload,
                pfed_upload,
                round_index=round_index,
                client_id=client_id,
                scope="shared_upload",
                rows=rows,
            ) and overall

            shared_runtime.state = shared_state
            pfed_runtime.state = pfed_state
            shared_uploads.append(shared_upload)
            pfed_uploads.append(pfed_upload)
            weights.append(float(graph.train_count))

        shared_global = base.weighted_average_states(
            shared_uploads,
            weights,
        )

        vectors = state_vectors(
            pfed_uploads,
            similarity_source=args.similarity_source,
            initial_state=pfed_initial,
            incoming_states=incoming_snapshots,
        )
        similarity = cosine_similarity_matrix(vectors)
        collaboration_graph, _ = infer_collaboration_graph(
            similarity,
            sample_counts,
            alpha=0.0,
        )
        aggregates = build_personalized_aggregates(
            pfed_uploads,
            collaboration_graph,
            raw_sample_counts_for_alpha_zero=sample_counts,
            alpha=0.0,
        )

        for client_id, aggregate in enumerate(aggregates):
            overall = compare_states(
                shared_global,
                aggregate,
                round_index=round_index,
                client_id=client_id,
                scope="next_incoming_core",
                rows=rows,
            ) and overall
            pfed_clients[
                client_id
            ].incoming_core_state = clone_state(aggregate)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    failures = [row for row in rows if row["status"] == "FAIL"]
    max_abs = max(float(row["max_abs_diff"]) for row in rows)
    print("=" * 78)
    print("pFedGraph-Core -> Shared-Cheb lockstep")
    print(
        f"scenario={args.scenario} seed={args.seed} "
        f"rounds={args.rounds} device=cpu"
    )
    print(
        f"comparison_rows={len(rows)} "
        f"failed_rows={len(failures)} "
        f"max_abs_diff={max_abs:.9g}"
    )
    print(f"details={output}")
    if not overall or failures:
        print("[PFEDGRAPH FEDAVG LOCKSTEP FAIL]")
        for row in failures[:30]:
            print(row)
        raise SystemExit(1)
    print(
        "[PFEDGRAPH FEDAVG LOCKSTEP PASS] "
        "alpha=0, lambda=0 exactly equals Shared-Cheb"
    )


if __name__ == "__main__":
    main()
