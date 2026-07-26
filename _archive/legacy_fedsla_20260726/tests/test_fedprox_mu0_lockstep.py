#!/usr/bin/env python3
"""Authoritative lockstep degeneration test for FedProx-Core(mu=0).

The test executes Shared-Cheb and FedProx-Core(mu=0) inside one Python process,
from identical client/global states, with the RNG reset to the same value before
each corresponding local update. It covers multiple communication rounds and
compares:

1. every client model tensor after local training;
2. every uploaded shared-core tensor;
3. validation/test metrics;
4. the aggregated global shared core.

For a bitwise proof, run on CPU with --require-exact 1.
For a same-process GPU diagnostic, use --use-cuda 1 and the default allclose
tolerances.
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = REPO_ROOT / "scripts" / "run_fedsla_xn.py"
FEDPROX_PATH = REPO_ROOT / "scripts" / "run_fedprox_core.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_module("_lockstep_frozen_runner", BASE_PATH)
fedprox = load_module("_lockstep_fedprox_runner", FEDPROX_PATH)

TensorState = Dict[str, torch.Tensor]


def clone_state(state: Mapping[str, torch.Tensor]) -> TensorState:
    return {
        name: value.detach().cpu().clone()
        for name, value in state.items()
    }


def compare_tensor(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    require_exact: bool,
    atol: float,
    rtol: float,
) -> Tuple[bool, float, float]:
    left_cpu = left.detach().cpu()
    right_cpu = right.detach().cpu()
    if left_cpu.shape != right_cpu.shape or left_cpu.dtype != right_cpu.dtype:
        return False, float("inf"), float("inf")

    diff = (
        left_cpu.to(torch.float64)
        - right_cpu.to(torch.float64)
    ).abs()
    max_abs = float(diff.max()) if diff.numel() else 0.0
    denom = torch.maximum(
        left_cpu.to(torch.float64).abs(),
        right_cpu.to(torch.float64).abs(),
    ).clamp_min(1e-30)
    max_rel = float((diff / denom).max()) if diff.numel() else 0.0

    if require_exact:
        passed = torch.equal(left_cpu, right_cpu)
    else:
        passed = torch.allclose(
            left_cpu,
            right_cpu,
            atol=atol,
            rtol=rtol,
            equal_nan=True,
        )
    return bool(passed), max_abs, max_rel


def compare_states(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    *,
    round_index: int,
    client_id: int,
    scope: str,
    require_exact: bool,
    atol: float,
    rtol: float,
    rows: List[Dict[str, object]],
) -> bool:
    if set(left) != set(right):
        rows.append(
            {
                "round": round_index,
                "client_id": client_id,
                "scope": scope,
                "tensor": "<keys>",
                "max_abs_diff": "",
                "max_rel_diff": "",
                "status": "FAIL",
            }
        )
        return False

    passed_all = True
    for name in sorted(left):
        passed, max_abs, max_rel = compare_tensor(
            left[name],
            right[name],
            require_exact=require_exact,
            atol=atol,
            rtol=rtol,
        )
        rows.append(
            {
                "round": round_index,
                "client_id": client_id,
                "scope": scope,
                "tensor": name,
                "max_abs_diff": max_abs,
                "max_rel_diff": max_rel,
                "status": "PASS" if passed else "FAIL",
            }
        )
        passed_all = passed_all and passed
    return passed_all


def compare_metrics(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    round_index: int,
    client_id: int,
    scope: str,
    require_exact: bool,
    atol: float,
    rtol: float,
    rows: List[Dict[str, object]],
) -> bool:
    passed_all = True
    for name in ("loss", "macro_f1", "accuracy"):
        a = torch.tensor(float(left[name]), dtype=torch.float64)
        b = torch.tensor(float(right[name]), dtype=torch.float64)
        passed, max_abs, max_rel = compare_tensor(
            a,
            b,
            require_exact=require_exact,
            atol=atol,
            rtol=rtol,
        )
        rows.append(
            {
                "round": round_index,
                "client_id": client_id,
                "scope": scope,
                "tensor": name,
                "max_abs_diff": max_abs,
                "max_rel_diff": max_rel,
                "status": "PASS" if passed else "FAIL",
            }
        )
        passed_all = passed_all and passed
    return passed_all


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "round",
        "client_id",
        "scope",
        "tensor",
        "max_abs_diff",
        "max_rel_diff",
        "status",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        choices=["webkb3", "twitch6", "mix6", "mix10"],
        default="mix6",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--use-cuda", type=int, choices=[0, 1], default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--require-exact", type=int, choices=[0, 1], default=1)
    parser.add_argument("--atol", type=float, default=1e-7)
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument(
        "--data-root",
        default="./data/fedsla_xn",
    )
    parser.add_argument(
        "--output",
        default="results/fedprox_mu0_lockstep_details.csv",
    )

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--order-count", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--local-lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--adapter-rank", type=int, default=1)
    parser.add_argument("--fedprox-mu", type=float, default=0.0)

    parser.add_argument("--train-ratio", type=float, default=0.30)
    parser.add_argument("--calibration-ratio", type=float, default=0.10)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.40)
    parser.add_argument("--hetero-threshold", type=float, default=0.50)

    args = parser.parse_args()
    args.use_cuda = bool(args.use_cuda)
    args.require_exact = bool(args.require_exact)
    args.method = "shared"
    return args


def main() -> None:
    args = build_args()
    if args.fedprox_mu != 0.0:
        raise ValueError("This test requires --fedprox-mu 0")

    base.seed_everything(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}"
        if args.use_cuda and torch.cuda.is_available()
        else "cpu"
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

    shared_clients, initial_global = base.initialize_runtime_clients(
        graphs,
        args,
    )
    if initial_global is None:
        raise RuntimeError("Missing initial global shared state")

    prox_clients = copy.deepcopy(shared_clients)
    shared_global = clone_state(initial_global)
    prox_global = clone_state(initial_global)

    detail_rows: List[Dict[str, object]] = []
    overall_pass = True

    for round_index in range(args.rounds):
        shared_uploads: List[TensorState] = []
        prox_uploads: List[TensorState] = []
        weights: List[float] = []

        for shared_runtime, prox_runtime in zip(
            shared_clients,
            prox_clients,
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
            ).to(device)
            shared_model.load_state_dict(
                shared_runtime.state,
                strict=True,
            )
            shared_model.load_shared_state(shared_global)

            base.seed_everything(construction_seed)
            prox_model = base.model_for_client(
                graph,
                args,
                "none",
            ).to(device)
            prox_model.load_state_dict(
                prox_runtime.state,
                strict=True,
            )
            prox_model.load_shared_state(prox_global)

            data = graph.data.to(device)
            train_mask = graph.train_mask.to(device)
            val_mask = graph.val_mask.to(device)
            test_mask = graph.test_mask.to(device)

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
                train_mask,
                args,
            )

            base.seed_everything(training_seed)
            fedprox.train_fedprox_core(
                prox_model,
                data,
                train_mask,
                prox_global,
                args,
            )

            shared_state = base.cpu_state(shared_model)
            prox_state = base.cpu_state(prox_model)
            shared_upload = shared_model.shared_state()
            prox_upload = prox_model.shared_state()

            overall_pass = compare_states(
                shared_state,
                prox_state,
                round_index=round_index,
                client_id=client_id,
                scope="client_model_state",
                require_exact=args.require_exact,
                atol=args.atol,
                rtol=args.rtol,
                rows=detail_rows,
            ) and overall_pass

            overall_pass = compare_states(
                shared_upload,
                prox_upload,
                round_index=round_index,
                client_id=client_id,
                scope="shared_upload_state",
                require_exact=args.require_exact,
                atol=args.atol,
                rtol=args.rtol,
                rows=detail_rows,
            ) and overall_pass

            for split_name, mask in (
                ("val_metrics", val_mask),
                ("test_metrics", test_mask),
            ):
                shared_metrics = base.evaluate_candidate(
                    shared_model,
                    data,
                    mask,
                    gamma=0.0,
                    rank=0,
                )
                prox_metrics = base.evaluate_candidate(
                    prox_model,
                    data,
                    mask,
                    gamma=0.0,
                    rank=0,
                )
                overall_pass = compare_metrics(
                    shared_metrics,
                    prox_metrics,
                    round_index=round_index,
                    client_id=client_id,
                    scope=split_name,
                    require_exact=args.require_exact,
                    atol=args.atol,
                    rtol=args.rtol,
                    rows=detail_rows,
                ) and overall_pass

            shared_runtime.state = shared_state
            prox_runtime.state = prox_state
            shared_uploads.append(shared_upload)
            prox_uploads.append(prox_upload)
            weights.append(float(graph.train_count))

            shared_model.cpu()
            prox_model.cpu()
            graph.data = data.cpu()
            del shared_model, prox_model, data
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        shared_global = base.weighted_average_states(
            shared_uploads,
            weights,
        )
        prox_global = base.weighted_average_states(
            prox_uploads,
            weights,
        )

        overall_pass = compare_states(
            shared_global,
            prox_global,
            round_index=round_index,
            client_id=-1,
            scope="aggregated_global_state",
            require_exact=args.require_exact,
            atol=args.atol,
            rtol=args.rtol,
            rows=detail_rows,
        ) and overall_pass

    output = Path(args.output)
    write_csv(output, detail_rows)

    failures = [
        row for row in detail_rows
        if row["status"] == "FAIL"
    ]
    max_abs = max(
        (
            float(row["max_abs_diff"])
            for row in detail_rows
            if row["max_abs_diff"] not in ("", None)
        ),
        default=0.0,
    )

    print("=" * 78)
    print("FedProx-Core(mu=0) lockstep degeneration test")
    print(
        f"scenario={args.scenario} seed={args.seed} "
        f"rounds={args.rounds} device={device}"
    )
    print(
        f"require_exact={int(args.require_exact)} "
        f"atol={args.atol:g} rtol={args.rtol:g}"
    )
    print(
        f"comparison_rows={len(detail_rows)} "
        f"failed_rows={len(failures)} "
        f"max_abs_diff={max_abs:.9g}"
    )
    print(f"details={output}")

    if not overall_pass or failures:
        print("[LOCKSTEP PARITY FAIL]")
        for row in failures[:30]:
            print(row)
        raise SystemExit(1)

    print(
        "[LOCKSTEP PARITY PASS] FedProx-Core(mu=0) exactly "
        "degenerates to Shared-Cheb"
        if args.require_exact
        else
        "[LOCKSTEP PARITY PASS] FedProx-Core(mu=0) is "
        "numerically equivalent to Shared-Cheb"
    )


if __name__ == "__main__":
    main()
