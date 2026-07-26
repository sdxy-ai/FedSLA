#!/usr/bin/env python3
"""Prove that Ditto personalization does not perturb its global branch."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import torch


ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "scripts" / "run_fedsla_xn.py"
DITTO_PATH = ROOT / "scripts" / "run_ditto_core.py"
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


base = load_module("_ditto_lockstep_base", BASE_PATH)
ditto = load_module("_ditto_lockstep_runner", DITTO_PATH)
TensorState = Dict[str, torch.Tensor]


def clone(state: Mapping[str, torch.Tensor]) -> TensorState:
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
    }


def compare_states(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    *,
    round_index: int,
    client_id: int,
    scope: str,
    exact: bool,
    atol: float,
    rtol: float,
    rows: List[Dict[str, object]],
) -> bool:
    if set(left) != set(right):
        return False
    passed_all = True
    for name in sorted(left):
        a = left[name].detach().cpu()
        b = right[name].detach().cpu()
        diff = (
            a.to(torch.float64) - b.to(torch.float64)
        ).abs()
        max_abs = float(diff.max()) if diff.numel() else 0.0
        passed = (
            torch.equal(a, b)
            if exact
            else torch.allclose(
                a,
                b,
                atol=atol,
                rtol=rtol,
                equal_nan=True,
            )
        )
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
        passed_all = passed_all and bool(passed)
    return passed_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="mix6")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--use-cuda", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--require-exact", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-7)
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument(
        "--output",
        default="results/ditto_global_lockstep.csv",
    )
    parser.add_argument("--data-root", default="./data/fedsla_xn")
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
    parser.add_argument("--calibration-ratio", type=float, default=0.10)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.40)
    parser.add_argument("--hetero-threshold", type=float, default=0.50)
    args = parser.parse_args()
    args.use_cuda = bool(args.use_cuda)
    args.require_exact = bool(args.require_exact)
    args.method = "shared"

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
    shared_clients, initial_global = (
        base.initialize_runtime_clients(graphs, args)
    )
    if initial_global is None:
        raise RuntimeError("Missing global state")

    ditto_clients, ditto_global = (
        ditto.initialize_runtime_clients(graphs, args)
    )
    # Force both paths to the exact same initial objects.
    for shared_runtime, ditto_runtime in zip(
        shared_clients,
        ditto_clients,
    ):
        ditto_runtime.global_branch_state = clone(
            shared_runtime.state
        )
    shared_global = clone(initial_global)
    ditto_global = clone(initial_global)

    rows: List[Dict[str, object]] = []
    overall = True

    for round_index in range(args.rounds):
        shared_uploads = []
        ditto_uploads = []
        weights = []

        for shared_runtime, ditto_runtime in zip(
            shared_clients,
            ditto_clients,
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
                graph, args, "none"
            ).to(device)
            shared_model.load_state_dict(
                shared_runtime.state,
                strict=True,
            )
            shared_model.load_shared_state(shared_global)

            base.seed_everything(construction_seed)
            ditto_model = base.model_for_client(
                graph, args, "none"
            ).to(device)
            ditto_model.load_state_dict(
                ditto_runtime.global_branch_state,
                strict=True,
            )
            ditto_model.load_shared_state(ditto_global)

            data = graph.data.to(device)
            train_mask = graph.train_mask.to(device)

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
            base.train_base(
                ditto_model,
                data,
                train_mask,
                args,
            )

            shared_state = base.cpu_state(shared_model)
            ditto_global_branch_state = base.cpu_state(
                ditto_model
            )
            shared_upload = shared_model.shared_state()
            ditto_upload = ditto_model.shared_state()

            overall = compare_states(
                shared_state,
                ditto_global_branch_state,
                round_index=round_index,
                client_id=client_id,
                scope="global_branch_state",
                exact=args.require_exact,
                atol=args.atol,
                rtol=args.rtol,
                rows=rows,
            ) and overall
            overall = compare_states(
                shared_upload,
                ditto_upload,
                round_index=round_index,
                client_id=client_id,
                scope="shared_upload_state",
                exact=args.require_exact,
                atol=args.atol,
                rtol=args.rtol,
                rows=rows,
            ) and overall

            # Run personalization only on the Ditto path, then discard its
            # modified full model and retain the saved global branch state.
            ditto_model.load_shared_state(
                ditto_runtime.personal_core_state
            )
            base.seed_everything(training_seed + 7_000_003)
            ditto.train_personal_core(
                ditto_model,
                data,
                train_mask,
                ditto_global,
                args,
            )
            ditto_runtime.personal_core_state = (
                ditto_model.shared_state()
            )

            shared_runtime.state = shared_state
            ditto_runtime.global_branch_state = (
                ditto_global_branch_state
            )
            shared_uploads.append(shared_upload)
            ditto_uploads.append(ditto_upload)
            weights.append(float(graph.train_count))

            shared_model.cpu()
            ditto_model.cpu()
            graph.data = data.cpu()
            del shared_model, ditto_model, data

        shared_global = base.weighted_average_states(
            shared_uploads,
            weights,
        )
        ditto_global = base.weighted_average_states(
            ditto_uploads,
            weights,
        )
        overall = compare_states(
            shared_global,
            ditto_global,
            round_index=round_index,
            client_id=-1,
            scope="aggregated_global_state",
            exact=args.require_exact,
            atol=args.atol,
            rtol=args.rtol,
            rows=rows,
        ) and overall

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    failures = [row for row in rows if row["status"] == "FAIL"]
    max_abs = max(
        float(row["max_abs_diff"]) for row in rows
    )
    print("=" * 78)
    print("Ditto-Core global-branch lockstep test")
    print(
        f"scenario={args.scenario} seed={args.seed} "
        f"rounds={args.rounds} device={device}"
    )
    print(
        f"comparison_rows={len(rows)} "
        f"failed_rows={len(failures)} "
        f"max_abs_diff={max_abs:.9g}"
    )
    print(f"details={output}")

    if not overall or failures:
        print("[DITTO GLOBAL LOCKSTEP FAIL]")
        for row in failures[:30]:
            print(row)
        raise SystemExit(1)

    print(
        "[DITTO GLOBAL LOCKSTEP PASS] Personalization does not "
        "perturb the Shared-Cheb global branch"
    )


if __name__ == "__main__":
    main()
