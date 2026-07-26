#!/usr/bin/env python3
"""Numerical degeneration check: FedProx-Core(mu=0) vs Shared-Cheb.

SHA digests are reported but are not required by default because independent GPU
processes using sparse graph reductions can differ by a few floating-point ulps
while remaining numerically equivalent. The authoritative check is tensor-level
allclose on saved parity states plus metric tolerance.

Use --require-digest-match 1 for strict bitwise checks, preferably on CPU.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import torch


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def keyed(
    rows: Iterable[Dict[str, str]],
    keys: Tuple[str, ...],
) -> Dict[Tuple[str, ...], Dict[str, str]]:
    result: Dict[Tuple[str, ...], Dict[str, str]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        if key in result:
            raise RuntimeError(f"Duplicate row key: {key}")
        result[key] = row
    return result


def close(left: float, right: float, atol: float, rtol: float) -> bool:
    if math.isnan(left) and math.isnan(right):
        return True
    return math.isclose(left, right, abs_tol=atol, rel_tol=rtol)


def parity_file_map(directory: Path) -> Dict[str, Path]:
    parity_dir = directory / "parity_states"
    if not parity_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {parity_dir}. Re-run with XN_SAVE_PARITY_STATES=1."
        )
    result = {path.name: path for path in parity_dir.glob("*.pt")}
    if not result:
        raise RuntimeError(f"No parity state files found in {parity_dir}")
    return result


def max_errors(
    left: torch.Tensor,
    right: torch.Tensor,
) -> Tuple[float, float]:
    left64 = left.detach().cpu().to(torch.float64)
    right64 = right.detach().cpu().to(torch.float64)
    diff = (left64 - right64).abs()
    max_abs = float(diff.max()) if diff.numel() else 0.0
    denom = torch.maximum(
        left64.abs(),
        right64.abs(),
    ).clamp_min(1e-30)
    rel = diff / denom
    max_rel = float(rel.max()) if rel.numel() else 0.0
    return max_abs, max_rel


def compare_state_dicts(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    *,
    atol: float,
    rtol: float,
    scope: str,
    state_file: str,
    details: List[Dict[str, object]],
) -> bool:
    if set(left) != set(right):
        details.append(
            {
                "scope": scope,
                "state_file": state_file,
                "tensor": "<keys>",
                "field": "state_keys",
                "shared": sorted(left),
                "fedprox_mu0": sorted(right),
                "max_abs_diff": "",
                "max_rel_diff": "",
                "status": "FAIL",
            }
        )
        return False

    passed = True
    for name in sorted(left):
        a = left[name]
        b = right[name]
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            details.append(
                {
                    "scope": scope,
                    "state_file": state_file,
                    "tensor": name,
                    "field": "shape_or_dtype",
                    "shared": f"{tuple(a.shape)} {a.dtype}",
                    "fedprox_mu0": f"{tuple(b.shape)} {b.dtype}",
                    "max_abs_diff": "",
                    "max_rel_diff": "",
                    "status": "FAIL",
                }
            )
            passed = False
            continue

        max_abs, max_rel = max_errors(a, b)
        tensor_pass = torch.allclose(
            a.detach().cpu(),
            b.detach().cpu(),
            atol=atol,
            rtol=rtol,
            equal_nan=True,
        )
        details.append(
            {
                "scope": scope,
                "state_file": state_file,
                "tensor": name,
                "field": "tensor_allclose",
                "shared": "",
                "fedprox_mu0": "",
                "max_abs_diff": max_abs,
                "max_rel_diff": max_rel,
                "status": "PASS" if tensor_pass else "FAIL",
            }
        )
        passed = passed and bool(tensor_pass)
    return passed


def write_details(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scope",
        "state_file",
        "tensor",
        "field",
        "shared",
        "fedprox_mu0",
        "max_abs_diff",
        "max_rel_diff",
        "status",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-dir", required=True)
    parser.add_argument("--fedprox-dir", required=True)
    parser.add_argument("--metric-atol", type=float, default=1e-6)
    parser.add_argument("--metric-rtol", type=float, default=1e-6)
    parser.add_argument("--tensor-atol", type=float, default=1e-6)
    parser.add_argument("--tensor-rtol", type=float, default=1e-6)
    # Backward-compatible alias for the old CLI.
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Sets both metric and tensor absolute tolerance.",
    )
    parser.add_argument(
        "--require-digest-match",
        type=int,
        choices=[0, 1],
        default=0,
    )
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    if args.tolerance is not None:
        args.metric_atol = args.tolerance
        args.tensor_atol = args.tolerance

    shared_dir = Path(args.shared_dir)
    fedprox_dir = Path(args.fedprox_dir)
    shared_config = read_json(shared_dir / "config.json")
    fedprox_config = read_json(fedprox_dir / "config.json")

    for field in (
        "scenario",
        "seed",
        "rounds",
        "hidden_dim",
        "num_layers",
        "order_count",
        "dropout",
        "local_epochs",
        "local_lr",
        "weight_decay",
        "train_ratio",
        "calibration_ratio",
        "val_ratio",
        "test_ratio",
    ):
        if shared_config.get(field) != fedprox_config.get(field):
            raise RuntimeError(
                f"Config mismatch for {field}: "
                f"{shared_config.get(field)!r} vs "
                f"{fedprox_config.get(field)!r}"
            )

    mu = float(fedprox_config.get("fedprox_mu", float("nan")))
    if mu != 0.0:
        raise RuntimeError(f"Parity requires fedprox_mu=0, found {mu}")

    details: List[Dict[str, object]] = []
    failures = 0
    digest_mismatch_count = 0

    shared_clients = keyed(
        read_csv(shared_dir / "client_metrics.csv"),
        ("round", "client_id"),
    )
    fedprox_clients = keyed(
        read_csv(fedprox_dir / "client_metrics.csv"),
        ("round", "client_id"),
    )
    if set(shared_clients) != set(fedprox_clients):
        raise RuntimeError("Client row keys differ")

    digest_fields = ("base_state_digest", "shared_upload_digest")
    metric_fields = (
        "calibration_macro_f1",
        "calibration_loss",
        "base_val_macro_f1",
        "val_macro_f1",
        "base_test_macro_f1",
        "test_macro_f1",
        "base_test_accuracy",
        "test_accuracy",
    )

    for key in sorted(shared_clients):
        left = shared_clients[key]
        right = fedprox_clients[key]
        for field in digest_fields:
            matched = left[field] == right[field]
            if not matched:
                digest_mismatch_count += 1
                if args.require_digest_match:
                    failures += 1
            details.append(
                {
                    "scope": "client_digest",
                    "state_file": f"round={key[0]},client={key[1]}",
                    "tensor": "",
                    "field": field,
                    "shared": left[field],
                    "fedprox_mu0": right[field],
                    "max_abs_diff": "",
                    "max_rel_diff": "",
                    "status": (
                        "PASS"
                        if matched or not args.require_digest_match
                        else "FAIL"
                    ),
                }
            )

        for field in metric_fields:
            a = float(left[field])
            b = float(right[field])
            matched = close(
                a,
                b,
                args.metric_atol,
                args.metric_rtol,
            )
            if not matched:
                failures += 1
            details.append(
                {
                    "scope": "client_metric",
                    "state_file": f"round={key[0]},client={key[1]}",
                    "tensor": "",
                    "field": field,
                    "shared": a,
                    "fedprox_mu0": b,
                    "max_abs_diff": abs(a - b),
                    "max_rel_diff": "",
                    "status": "PASS" if matched else "FAIL",
                }
            )

    shared_rounds = keyed(
        read_csv(shared_dir / "metrics.csv"),
        ("round",),
    )
    fedprox_rounds = keyed(
        read_csv(fedprox_dir / "metrics.csv"),
        ("round",),
    )
    if set(shared_rounds) != set(fedprox_rounds):
        raise RuntimeError("Round row keys differ")

    for key in sorted(shared_rounds):
        for field in (
            "mean_val_macro_f1",
            "mean_test_macro_f1",
            "worst_test_macro_f1",
            "mean_hetero_test_macro_f1",
            "mean_homo_test_macro_f1",
        ):
            a = float(shared_rounds[key][field])
            b = float(fedprox_rounds[key][field])
            matched = close(
                a,
                b,
                args.metric_atol,
                args.metric_rtol,
            )
            if not matched:
                failures += 1
            details.append(
                {
                    "scope": "round_metric",
                    "state_file": f"round={key[0]}",
                    "tensor": "",
                    "field": field,
                    "shared": a,
                    "fedprox_mu0": b,
                    "max_abs_diff": abs(a - b),
                    "max_rel_diff": "",
                    "status": "PASS" if matched else "FAIL",
                }
            )

    shared_states = parity_file_map(shared_dir)
    fedprox_states = parity_file_map(fedprox_dir)
    if set(shared_states) != set(fedprox_states):
        raise RuntimeError(
            "Parity-state filenames differ: "
            f"shared_only={sorted(set(shared_states)-set(fedprox_states))}, "
            f"fedprox_only={sorted(set(fedprox_states)-set(shared_states))}"
        )

    tensor_pass = True
    for filename in sorted(shared_states):
        left_payload = torch.load(
            shared_states[filename],
            map_location="cpu",
        )
        right_payload = torch.load(
            fedprox_states[filename],
            map_location="cpu",
        )
        for state_key in ("non_adapter_state", "shared_upload_state"):
            passed = compare_state_dicts(
                left_payload[state_key],
                right_payload[state_key],
                atol=args.tensor_atol,
                rtol=args.tensor_rtol,
                scope=state_key,
                state_file=filename,
                details=details,
            )
            tensor_pass = tensor_pass and passed
    if not tensor_pass:
        failures += 1

    if args.output:
        write_details(Path(args.output), details)

    max_abs = max(
        (
            float(row["max_abs_diff"])
            for row in details
            if row["max_abs_diff"] not in ("", None)
        ),
        default=0.0,
    )
    fail_rows = [row for row in details if row["status"] == "FAIL"]

    print(
        f"digest_mismatch_count={digest_mismatch_count} "
        f"(informational={not bool(args.require_digest_match)})"
    )
    print(f"maximum_observed_abs_difference={max_abs:.9g}")

    if failures or fail_rows:
        print(
            f"[PARITY FAIL] failure_groups={failures} "
            f"failed_rows={len(fail_rows)}"
        )
        for row in fail_rows[:20]:
            print(row)
        raise SystemExit(1)

    print(
        "[PARITY PASS] FedProx-Core(mu=0) is numerically equivalent "
        "to Shared-Cheb"
    )
    print(
        f"tensor_atol={args.tensor_atol:g} "
        f"tensor_rtol={args.tensor_rtol:g} "
        f"metric_atol={args.metric_atol:g} "
        f"metric_rtol={args.metric_rtol:g}"
    )
    print(
        f"scenario={shared_config['scenario']} "
        f"seed={shared_config['seed']} "
        f"rounds={shared_config['rounds']} "
        f"client_rows={len(shared_clients)}"
    )


if __name__ == "__main__":
    main()
