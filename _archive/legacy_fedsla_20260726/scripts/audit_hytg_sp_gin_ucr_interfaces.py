#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Dict, List


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def method_names(path: Path, class_name: str) -> List[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return sorted(
                child.name
                for child in node.body
                if isinstance(child, ast.FunctionDef)
            )
    return []


def token_report(text: str, tokens: List[str]) -> Dict[str, bool]:
    return {token: token in text for token in tokens}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/ucr_interface_audit"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    client = repo / "openfgl/flcore/hytg_sp_gin/client.py"
    server = repo / "openfgl/flcore/hytg_sp_gin/server.py"
    model = repo / "openfgl/flcore/hytg_sp_gin/model.py"
    for path in (client, server, model):
        if not path.is_file():
            raise FileNotFoundError(path)

    client_text = client.read_text(encoding="utf-8")
    server_text = server.read_text(encoding="utf-8")
    model_text = model.read_text(encoding="utf-8")
    client_methods = method_names(client, "HyTGSPGINClient")
    server_methods = method_names(server, "HyTGSPGINServer")

    required_client_methods = [
        "_spectral_protocol_loaders",
        "_source_dataset",
        "_limited_batches",
        "_batch_to_device",
        "_train_spectral_readout",
        "_spectral_parameter_state",
        "_load_spectral_parameter_state",
        "_macro_f1",
        "_load_server_state_and_cap",
        "_shared_state",
        "_load_shared_state",
        "execute",
        "send_message",
    ]
    report = {
        "branch_expected": "20260718-fedsla-hytg-v2",
        "files": {
            "client": str(client.relative_to(repo)),
            "server": str(server.relative_to(repo)),
            "model": str(model.relative_to(repo)),
        },
        "sha256": {
            "client": sha256(client),
            "server": sha256(server),
            "model": sha256(model),
        },
        "client_method_presence": {
            name: name in client_methods
            for name in required_client_methods
        },
        "server_methods": server_methods,
        "calibration_interface": token_report(
            client_text,
            [
                "SPECTRAL_GATE_EVAL_SOURCE",
                "SPECTRAL_CALIBRATION_RATIO",
                "_build_calibration_loaders",
                "_spectral_protocol_loaders",
                "_calibration_split_digest",
                "spectral_calibration_graph_count",
            ],
        ),
        "current_gate_interface": token_report(
            client_text,
            [
                "SPECTRAL_GAMMA_CANDIDATES",
                "_spectral_candidates",
                "_f1_gain_ema",
                "_loss_gain_ema",
                "spectral_selected_gamma",
                "spectral_accept_reason",
            ],
        ),
        "model_invariants": token_report(
            model_text,
            [
                "spectral_readout_gate",
                "gate_value <= 0.0",
                "spectral_response_matrix",
                "order_factors",
                "channel_factors",
            ],
        ),
        "server_invariants": token_report(
            server_text,
            [
                "shared_parameter_names",
                "graph_convs",
                "num_download_params",
            ],
        ),
        "limitations": {
            "per_example_paired_nll_in_parent": (
                'reduction="none"' in client_text
                or "reduction='none'" in client_text
            ),
            "independent_gate_audit_split_in_parent": (
                "audit_loader" in client_text
                or "safety_audit" in client_text
            ),
            "multiple_candidate_error_control_in_parent": (
                "Bonferroni" in client_text
                or "bonferroni" in client_text
            ),
            "variance_adaptive_temporal_update_in_parent": (
                "observation_variance" in client_text
                or "posterior_variance" in client_text
            ),
        },
    }
    compatible = all(report["client_method_presence"].values())
    report["ucr_subclass_compatible"] = compatible
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "ucr_interface_audit.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# HyTG-SP-GIN UCR interface audit",
        "",
        f"- subclass compatible: **{compatible}**",
        f"- client sha256: `{report['sha256']['client']}`",
        f"- server sha256: `{report['sha256']['server']}`",
        f"- model sha256: `{report['sha256']['model']}`",
        "",
        "## Required client methods",
        "",
    ]
    lines.extend(
        f"- {'PASS' if value else 'FAIL'} `{name}`"
        for name, value in report["client_method_presence"].items()
    )
    lines.extend(
        [
            "",
            "## Parent limitations addressed by UCR",
            "",
            "- Parent candidate metrics are aggregate-level rather than paired per-example NLL.",
            "- Parent calibration subset is not split into independent decision and audit subsets.",
            "- Parent fixed EMA has no variance-adaptive weighting.",
            "- Parent gate does not apply finite-candidate family-wise error control.",
            "",
            "## Decision",
            "",
            (
                "The current branch can support UCR as a client-side subclass "
                "without changing the model or server aggregation."
                if compatible
                else "Do not run UCR until missing parent methods are resolved."
            ),
        ]
    )
    md_path = args.output_dir / "ucr_interface_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
