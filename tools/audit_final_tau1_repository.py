#!/usr/bin/env python3
"""Audit the frozen FedSLA-XN / validation-tuned FedSSP-XN (tau=1) snapshot."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_FILES = [
    # FedSLA-XN.
    "scripts/run_fedsla_xn.py",
    "scripts/fedsla_prox_utils.py",
    "scripts/run_fedsla_prox.py",
    "scripts/run_fedsla_prox_one.sh",
    "scripts/run_fedsla_prox_final200.sh",
    "scripts/analyze_fedsla_prox_final.py",
    "scripts/analyze_fedsla_prox_mechanism.py",
    "tests/test_fedsla_prox_math.py",
    "tests/test_fedsla_prox_static.py",
    "tests/test_fedsla_prox_lockstep.py",
    # Rank, Twitch6 and client analysis.
    "scripts/fedsla_strengthening_utils.py",
    "scripts/run_fedsla_prox_rank.py",
    "scripts/run_fedsla_prox_rank_one.sh",
    "scripts/run_fedsla_rank_ablation200.sh",
    "scripts/analyze_fedsla_rank_ablation.py",
    "scripts/run_fedsla_twitch_mu_screen.sh",
    "scripts/run_fedsla_twitch_final200.sh",
    "scripts/analyze_fedsla_twitch_mu_screen.py",
    "scripts/analyze_fedsla_twitch_final.py",
    "scripts/analyze_fedsla_client_tail.py",
    "docs/FEDSLA_XN_THEORY_SUPPLEMENT.md",
    "tests/test_fedsla_strengthening_math.py",
    "tests/test_fedsla_strengthening_static.py",
    # Paper baselines.
    "scripts/run_fedprox_core.py",
    "scripts/run_fedprox_core_one.sh",
    "scripts/run_fedprox_core_matrix.sh",
    "scripts/analyze_fedprox_core.py",
    "scripts/check_fedprox_mu0_parity.py",
    "tests/test_fedprox_core_static.py",
    "tests/test_fedprox_mu0_lockstep.py",
    "scripts/run_ditto_core.py",
    "scripts/run_ditto_core_one.sh",
    "scripts/run_ditto_core_matrix.sh",
    "scripts/analyze_ditto_core.py",
    "tests/test_ditto_core_static.py",
    "tests/test_ditto_global_lockstep.py",
    "scripts/pfedgraph_core_utils.py",
    "scripts/run_pfedgraph_core.py",
    "scripts/run_pfedgraph_core_one.sh",
    "scripts/run_pfedgraph_core_matrix.sh",
    "scripts/analyze_pfedgraph_core.py",
    "tests/test_pfedgraph_core_math.py",
    "tests/test_pfedgraph_core_static.py",
    "tests/test_pfedgraph_fedavg_lockstep.py",
    # FedSSP-XN and tau selection.  The shell wrapper delegates to the generic
    # final analyzer; both are deliberately retained instead of duplicating it.
    "openfgl/flcore/fedssp_xn/__init__.py",
    "openfgl/flcore/fedssp_xn/model.py",
    "openfgl/flcore/fedssp_xn/spectral_cache.py",
    "scripts/prepare_fedssp_xn_spectra.py",
    "scripts/run_fedssp_xn.py",
    "scripts/run_fedssp_xn_one.sh",
    "scripts/run_fedssp_xn_final200.sh",
    "scripts/analyze_fedssp_xn_final.py",
    "scripts/analyze_fedssp_xn_fidelity.py",
    "tests/test_fedssp_xn_static.py",
    "tests/test_fedssp_xn_shared_state.py",
    "tests/test_fedssp_xn_fidelity_v2.py",
    "scripts/run_fedssp_xn_tau_screen_one.sh",
    "scripts/run_fedssp_xn_tau_screen.sh",
    "scripts/analyze_fedssp_xn_tau_screen.py",
    "scripts/run_fedssp_xn_tau_selected_final200.sh",
    "scripts/analyze_fedssp_xn_tau_selected_final.sh",
    "tests/test_fedssp_xn_tau_screen.py",
    # Final freeze/audit tools.
    "tools/audit_final_tau1_repository.py",
    "tools/build_snapshot_checksums.py",
    # Final client-tail artifacts.
    "results/fedsla_client_tail_analysis/client_tail_summary.csv",
    "results/fedsla_client_tail_analysis/client_tail_by_dataset.csv",
    "results/fedsla_client_tail_analysis/client_tail_detail.csv",
    "results/fedsla_client_tail_analysis/client_composition_sign_flip.csv",
]

REQUIRED_GLOBS = {
    "spectral cache manifest": ["data/fedsla_xn/fedssp_xn_spectra/spectral_cache_manifest.json"],
    "spectral cache tensors": ["data/fedsla_xn/fedssp_xn_spectra/*.pt"],
    "client-tail figures": ["results/fedsla_client_tail_analysis/*.png"],
    "FedSLA final analysis": ["results/fedsla_prox_final_analysis/**/*"],
    "FedSLA mechanism analysis": ["results/fedsla_prox_final_mechanism_analysis/**/*"],
    "FedProx final analysis": ["results/fedprox_core_final_analysis_v2/**/*"],
    "Ditto final analysis": ["results/ditto_core_final_analysis*/**/*"],
    "pFedGraph results": ["results/pfedgraph_core*/**/*"],
    "rank analysis": ["results/fedsla_rank_ablation_common3_full_analysis/**/*"],
    "Twitch analysis": [
        "results/fedsla_twitch_mu_screen_analysis/**/*",
        "results/fedsla_twitch_final_analysis/**/*",
        "results/fedsla_twitch_final_mechanism_analysis/**/*",
    ],
    "tau screen analysis": [
        "results/fedssp_xn_tau_screen_analysis/fedssp_tau_screen.csv",
        "results/fedssp_xn_tau_screen_analysis/fedssp_tau_decision.csv",
        "results/fedssp_xn_tau_screen_analysis/fedssp_tau_decision.json",
        "results/fedssp_xn_tau_screen_analysis/selected_tau_mix6.txt",
        "results/fedssp_xn_tau_screen_analysis/selected_tau_mix10.txt",
    ],
    "tau=1 final analysis": [
        "results/fedssp_xn_tau_selected_final_analysis/**/*",
        "results/fedssp_xn_tau_selected_final_analysis/fidelity_diagnostics/**/*",
    ],
    "tau=100 v1 paper audit": ["_archive/paper_audit/fedssp_xn_v1_low_tanh_tau100/**/*"],
    "tau=100 v2 paper audit": ["_archive/paper_audit/fedssp_xn_v2_balanced_tau100/**/*"],
    "required experiment logs": [
        "logs/fedsla_prox_final200_v1.log",
        "logs/fedsla_rank_ablation200_v1.log",
        "logs/fedsla_twitch_mu_screen_v1.log",
        "logs/fedsla_twitch_final200_v1.log",
        # FedProx and Ditto share one matrix-job log with explicit sections.
        "logs/core_baselines_final200_select_v1.log",
        "logs/pfedgraph*.log",
        "logs/fedssp_xn_fidelity_v2_final200.log",
        "logs/fedssp_xn_tau_screen_v1.log",
        "logs/fedssp_xn_tau_selected_final200_v1.log",
    ],
}

RUN_GROUPS = {
    "FedSLA-XN final": [
        *[f"results/fedsla_prox_final200_v1_mix6_mu10_200r_seed_{i}" for i in range(5)],
        *[f"results/fedsla_prox_final200_v1_mix10_mu0p1_200r_seed_{i}" for i in range(3)],
    ],
    "FedSSP-XN tau=1 final": [
        *[
            f"results/fedssp_xn_tau_selected_final200_v1_mix6_tau1_q64_balanced_none_200r_seed_{i}"
            for i in range(5)
        ],
        *[
            f"results/fedssp_xn_tau_selected_final200_v1_mix10_tau1_q64_balanced_none_200r_seed_{i}"
            for i in range(3)
        ],
    ],
    "FedSSP-XN tau screen": [
        "results/fedssp_xn_tau_screen_v1_mix6_tau1_q64_balanced_none_100r_seed_0",
        "results/fedssp_xn_tau_screen_v1_mix6_tau10_q64_balanced_none_100r_seed_0",
        "results/fedssp_xn_tau_screen_v1_mix10_tau1_q64_balanced_none_100r_seed_0",
        "results/fedssp_xn_tau_screen_v1_mix10_tau10_q64_balanced_none_100r_seed_0",
    ],
}

RUN_BASE_FILES = ["config.json", "split_manifest.json", "metrics.csv", "client_metrics.csv", "run_complete.json"]


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def add_file(rows: list[dict[str, object]], root: Path, path: Path, category: str, spec: str) -> None:
    rows.append(
        {
            "category": category,
            "required_spec": spec,
            "path": rel(path, root),
            "kind": "file",
            "status": "present",
            "size_bytes": path.stat().st_size,
        }
    )


def git_value(root: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", *args],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        ).stdout.strip()
    except OSError as exc:
        return f"unavailable: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="paper_snapshot_audit_tau1")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    missing: list[str] = []
    warnings: list[str] = []

    for item in REQUIRED_FILES:
        path = root / item
        if path.is_file():
            add_file(rows, root, path, "required file", item)
        else:
            missing.append(item)

    for label, specs in REQUIRED_GLOBS.items():
        for spec in specs:
            matches = sorted(p for p in root.glob(spec) if p.is_file())
            if not matches:
                missing.append(f"{label}: {spec}")
            for path in matches:
                add_file(rows, root, path, label, spec)

    completed_counts: dict[str, int] = {}
    for group, run_dirs in RUN_GROUPS.items():
        completed = 0
        extra = "fedssp_diagnostics.csv" if group.startswith("FedSSP") else "prox_diagnostics.csv"
        for run_dir in run_dirs:
            directory = root / run_dir
            if not directory.is_dir():
                missing.append(run_dir)
                continue
            required = RUN_BASE_FILES + [extra]
            for filename in required:
                path = directory / filename
                if path.is_file():
                    add_file(rows, root, path, group, f"{run_dir}/{filename}")
                    if filename == "run_complete.json":
                        completed += 1
                else:
                    missing.append(f"{run_dir}/{filename}")
            for path in sorted(p for p in directory.rglob("*") if p.is_file()):
                if not any(row["path"] == rel(path, root) for row in rows):
                    add_file(rows, root, path, group, run_dir)
        completed_counts[group] = completed

    if completed_counts.get("FedSLA-XN final") != 8:
        missing.append(f"FedSLA-XN final run_complete count: {completed_counts.get('FedSLA-XN final', 0)}/8")
    if completed_counts.get("FedSSP-XN tau=1 final") != 8:
        missing.append(
            f"FedSSP-XN tau=1 final run_complete count: {completed_counts.get('FedSSP-XN tau=1 final', 0)}/8"
        )

    # Report incomplete historical formal runs without making them a tau=1 freeze blocker.
    formal_prefixes = ("fedsla_", "xn_rank1_", "xn_final200_", "xn_external200_")
    for directory in sorted(p for p in (root / "results").iterdir() if p.is_dir()):
        if directory.name.startswith(formal_prefixes):
            absent = [name for name in RUN_BASE_FILES if not (directory / name).is_file()]
            if absent and not directory.name.endswith(("analysis", "analysis_v2")):
                warnings.append(f"{rel(directory, root)}: missing {', '.join(absent)}")

    fieldnames = ["category", "required_spec", "path", "kind", "status", "size_bytes"]
    with (output / "inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (output / "missing_required.txt").write_text(
        "".join(f"{item}\n" for item in sorted(set(missing))), encoding="utf-8"
    )
    (output / "warnings.txt").write_text(
        "".join(f"{item}\n" for item in sorted(set(warnings))), encoding="utf-8"
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "inventory_rows": len(rows),
        "unique_files": len({row["path"] for row in rows}),
        "missing_required": len(set(missing)),
        "warnings": len(set(warnings)),
        "run_complete_counts": completed_counts,
        "categories": dict(Counter(str(row["category"]) for row in rows)),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metadata = [
        f"generated_at_utc: {summary['generated_at_utc']}",
        f"git_head: {git_value(root, 'rev-parse', 'HEAD')}",
        "git_status:",
        git_value(root, "status", "--short"),
        f"python: {sys.version.replace(chr(10), ' ')}",
        f"platform: {platform.platform()}",
    ]
    try:
        import torch

        metadata.append(f"torch: {torch.__version__}; cuda: {torch.version.cuda}; available: {torch.cuda.is_available()}")
    except Exception as exc:  # pragma: no cover - environment-dependent evidence
        metadata.append(f"torch: unavailable ({exc})")
    try:
        import torch_geometric

        metadata.append(f"torch_geometric: {torch_geometric.__version__}")
    except Exception as exc:  # pragma: no cover - environment-dependent evidence
        metadata.append(f"torch_geometric: unavailable ({exc})")
    (output / "environment.txt").write_text("\n".join(metadata) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())


