#!/usr/bin/env python3
"""Finalize the FedSLA-XN tau=1 paper snapshot without deleting artifacts."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import shutil
from pathlib import Path


ACTIVE_RESULT_PATTERNS = [
    "fedsla_prox_final200_v1_mix6_mu10_200r_seed_*",
    "fedsla_prox_final200_v1_mix10_mu0p1_200r_seed_*",
    "fedsla_prox_final_analysis",
    "fedsla_prox_final_mechanism_analysis",
    "xn_rank1_final200_v1_mix6_always_200r_seed_*",
    "xn_rank1_horizon200_v1_mix10_always_200r_seed_*",
    "xn_rank1_external200_q1_v1_twitch6_always_200r_seed_*",
    "xn_rank1_final200_v1_mix6_shared_200r_seed_*",
    "xn_rank1_horizon200_v1_mix10_shared_200r_seed_*",
    "xn_final200_full_v1_mix6_oracle_200r_seed_*",
    "xn_external200_full_v1_mix10_oracle_200r_seed_*",
    "fedprox_final200_select_v1_mix6_mu10_200r_seed_*",
    "fedprox_final200_select_v1_mix10_mu0p1_200r_seed_*",
    "fedprox_core_final_analysis_v2",
    "ditto_final200_select_v1_mix6_lambda0p01_200r_seed_*",
    "ditto_final200_select_v1_mix10_lambda0p01_200r_seed_*",
    "ditto_core_final_analysis*",
    "pfedgraph_final200_select_v1_mix6_alpha3p2_lambda1_200r_seed_*",
    "pfedgraph_final200_select_v1_mix10_alpha0p1_lambda0_200r_seed_*",
    "pfedgraph_core_final_analysis",
    "fedsla_rank_ablation200_v1_mix6_rank2_mu10_200r_seed_*",
    "fedsla_rank_ablation200_v1_mix6_rank4_mu10_200r_seed_*",
    "fedsla_rank_ablation200_v1_mix10_rank2_mu0p1_200r_seed_*",
    "fedsla_rank_ablation200_v1_mix10_rank4_mu0p1_200r_seed_*",
    "fedsla_rank_ablation_common3_full_analysis",
    "fedsla_twitch_mu_screen_v1_*",
    "fedsla_twitch_mu_screen_analysis",
    "fedsla_twitch_final200_v1_twitch6_rank1_mu0p1_200r_seed_*",
    "fedsla_twitch_final_analysis",
    "fedsla_twitch_final_mechanism_analysis",
    "fedssp_xn_tau_screen_v1_mix6_tau1_q64_balanced_none_100r_seed_0",
    "fedssp_xn_tau_screen_v1_mix6_tau10_q64_balanced_none_100r_seed_0",
    "fedssp_xn_tau_screen_v1_mix10_tau1_q64_balanced_none_100r_seed_0",
    "fedssp_xn_tau_screen_v1_mix10_tau10_q64_balanced_none_100r_seed_0",
    "fedssp_xn_tau_screen_analysis",
    "fedssp_xn_tau_selected_final200_v1_mix6_tau1_q64_balanced_none_200r_seed_*",
    "fedssp_xn_tau_selected_final200_v1_mix10_tau1_q64_balanced_none_200r_seed_*",
    "fedssp_xn_tau_selected_final_analysis",
    "fedsla_client_tail_analysis",
]

V2_AUDIT_PATTERNS = [
    "fedssp_xn_fidelity_v2_final200_mix6_q64_balanced_none_200r_seed_*",
    "fedssp_xn_fidelity_v2_final200_mix10_q64_balanced_none_200r_seed_*",
    "fedssp_xn_fidelity_v2_final_analysis",
    "fedssp_xn_fidelity_v2_diagnostics",
]

V1_AUDIT_PATTERNS = [
    "fedssp_xn_final200_v1_*",
    "fedssp_xn_final_analysis",
    "fedssp_xn_v1_fidelity_analysis",
]

RESTORE_FILES = [
    "scripts/pfedgraph_core_utils.py",
    "tests/test_fedprox_core_static.py",
    "tests/test_fedprox_mu0_lockstep.py",
    "tests/test_ditto_core_static.py",
    "tests/test_ditto_global_lockstep.py",
    "tests/test_pfedgraph_core_math.py",
    "tests/test_pfedgraph_core_static.py",
    "tests/test_pfedgraph_fedavg_lockstep.py",
]

KEEP_RESULT_ROOT_FILES = {
    "CORE_BASELINES_FREEZE.txt",
    "ditto_global_lockstep_cpu.csv",
    "fedprox_mu0_lockstep_cpu.csv",
    "fedprox_mu0_lockstep_gpu.csv",
    "fedprox_mu0_parity_details.csv",
    "fedprox_mu0_parity_details_v2.csv",
    "pfedgraph_fedavg_lockstep_cpu.csv",
    "xn_external200_qualification.csv",
    "xn_horizon100_clean_v2_parity.csv",
    "xn_parity_gpu_v2_tensor_difference.csv",
}


def matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def stats(path: Path) -> tuple[int, int]:
    if path.is_file():
        return 1, path.stat().st_size
    files = [item for item in path.rglob("*") if item.is_file()]
    return len(files), sum(item.stat().st_size for item in files)


def add_row(
    rows: list[dict[str, object]],
    action: str,
    source: Path,
    destination: Path | None,
    root: Path,
    reason: str,
) -> None:
    count, size = stats(source)
    rows.append(
        {
            "action": action,
            "path": rel(source, root),
            "destination": rel(destination, root) if destination else "",
            "reason": reason,
            "file_count": count,
            "size_bytes": size,
        }
    )


def inventory(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    results = root / "results"
    audit = root / "_archive" / "paper_audit"

    for path in sorted(results.iterdir()):
        if path.is_file():
            action = "KEEP" if path.name in KEEP_RESULT_ROOT_FILES else "ARCHIVE"
            destination = (
                None
                if action == "KEEP"
                else audit / "misc_result_root_artifacts" / path.name
            )
            add_row(
                rows,
                action,
                path,
                destination,
                root,
                (
                    "baseline/parity audit artifact"
                    if action == "KEEP"
                    else "not in tau=1 final inventory"
                ),
            )
            continue

        if matches(path.name, ACTIVE_RESULT_PATTERNS):
            add_row(
                rows,
                "KEEP",
                path,
                None,
                root,
                "tau=1 paper-final active result",
            )
        elif matches(path.name, V2_AUDIT_PATTERNS):
            add_row(
                rows,
                "AUDIT",
                path,
                audit / "fedssp_xn_v2_balanced_tau100" / path.name,
                root,
                "appendix tau=100 v2 audit result",
            )
        else:
            add_row(
                rows,
                "ARCHIVE",
                path,
                audit / "unlisted_after_tau1_freeze" / path.name,
                root,
                "not in tau=1 final inventory",
            )

    old_archive = root / "_archive" / "paper_final_cleanup_20260727" / "results"
    if old_archive.is_dir():
        for path in sorted(old_archive.iterdir()):
            if path.is_dir() and matches(path.name, V1_AUDIT_PATTERNS):
                add_row(
                    rows,
                    "RECLASSIFY",
                    path,
                    audit / "fedssp_xn_v1_low_tanh_tau100" / path.name,
                    root,
                    "appendix tau=100 v1 audit result",
                )

    for relative_path in RESTORE_FILES:
        destination = root / relative_path
        if destination.exists():
            continue
        source = root / "_archive" / "legacy_fedsla_20260726" / relative_path
        if not source.exists():
            rows.append(
                {
                    "action": "MISSING",
                    "path": relative_path,
                    "destination": relative_path,
                    "reason": "required baseline code/test source not found",
                    "file_count": 0,
                    "size_bytes": 0,
                }
            )
            continue
        add_row(
            rows,
            "RESTORE",
            source,
            destination,
            root,
            "required tau=1 paper baseline code/test",
        )

    log_moves = [
        (
            root / "logs" / "fedssp_xn_final200_v1.log",
            audit
            / "fedssp_xn_v1_low_tanh_tau100"
            / "logs"
            / "fedssp_xn_final200_v1.log",
            "v1 appendix audit log",
        ),
        (
            root / "logs" / "xn_rank24_final200.log",
            audit / "legacy_final_logs" / "xn_rank24_final200.log",
            "superseded rank exploration log",
        ),
    ]
    for source, destination, reason in log_moves:
        if source.exists():
            add_row(rows, "AUDIT", source, destination, root, reason)

    return rows


def write_plan(root: Path, rows: list[dict[str, object]]) -> Path:
    plan = root / "tau1_final_repository_plan.csv"
    fields = [
        "action",
        "path",
        "destination",
        "reason",
        "file_count",
        "size_bytes",
    ]
    with plan.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return plan


def apply(rows: list[dict[str, object]], root: Path) -> int:
    mutable = [
        row
        for row in rows
        if row["action"] in {"AUDIT", "ARCHIVE", "RECLASSIFY", "RESTORE"}
    ]
    collisions = [
        str(row["destination"])
        for row in mutable
        if (root / str(row["destination"])).exists()
    ]
    if collisions:
        raise SystemExit(
            "[ERROR] Destination collision(s):\n" + "\n".join(collisions[:30])
        )

    moved = 0
    for row in mutable:
        source = root / str(row["path"])
        destination = root / str(row["destination"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        moved += 1
        print(
            f"[{row['action']}] {row['path']!r} -> "
            f"{row['destination']!r}"
        )
    return moved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--mode",
        choices=("plan", "archive"),
        default="plan",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()

    rows = inventory(root)
    plan = write_plan(root, rows)
    actions = ("KEEP", "AUDIT", "ARCHIVE", "RECLASSIFY", "RESTORE", "MISSING")
    counts = {
        action: sum(row["action"] == action for row in rows)
        for action in actions
    }
    sizes = {
        action: round(
            sum(
                int(row["size_bytes"])
                for row in rows
                if row["action"] == action
            )
            / (1024 * 1024),
            3,
        )
        for action in actions
    }
    print(f"[PLAN] {plan}")
    print(f"[COUNTS] {counts}")
    print(f"[SIZE_MIB] {sizes}")
    if counts["MISSING"]:
        raise SystemExit("[ERROR] Required restore source missing")
    if args.mode == "archive":
        moved = apply(rows, root)
        print(f"[DONE] moved={moved}; no file was permanently deleted")


if __name__ == "__main__":
    main()
