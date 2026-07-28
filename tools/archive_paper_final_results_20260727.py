#!/usr/bin/env python3
"""Plan and perform the FedSLA-XN paper-final result cleanup.

The tool operates only on:
  - results/
  - results_confirm60/
  - outputs_main/
  - outputs_fedssp_official/raw/tensorboard/
  - explicitly listed pFedGraph files previously archived by the old policy

Archive mode uses moves, preserves relative paths, refuses collisions before
changing anything, and never permanently deletes files.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import shutil
from pathlib import Path


FORMAL_RESULT_PATTERNS = [
    # FedSLA-Prox final method and analyses.
    "fedsla_prox_final200_v1_mix6_mu10_200r_seed_*",
    "fedsla_prox_final200_v1_mix10_mu0p1_200r_seed_*",
    "fedsla_prox_final_analysis",
    "fedsla_prox_final_mechanism_analysis",
    # w/o Prox, Shared, Full Adapter.
    "xn_rank1_final200_v1_mix6_always_200r_seed_*",
    "xn_rank1_horizon200_v1_mix10_always_200r_seed_*",
    "xn_rank1_external200_q1_v1_twitch6_always_200r_seed_*",
    "xn_rank1_final200_v1_mix6_shared_200r_seed_*",
    "xn_rank1_horizon200_v1_mix10_shared_200r_seed_*",
    "xn_final200_full_v1_mix6_oracle_200r_seed_*",
    "xn_external200_full_v1_mix10_oracle_200r_seed_*",
    # FedProx-Core.
    "fedprox_final200_select_v1_mix6_mu10_200r_seed_*",
    "fedprox_final200_select_v1_mix10_mu0p1_200r_seed_*",
    "fedprox_core_final_analysis_v2",
    # Ditto-Core.
    "ditto_final200_select_v1_mix6_lambda0p01_200r_seed_*",
    "ditto_final200_select_v1_mix10_lambda0p01_200r_seed_*",
    "ditto_core_final_analysis*",
    # pFedGraph-Core, recovered from the analysis run_endpoints.csv.
    "pfedgraph_final200_select_v1_mix6_alpha3p2_lambda1_200r_seed_*",
    "pfedgraph_final200_select_v1_mix10_alpha0p1_lambda0_200r_seed_*",
    "pfedgraph_core_final_analysis",
    # Rank ablation.
    "fedsla_rank_ablation200_v1_mix6_rank2_mu10_200r_seed_*",
    "fedsla_rank_ablation200_v1_mix6_rank4_mu10_200r_seed_*",
    "fedsla_rank_ablation200_v1_mix10_rank2_mu0p1_200r_seed_*",
    "fedsla_rank_ablation200_v1_mix10_rank4_mu0p1_200r_seed_*",
    "fedsla_rank_ablation_common3_full_analysis",
    # Twitch6.
    "fedsla_twitch_mu_screen_v1_twitch6_rank1_mu0p1_100r_seed_0",
    "fedsla_twitch_mu_screen_v1_twitch6_rank1_mu1_100r_seed_0",
    "fedsla_twitch_mu_screen_v1_twitch6_rank1_mu10_100r_seed_0",
    "fedsla_twitch_mu_screen_analysis",
    "fedsla_twitch_final200_v1_twitch6_rank1_mu0p1_200r_seed_*",
    "fedsla_twitch_final_analysis",
    "fedsla_twitch_final_mechanism_analysis",
    # FedSSP-XN fidelity v2.
    "fedssp_xn_fidelity_v2_final200_mix6_q64_balanced_none_200r_seed_*",
    "fedssp_xn_fidelity_v2_final200_mix10_q64_balanced_none_200r_seed_*",
    "fedssp_xn_fidelity_v2_final_analysis",
    "fedssp_xn_fidelity_v2_diagnostics",
    # Client-tail paper analysis.
    "fedsla_client_tail_analysis",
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

PFEDGRAPH_RESTORE_FILES = [
    "scripts/run_pfedgraph_core.py",
    "scripts/run_pfedgraph_core_one.sh",
    "scripts/run_pfedgraph_core_matrix.sh",
    "scripts/analyze_pfedgraph_core.py",
]

PFEDGRAPH_RESULT_NAMES = [
    *[
        f"pfedgraph_final200_select_v1_mix6_alpha3p2_lambda1_200r_seed_{seed}"
        for seed in range(5)
    ],
    *[
        f"pfedgraph_final200_select_v1_mix10_alpha0p1_lambda0_200r_seed_{seed}"
        for seed in range(3)
    ],
]

PFEDGRAPH_LOG = "logs/pfedgraph_final200_select_v1.log"

RUN_REQUIRED_FILES = {
    "config.json",
    "split_manifest.json",
    "metrics.csv",
    "client_metrics.csv",
    "run_complete.json",
}

ANALYSIS_MARKERS = (
    "analysis",
    "diagnostics",
)


def matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def tree_stats(path: Path) -> tuple[int, int]:
    if path.is_file():
        return 1, path.stat().st_size
    files = [item for item in path.rglob("*") if item.is_file()]
    return len(files), sum(item.stat().st_size for item in files)


def is_run_directory(name: str) -> bool:
    return not any(marker in name for marker in ANALYSIS_MARKERS)


def integrity(path: Path) -> str:
    if not path.is_dir() or not is_run_directory(path.name):
        return "n/a"
    required = set(RUN_REQUIRED_FILES)
    name = path.name
    if name.startswith(
        (
            "fedsla_prox_",
            "fedsla_rank_",
            "fedsla_twitch_",
        )
    ):
        required.add("prox_diagnostics.csv")
    if name.startswith("fedssp_xn_"):
        required.add("fedssp_diagnostics.csv")
    missing = sorted(file for file in required if not (path / file).is_file())
    return "complete" if not missing else "missing:" + "|".join(missing)


def locate_restore_source(root: Path, relative_path: str) -> Path | None:
    candidates = [
        root / "_archive" / "legacy_fedsla_20260726" / relative_path,
        root
        / "_archive"
        / "legacy_fedsla_20260726"
        / "second_pass"
        / relative_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def inventory(root: Path) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    results = root / "results"

    for path in sorted(results.iterdir()):
        if path.is_dir():
            keep = matches(path.name, FORMAL_RESULT_PATTERNS)
            action = "KEEP" if keep else "ARCHIVE"
            reason = (
                "paper-final result whitelist"
                if keep
                else "not listed in paper-final result inventory"
            )
        elif path.name in KEEP_RESULT_ROOT_FILES:
            action = "KEEP"
            reason = "baseline/parity audit artifact"
        else:
            action = "ARCHIVE"
            reason = "legacy result-root artifact"
        file_count, size_bytes = tree_stats(path)
        rows.append(
            {
                "action": action,
                "path": relative(path, root),
                "reason": reason,
                "type": "directory" if path.is_dir() else "file",
                "file_count": file_count,
                "size_bytes": size_bytes,
                "integrity": integrity(path) if action == "KEEP" else "n/a",
                "source": "",
            }
        )

    for rel in (
        "results_confirm60",
        "outputs_main",
        "outputs_fedssp_official/raw/tensorboard",
    ):
        path = root / rel
        if not path.exists():
            continue
        file_count, size_bytes = tree_stats(path)
        rows.append(
            {
                "action": "ARCHIVE",
                "path": rel,
                "reason": "legacy output family absent from paper-final inventory",
                "type": "directory",
                "file_count": file_count,
                "size_bytes": size_bytes,
                "integrity": "n/a",
                "source": "",
            }
        )

    restore_paths = [
        *PFEDGRAPH_RESTORE_FILES,
        *[f"results/{name}" for name in PFEDGRAPH_RESULT_NAMES],
        PFEDGRAPH_LOG,
    ]
    for rel in restore_paths:
        destination = root / rel
        if destination.exists():
            continue
        source = locate_restore_source(root, rel)
        file_count, size_bytes = tree_stats(source) if source else (0, 0)
        rows.append(
            {
                "action": "RESTORE" if source else "MISSING",
                "path": rel,
                "reason": "paper baseline restored from superseded cleanup policy",
                "type": (
                    "directory" if source and source.is_dir() else "file"
                ),
                "file_count": file_count,
                "size_bytes": size_bytes,
                "integrity": (
                    integrity(source)
                    if source and rel.startswith("results/")
                    else "n/a"
                ),
                "source": relative(source, root) if source else "",
            }
        )

    return rows


def write_plan(root: Path, rows: list[dict[str, str | int]]) -> Path:
    plan = root / "paper_final_results_plan.csv"
    fieldnames = [
        "action",
        "path",
        "reason",
        "type",
        "file_count",
        "size_bytes",
        "integrity",
        "source",
    ]
    with plan.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return plan


def validate_archive(root: Path, archive: Path) -> None:
    if root not in archive.parents:
        raise SystemExit(f"[ERROR] Archive escaped repository: {archive}")


def apply_plan(
    root: Path,
    archive: Path,
    rows: list[dict[str, str | int]],
) -> tuple[int, int]:
    validate_archive(root, archive)
    archive_rows = [row for row in rows if row["action"] == "ARCHIVE"]
    restore_rows = [row for row in rows if row["action"] == "RESTORE"]

    collisions: list[str] = []
    for row in archive_rows:
        source = root / str(row["path"])
        destination = archive / str(row["path"])
        if source.exists() and destination.exists():
            collisions.append(f"archive:{row['path']}")
    for row in restore_rows:
        destination = root / str(row["path"])
        if destination.exists():
            collisions.append(f"restore:{row['path']}")
    if collisions:
        raise SystemExit(
            "[ERROR] Target collision(s):\n" + "\n".join(collisions[:30])
        )

    archive.mkdir(parents=True, exist_ok=True)
    restored = 0
    for row in restore_rows:
        source = root / str(row["source"])
        destination = root / str(row["path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        restored += 1
        print(f"[RESTORED] {row['path']!r}")

    archived = 0
    for row in archive_rows:
        source = root / str(row["path"])
        if not source.exists():
            continue
        destination = archive / str(row["path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        archived += 1
        print(f"[ARCHIVED] {row['path']!r}")
    return restored, archived


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--mode",
        choices=("plan", "archive"),
        default="plan",
    )
    parser.add_argument(
        "--archive-root",
        default="_archive/paper_final_cleanup_20260727",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not (root / "results").is_dir():
        raise SystemExit("[ERROR] results/ is missing")

    rows = inventory(root)
    plan = write_plan(root, rows)
    counts = {
        action: sum(row["action"] == action for row in rows)
        for action in ("KEEP", "ARCHIVE", "RESTORE", "MISSING")
    }
    sizes = {
        action: sum(
            int(row["size_bytes"])
            for row in rows
            if row["action"] == action
        )
        for action in counts
    }
    print(f"[PLAN] {plan}")
    print(f"[COUNTS] {counts}")
    print(
        "[SIZE_MIB] "
        + str(
            {
                key: round(value / (1024 * 1024), 3)
                for key, value in sizes.items()
            }
        )
    )

    incomplete = [
        row
        for row in rows
        if row["action"] in {"KEEP", "RESTORE"}
        and str(row["integrity"]).startswith("missing:")
    ]
    if incomplete:
        for row in incomplete:
            print(f"[INCOMPLETE] {row['path']}: {row['integrity']}")

    if counts["MISSING"]:
        raise SystemExit("[ERROR] Required restore source is missing")

    if args.mode == "archive":
        archive = (root / args.archive_root).resolve()
        restored, archived = apply_plan(root, archive, rows)
        print(
            f"[DONE] restored={restored} archived={archived} "
            f"archive={archive}"
        )
        print("No permanent deletion was performed.")


if __name__ == "__main__":
    main()
