#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fedsla_strengthening_utils import discover, load_run, write_csv


def _read_config(path: Path) -> Dict:
    config_path = path / "config.json"
    if not config_path.is_file():
        return {}
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _safe_load(paths: Iterable[Path], horizon: int) -> tuple[List[Dict], List[str]]:
    runs: List[Dict] = []
    skipped: List[str] = []
    for path in sorted(set(Path(p).resolve() for p in paths)):
        try:
            runs.append(load_run(path, horizon))
        except Exception as exc:  # diagnostic collection, not silent failure
            skipped.append(f"{path}: {type(exc).__name__}: {exc}")
    return runs, skipped


def _candidate_ok(run: Dict, horizon: int) -> bool:
    cfg = run["config"]
    try:
        prox_mu = float(cfg.get("prox_mu", 0.0))
        adapter_rank = int(cfg.get("adapter_rank", -1))
    except (TypeError, ValueError):
        return False
    return (
        run["scenario"] == "twitch6"
        and int(run["seed"]) == 0
        and adapter_rank == 1
        and prox_mu > 0.0
        and int(run["rounds"]) >= int(horizon)
        and (
            str(cfg.get("method", "")) == "fedsla_prox_rank"
            or "twitch_mu_screen" in run["path"].lower()
        )
    )


def _baseline_config_ok(path: Path, horizon: int) -> bool:
    cfg = _read_config(path)
    if not cfg:
        return False
    try:
        seed = int(cfg.get("seed", -1))
        rounds = int(cfg.get("rounds", 0))
        rank = int(cfg.get("adapter_rank", 1))
    except (TypeError, ValueError):
        return False
    return (
        str(cfg.get("scenario", "")) == "twitch6"
        and seed == 0
        and rounds >= int(horizon)
        and str(cfg.get("method", "")) == "always"
        and rank == 1
    )


def _select_candidate_per_mu(runs: Sequence[Dict]) -> List[Dict]:
    groups: Dict[float, List[Dict]] = {}
    for run in runs:
        mu = float(run["config"]["prox_mu"])
        groups.setdefault(mu, []).append(run)

    selected: List[Dict] = []
    for mu, group in sorted(groups.items()):
        # Selection is based only on run completeness/name/length, never validation score.
        group = sorted(
            group,
            key=lambda r: (
                "fedsla_twitch_mu_screen_v1" in r["path"].lower(),
                (Path(r["path"]) / "run_complete.json").is_file(),
                int(r["rounds"]),
            ),
            reverse=True,
        )
        selected.append(group[0])
        if len(group) > 1:
            print(
                f"[WARN] Multiple candidate runs for mu={mu:g}; selected {group[0]['path']}"
            )
    return selected


def _select_baseline(runs: Sequence[Dict]) -> Dict:
    if not runs:
        raise RuntimeError("No valid Twitch6 seed-0 FedSLA-XN baseline was loaded")
    ranked = sorted(
        runs,
        key=lambda r: (
            "final200" in r["path"].lower(),
            "final" in r["path"].lower(),
            int(r["rounds"]),
            (Path(r["path"]) / "run_complete.json").is_file(),
        ),
        reverse=True,
    )
    if len(ranked) > 1:
        print(f"[INFO] Found {len(ranked)} valid baselines; selected {ranked[0]['path']}")
    return ranked[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument(
        "--output-dir", default="results/fedsla_twitch_mu_screen_analysis"
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    results_root = output_dir.parent

    explicit_candidate_paths = discover(args.candidates)
    candidate_runs, candidate_skipped = _safe_load(
        explicit_candidate_paths, args.horizon
    )
    candidate_runs = [
        run for run in candidate_runs if _candidate_ok(run, args.horizon)
    ]

    # Candidate fallback is deliberately narrow and tied to this experiment prefix.
    if not candidate_runs:
        fallback_paths = [
            path
            for path in results_root.glob("fedsla_twitch_mu_screen_v1*")
            if path.is_dir()
        ]
        fallback_runs, fallback_skipped = _safe_load(fallback_paths, args.horizon)
        candidate_skipped.extend(fallback_skipped)
        candidate_runs = [
            run for run in fallback_runs if _candidate_ok(run, args.horizon)
        ]

    candidate_runs = _select_candidate_per_mu(candidate_runs)

    explicit_baseline_paths = discover(args.baseline)
    explicit_baseline_runs, baseline_skipped = _safe_load(
        explicit_baseline_paths, args.horizon
    )
    baseline_runs = [
        run
        for run in explicit_baseline_runs
        if _baseline_config_ok(Path(run["path"]), args.horizon)
    ]

    # Legacy baseline fallback: scan configs rather than relying on historical prefixes.
    if not baseline_runs:
        fallback_baseline_paths = [
            path
            for path in results_root.iterdir()
            if path.is_dir() and _baseline_config_ok(path, args.horizon)
        ]
        fallback_baseline_runs, fallback_skipped = _safe_load(
            fallback_baseline_paths, args.horizon
        )
        baseline_skipped.extend(fallback_skipped)
        baseline_runs = [
            run
            for run in fallback_baseline_runs
            if _baseline_config_ok(Path(run["path"]), args.horizon)
        ]

    if not candidate_runs or not baseline_runs:
        print("\n=== TWITCH INPUT DIAGNOSTICS ===")
        print("explicit_candidate_matches =", len(explicit_candidate_paths))
        print("valid_candidate_runs       =", len(candidate_runs))
        print("explicit_baseline_matches  =", len(explicit_baseline_paths))
        print("valid_baseline_runs        =", len(baseline_runs))
        if candidate_skipped:
            print("\nSkipped candidate paths:")
            for item in candidate_skipped[:20]:
                print("  -", item)
        if baseline_skipped:
            print("\nSkipped baseline paths:")
            for item in baseline_skipped[:20]:
                print("  -", item)
        raise RuntimeError(
            "Could not identify both Twitch6 seed-0 candidates and the original "
            "FedSLA-XN baseline. Inspect the diagnostics above."
        )

    baseline = _select_baseline(baseline_runs)

    print("\n=== TWITCH INPUTS ===")
    print("baseline:", baseline["path"])
    for run in candidate_runs:
        print(
            "candidate:",
            f"mu={float(run['config']['prox_mu']):g}",
            run["path"],
        )

    rows = []
    for run in sorted(candidate_runs, key=lambda r: float(r["config"]["prox_mu"])):
        mu = float(run["config"]["prox_mu"])
        rows.append(
            {
                "prox_mu": mu,
                "candidate_path": run["path"],
                "baseline_path": baseline["path"],
                "selected_round": run["selected_round"],
                "selected_val_macro_f1": run["val"],
                "baseline_selected_round": baseline["selected_round"],
                "baseline_val_macro_f1": baseline["val"],
                "val_gain": run["val"] - baseline["val"],
                "test_macro_f1_diagnostic": run["test"],
                "baseline_test_macro_f1_diagnostic": baseline["test"],
                "test_gain_diagnostic": run["test"] - baseline["test"],
                "worst_test_macro_f1_diagnostic": run["worst"],
                "baseline_worst_test_macro_f1_diagnostic": baseline["worst"],
                "worst_gain_diagnostic": run["worst"] - baseline["worst"],
            }
        )

    best = max(rows, key=lambda row: row["selected_val_macro_f1"])
    go = (
        best["val_gain"] >= 0.003
        and best["selected_round"] < int(0.9 * args.horizon)
    )
    payload = {
        "decision": "GO_TWITCH_FINAL200" if go else "NO_GO_KEEP_EXISTING_TWITCH",
        "selected_mu": best["prox_mu"],
        "best_val_gain": best["val_gain"],
        "selected_round": best["selected_round"],
        "horizon": args.horizon,
        "minimum_val_gain": 0.003,
        "maximum_selected_round_exclusive": int(0.9 * args.horizon),
        "decision_uses_validation_only": True,
        "baseline_path": baseline["path"],
        "candidate_path": best["candidate_path"],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "twitch_mu_screen.csv", rows)
    (output_dir / "twitch_mu_decision.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (output_dir / "selected_mu.txt").write_text(
        str(best["prox_mu"]), encoding="utf-8"
    )
    (output_dir / "twitch_mu_inputs.json").write_text(
        json.dumps(
            {
                "baseline": baseline["path"],
                "candidates": [run["path"] for run in candidate_runs],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== FEDSLA TWITCH6 MU SCREEN ===")
    for row in rows:
        print(
            f"mu={row['prox_mu']:g} "
            f"val={row['selected_val_macro_f1']:.6f} "
            f"gain={row['val_gain']:+.6f} "
            f"round={row['selected_round']}"
        )
    print("\nDECISION:", payload["decision"])
    print(json.dumps(payload, indent=2))
    print("Saved to", output_dir)


if __name__ == "__main__":
    main()
