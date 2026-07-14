#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


SERVER_IMPORT = """from openfgl.flcore.fedsla.bscr_utils import (
    build_bscr_routing,
    remove_weighted_consensus,
    save_bscr_diagnostics,
    uniformize_peer_routes,
    update_ema_by_client,
)
"""

SERVER_ATTRS = """        # BSCR: consensus-residual sparse band routing.
        self.bscr_ema_mu = float(
            getattr(args, "bscr_ema_mu", 0.9)
        )
        self.bscr_peer_k = int(
            getattr(args, "bscr_peer_k", -1)
        )
        self.bscr_mutual_topk = bool(
            getattr(args, "bscr_mutual_topk", True)
        )
        self.bscr_lambda_max = float(
            getattr(args, "bscr_lambda_max", 0.5)
        )
        self.bscr_lambda_floor = float(
            getattr(args, "bscr_lambda_floor", 0.05)
        )
        self.bscr_stability_threshold = float(
            getattr(args, "bscr_stability_threshold", 0.5)
        )
        self.bscr_alpha_min = float(
            getattr(args, "bscr_alpha_min", 0.5)
        )
        self.bscr_alpha_max = float(
            getattr(args, "bscr_alpha_max", 0.9)
        )
        self.bscr_agreement_gate = bool(
            getattr(args, "bscr_agreement_gate", True)
        )
        self.bscr_warmup_rounds = int(
            getattr(args, "bscr_warmup_rounds", 5)
        )
        self.bscr_classifier_route = str(
            getattr(args, "bscr_classifier_route", "global")
        ).strip().lower()

        # Persistent state is keyed by real client IDs.
        self.bscr_ema_by_client = {}
        self.bscr_neighbor_history = {}

"""

SERVER_VALIDATION = """        if not 0.0 <= self.bscr_ema_mu < 1.0:
            raise ValueError("bscr_ema_mu must be in [0,1)")
        if not (
            0.0
            <= self.bscr_lambda_floor
            <= self.bscr_lambda_max
            <= 1.0
        ):
            raise ValueError(
                "require 0 <= bscr_lambda_floor "
                "<= bscr_lambda_max <= 1"
            )
        if not (
            0.0
            <= self.bscr_alpha_min
            <= self.bscr_alpha_max
            <= 1.0
        ):
            raise ValueError(
                "require 0 <= bscr_alpha_min "
                "<= bscr_alpha_max <= 1"
            )
        if not 0.0 <= self.bscr_stability_threshold <= 1.0:
            raise ValueError(
                "bscr_stability_threshold must be in [0,1]"
            )
        if self.bscr_warmup_rounds < 0:
            raise ValueError("bscr_warmup_rounds must be >= 0")
        if self.bscr_classifier_route not in [
            "global",
            "mean",
            "energy_weighted",
        ]:
            raise ValueError("Unsupported bscr_classifier_route")

"""

ROUTING_BLOCK = """            bscr_diagnostics = {}

            if self.supa_route_mode in {
                "bsr",
                "bsr_uniform_peer",
            }:
                (
                    routes,
                    normalized_energy,
                    direction_similarity,
                ) = compute_band_routes(
                    delta_responses,
                    band_masks,
                    base_weights,
                    tau=self.supa_tau,
                    similarity_mode=self.bsr_similarity,
                    direction_weight=self.bsr_direction_weight,
                    energy_tau=self.bsr_energy_tau,
                    include_sample_weight=(
                        self.supa_include_sample_weight
                    ),
                    mask_self=self.supa_mask_self,
                )

                # UniformPeer preserves old BSR self weight and beta.
                mean_route = routes.mean(dim=0)
                fallback_beta = self._compute_adaptive_beta(
                    mean_route
                )
                (
                    band_betas,
                    band_entropy,
                ) = compute_band_betas(
                    routes,
                    beta_max=self.supa_beta,
                    beta_min=self.supa_min_beta,
                    band_gate=self.bsr_band_gate,
                    conf_threshold=self.supa_conf_threshold,
                    fallback_client_beta=fallback_beta,
                )

                if self.supa_route_mode == "bsr_uniform_peer":
                    routes = uniformize_peer_routes(routes)

                (
                    classifier_routes,
                    classifier_betas,
                ) = combine_classifier_routes(
                    routes,
                    band_betas,
                    normalized_energy,
                    self.bsr_classifier_route,
                )

            else:
                residual_responses, _ = remove_weighted_consensus(
                    delta_responses,
                    base_weights,
                )
                ema_responses = update_ema_by_client(
                    residual_responses,
                    active_client_ids,
                    self.bscr_ema_by_client,
                    self.bscr_ema_mu,
                )
                warmup_active = (
                    self.round
                    < self.supa_start_round
                    + self.bscr_warmup_rounds
                )
                (
                    routes,
                    band_betas,
                    bscr_diagnostics,
                ) = build_bscr_routing(
                    ema_responses,
                    band_masks,
                    active_client_ids,
                    self.bscr_neighbor_history,
                    tau=self.supa_tau,
                    peer_k=self.bscr_peer_k,
                    mutual_topk=self.bscr_mutual_topk,
                    lambda_max=self.bscr_lambda_max,
                    lambda_floor=self.bscr_lambda_floor,
                    stability_threshold=(
                        self.bscr_stability_threshold
                    ),
                    alpha_min=self.bscr_alpha_min,
                    alpha_max=self.bscr_alpha_max,
                    agreement_gate=self.bscr_agreement_gate,
                    warmup_active=warmup_active,
                )

                normalized_energy = bscr_diagnostics[
                    "normalized_energy"
                ]
                direction_similarity = bscr_diagnostics[
                    "direction_similarity"
                ]
                band_entropy = bscr_diagnostics[
                    "peer_entropy"
                ]

                (
                    classifier_routes,
                    classifier_betas,
                ) = combine_classifier_routes(
                    routes,
                    band_betas,
                    normalized_energy,
                    self.bscr_classifier_route,
                )

                bscr_diagnostics["band_lambdas"] = (
                    band_betas.detach().clone()
                )
                save_bscr_diagnostics(
                    result_root=getattr(
                        self.args,
                        "result_root",
                        "./results",
                    ),
                    exp_name=getattr(
                        self.args,
                        "exp_name",
                        getattr(self.args, "exp", "bscr"),
                    ),
                    round_id=self.round,
                    client_ids=active_client_ids,
                    diagnostics=bscr_diagnostics,
                )
"""

SUMMARY_BLOCK = """            if self.supa_route_mode == "bsr_uniform_peer":
                summary["route_mode_bsr_uniform_peer"] = 1.0

            if bscr_diagnostics:
                summary["route_mode_bscr"] = 1.0
                summary["bscr_peer_confidence_mean"] = float(
                    bscr_diagnostics[
                        "peer_confidence"
                    ].mean().item()
                )
                summary["bscr_stability_mean"] = float(
                    bscr_diagnostics[
                        "stability"
                    ].mean().item()
                )
                summary["bscr_agreement_mean"] = float(
                    bscr_diagnostics[
                        "agreement"
                    ].mean().item()
                )
                summary["bscr_self_retention_mean"] = float(
                    bscr_diagnostics[
                        "self_retention"
                    ].mean().item()
                )
                summary["bscr_effective_neighbors_mean"] = float(
                    bscr_diagnostics[
                        "effective_neighbors"
                    ].mean().item()
                )
                summary["bscr_neighbor_count_mean"] = float(
                    bscr_diagnostics[
                        "neighbor_mask"
                    ].sum(dim=2).float().mean().item()
                )
                summary["bscr_peer_gap_mean"] = float(
                    bscr_diagnostics[
                        "peer_gap"
                    ].mean().item()
                )
                summary["bscr_lambda_mean"] = float(
                    band_betas.mean().item()
                )

"""

RUNEXP_ARGS = """    parser.add_argument(
        "--bscr_ema_mu",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--bscr_peer_k",
        type=int,
        default=-1,
        help="-1 means ceil(sqrt(num_clients)).",
    )
    parser.add_argument(
        "--bscr_mutual_topk",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--bscr_lambda_max",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--bscr_lambda_floor",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--bscr_stability_threshold",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--bscr_alpha_min",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--bscr_alpha_max",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--bscr_agreement_gate",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--bscr_warmup_rounds",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--bscr_classifier_route",
        type=str,
        default="global",
        choices=["global", "mean", "energy_weighted"],
    )

"""

RUNEXP_MAPPING = """    args.bscr_ema_mu = cli.bscr_ema_mu
    args.bscr_peer_k = cli.bscr_peer_k
    args.bscr_mutual_topk = bool(
        cli.bscr_mutual_topk
    )
    args.bscr_lambda_max = cli.bscr_lambda_max
    args.bscr_lambda_floor = cli.bscr_lambda_floor
    args.bscr_stability_threshold = (
        cli.bscr_stability_threshold
    )
    args.bscr_alpha_min = cli.bscr_alpha_min
    args.bscr_alpha_max = cli.bscr_alpha_max
    args.bscr_agreement_gate = bool(
        cli.bscr_agreement_gate
    )
    args.bscr_warmup_rounds = (
        cli.bscr_warmup_rounds
    )
    args.bscr_classifier_route = (
        cli.bscr_classifier_route
    )

"""

RUNEXP_FIELDS = """        "bscr_ema_mu": args.bscr_ema_mu,
        "bscr_peer_k": args.bscr_peer_k,
        "bscr_mutual_topk": args.bscr_mutual_topk,
        "bscr_lambda_max": args.bscr_lambda_max,
        "bscr_lambda_floor": args.bscr_lambda_floor,
        "bscr_stability_threshold": (
            args.bscr_stability_threshold
        ),
        "bscr_alpha_min": args.bscr_alpha_min,
        "bscr_alpha_max": args.bscr_alpha_max,
        "bscr_agreement_gate": (
            args.bscr_agreement_gate
        ),
        "bscr_warmup_rounds": (
            args.bscr_warmup_rounds
        ),
        "bscr_classifier_route": (
            args.bscr_classifier_route
        ),
"""


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected one match, found {count}. "
            "The branch may differ from 20260713-fedsla-gcfl."
        )
    return text.replace(old, new, 1)


def backup(path: Path) -> None:
    destination = path.with_suffix(path.suffix + ".before_bscr")
    if not destination.exists():
        shutil.copy2(path, destination)
        print(f"[BACKUP] {destination}")


def patch_server(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    if "from openfgl.flcore.fedsla.bscr_utils import" not in text:
        marker = "\n\nclass FedSLAServer"
        text = replace_once(
            text,
            marker,
            "\n\n" + SERVER_IMPORT + marker,
            "server import insertion",
        )

    if "self.bscr_ema_mu" not in text:
        marker = '        if self.supa_route_mode not in ["single", "bsr"]:\n'
        text = replace_once(
            text,
            marker,
            SERVER_ATTRS + marker,
            "BSCR attribute insertion",
        )

    old_mode = """        if self.supa_route_mode not in ["single", "bsr"]:
            raise ValueError(
                "supa_route_mode must be one of "
                "['single', 'bsr']"
            )
"""
    new_mode = """        if self.supa_route_mode not in [
            "single",
            "bsr",
            "bsr_uniform_peer",
            "bscr",
        ]:
            raise ValueError(
                "supa_route_mode must be one of "
                "['single', 'bsr', 'bsr_uniform_peer', 'bscr']"
            )
"""
    if old_mode in text:
        text = replace_once(text, old_mode, new_mode, "route mode validation")

    if 'raise ValueError("bscr_ema_mu must be in [0,1)")' not in text:
        marker = "        if self.supa_anchor_mode not in [\n"
        text = replace_once(
            text,
            marker,
            SERVER_VALIDATION + marker,
            "BSCR validation insertion",
        )

    old_execute = """    def execute(self):
        if self.supa_route_mode == "bsr":
            return self._execute_bsr()
        return self._execute_single()
"""
    new_execute = """    def execute(self):
        if self.supa_route_mode in {
            "bsr",
            "bsr_uniform_peer",
            "bscr",
        }:
            return self._execute_bsr()
        return self._execute_single()
"""
    if old_execute in text:
        text = replace_once(text, old_execute, new_execute, "execute dispatch")

    if "residual_responses, _ = remove_weighted_consensus" not in text:
        start_marker = """            (
                routes,
                normalized_energy,
                direction_similarity,
            ) = compute_band_routes(
"""
        start = text.find(start_marker)
        if start < 0:
            raise RuntimeError("Old BSR route block start not found")

        end_marker = """            (
                classifier_routes,
                classifier_betas,
            ) = combine_classifier_routes(
                routes,
                band_betas,
                normalized_energy,
                self.bsr_classifier_route,
            )
"""
        end_start = text.find(end_marker, start)
        if end_start < 0:
            raise RuntimeError("Old BSR route block end not found")
        end = end_start + len(end_marker)
        text = text[:start] + ROUTING_BLOCK + text[end:]

    method_start = text.find("    def _execute_bsr(self):")
    method_end = text.find("    def _save_bsr_route_snapshot(", method_start)
    if method_start < 0 or method_end < 0:
        raise RuntimeError("_execute_bsr() could not be isolated")
    method = text[method_start:method_end]
    if 'summary["route_mode_bscr"]' not in method:
        marker = "            self.supa_summary = summary\n"
        if marker not in method:
            raise RuntimeError("BSR summary assignment not found")
        method = method.replace(marker, SUMMARY_BLOCK + marker, 1)
        text = text[:method_start] + method + text[method_end:]

    path.write_text(text, encoding="utf-8")
    print(f"[PATCHED] {path}")


def patch_run_exp(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    if "args.exp = cli.exp" not in text:
        text = replace_once(
            text,
            "    args.exp_name = cli.exp\n",
            "    args.exp_name = cli.exp\n    args.exp = cli.exp\n",
            "args.exp alias",
        )

    old_choices = 'choices=["single", "bsr"],'
    new_choices = """choices=[
            "single",
            "bsr",
            "bsr_uniform_peer",
            "bscr",
        ],"""
    if old_choices in text:
        text = replace_once(text, old_choices, new_choices, "route mode choices")

    if "--bscr_ema_mu" not in text:
        marker = "    # Spectral analysis\n"
        text = replace_once(
            text,
            marker,
            RUNEXP_ARGS + marker,
            "BSCR parser arguments",
        )

    if "args.bscr_ema_mu = cli.bscr_ema_mu" not in text:
        marker = "    # FedSSP\n"
        positions = [m.start() for m in re.finditer(re.escape(marker), text)]
        if len(positions) < 2:
            raise RuntimeError("FedSSP mapping marker not found")
        pos = positions[1]
        text = text[:pos] + RUNEXP_MAPPING + text[pos:]

    if '"bscr_ema_mu": args.bscr_ema_mu' not in text:
        marker = '        "gcfl_eps1": args.gcfl_eps1,\n'
        text = replace_once(
            text,
            marker,
            RUNEXP_FIELDS + marker,
            "BSCR printed fields",
        )

    path.write_text(text, encoding="utf-8")
    print(f"[PATCHED] {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    repo = args.repo.resolve()

    server = repo / "openfgl/flcore/fedsla/server.py"
    run_exp = repo / "run_exp.py"
    bscr_utils = repo / "openfgl/flcore/fedsla/bscr_utils.py"
    for path in (server, run_exp, bscr_utils):
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    backup(server)
    backup(run_exp)
    patch_server(server)
    patch_run_exp(run_exp)

    print("\nNext command:")
    print(
        "python -m py_compile "
        "openfgl/flcore/fedsla/bscr_utils.py "
        "openfgl/flcore/fedsla/server.py run_exp.py"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())