import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from openfgl.flcore.base import BaseServer

from openfgl.flcore.fedsla.bsr_utils import (
    build_band_masks,
    build_chebyshev_response_matrix,
    combine_classifier_routes,
    compute_band_betas,
    compute_band_routes,
    parse_band_edges,
    project_chebyshev_response,
    reconstruct_chebyshev_coefficients,
    route_diversity_l1,
)


from openfgl.flcore.fedsla.bscr_utils import (
    build_bscr_routing,
    remove_weighted_consensus,
    save_bscr_diagnostics,
    uniformize_peer_routes,
    update_ema_by_client,
)

class FedSLAServer(BaseServer):
    """
    FedSLA server with optional SUPA:
    Spectral Update-fingerprint Personalized Aggregation.

    Default behavior:
        spectral_update_agg = False
        -> same as ordinary weighted FedAvg over uploadable global_state.

    SUPA behavior:
        spectral_update_agg = True
        -> compute client spectral update fingerprints from Chebyshev Theta_g updates;
        -> construct client-client similarity weights;
        -> send each client a personalized global_state.

    Main formula:
        Theta_{g,i}^{t+1}
        = (1 - beta) * Theta_avg^{t+1}
          + beta * sum_j pi_ij^t * Theta_j^{t+1}

    where pi_ij is computed from spectral update fingerprints.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        # FEDSLA_SERVER_NO_GLOBAL_TASK_V1
        # Strict canonical graph-FL evaluates client models
        # on client-local splits. The server only aggregates
        # uploaded state dictionaries and requires no global task.
        self.args = args
        self.message_pool = message_pool
        self.device = device
        self.personalized = False
        self.task = None

        # Cross-domain graph classification may have client-specific input dims.
        # Do not rely on a server-side model forward.


        self.global_state = None
        self.global_state_by_client = {}
        self.prev_avg_state = None
        self.round = 0

        # SUPA switches.
        self.spectral_update_agg = bool(getattr(args, "spectral_update_agg", False))
        self.supa_beta = float(getattr(args, "supa_beta", 0.5))
        self.supa_tau = float(getattr(args, "supa_tau", 0.5))
        self.supa_start_round = int(getattr(args, "supa_start_round", 1))
        self.supa_layers = str(getattr(args, "supa_layers", "conv2"))
        self.supa_normalize = str(getattr(args, "supa_normalize", "l1")).lower()
        self.supa_include_sample_weight = bool(
            getattr(args, "supa_include_sample_weight", True)
        )

                # SUPA-v2 options
        self.supa_center_fingerprint = bool(
            getattr(args, "supa_center_fingerprint", False)
        )
        self.supa_mask_self = bool(
            getattr(args, "supa_mask_self", False)
        )
        self.supa_adaptive_beta = bool(
            getattr(args, "supa_adaptive_beta", False)
        )
        self.supa_min_beta = float(
            getattr(args, "supa_min_beta", 0.0)
        )

        self.supa_conf_threshold = float(
            getattr(args, "supa_conf_threshold", 0.0)
        )

        self.supa_blend_scope = str(
            getattr(
                args,
                "supa_blend_scope",
                "all",
            )
        ).strip().lower()

        self.supa_route_mode = str(
            getattr(args, "supa_route_mode", "single")
        ).strip().lower()
        self.supa_anchor_mode = str(
            getattr(args, "supa_anchor_mode", "prev_avg")
        ).strip().lower()
        self.bsr_grid_size = int(
            getattr(args, "bsr_grid_size", 21)
        )
        self.bsr_band_edges = parse_band_edges(
            getattr(
                args,
                "bsr_band_edges",
                "0,0.6666667,1.3333333,2",
            )
        )
        self.bsr_similarity = str(
            getattr(args, "bsr_similarity", "hybrid")
        ).strip().lower()
        self.bsr_direction_weight = float(
            getattr(args, "bsr_direction_weight", 0.5)
        )
        self.bsr_energy_tau = float(
            getattr(args, "bsr_energy_tau", 0.25)
        )
        self.bsr_recon_ridge = float(
            getattr(args, "bsr_recon_ridge", 0.001)
        )
        self.bsr_band_gate = bool(
            getattr(args, "bsr_band_gate", True)
        )
        self.bsr_classifier_route = str(
            getattr(
                args,
                "bsr_classifier_route",
                "energy_weighted",
            )
        ).strip().lower()
        # BSCR: consensus-residual sparse band routing.
        self.bscr_ema_mu = float(getattr(args, "bscr_ema_mu", 0.9))
        self.bscr_peer_k = int(getattr(args, "bscr_peer_k", -1))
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
        self.bscr_agreement_mode = str(
            getattr(
                args,
                "bscr_agreement_mode",
                "legacy",
            )
        ).strip().lower()
        self.bscr_agreement_margin = float(
            getattr(
                args,
                "bscr_agreement_margin",
                0.0,
            )
        )
        self.bscr_agreement_temperature = float(
            getattr(
                args,
                "bscr_agreement_temperature",
                0.25,
            )
        )
        self.bscr_strength_mode = str(
            getattr(
                args,
                "bscr_strength_mode",
                "coupled",
            )
        ).strip().lower()
        self.bscr_peer_lambda_max = float(
            getattr(
                args,
                "bscr_peer_lambda_max",
                0.25,
            )
        )
        self.bscr_peer_conf_threshold = float(
            getattr(
                args,
                "bscr_peer_conf_threshold",
                0.0,
            )
        )
        self.bscr_warmup_rounds = int(
            getattr(args, "bscr_warmup_rounds", 5)
        )
        self.bscr_classifier_route = str(
            getattr(args, "bscr_classifier_route", "global")
        ).strip().lower()

        # Persistent states are keyed by real client IDs.
        self.bscr_ema_by_client = {}
        self.bscr_neighbor_history = {}

        if self.supa_route_mode not in [
            "single",
            "bsr",
            "bsr_uniform_peer",
            "bscr",
        ]:
            raise ValueError(
                "supa_route_mode must be one of "
                "['single', 'bsr', 'bsr_uniform_peer', 'bscr']"
            )

        if not 0.0 <= self.bscr_ema_mu < 1.0:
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
        if self.bscr_agreement_mode not in [
            "legacy",
            "hard",
            "soft",
            "off",
        ]:
            raise ValueError(
                "Unsupported bscr_agreement_mode"
            )
        if self.bscr_agreement_temperature <= 0.0:
            raise ValueError(
                "bscr_agreement_temperature "
                "must be positive"
            )
        if self.bscr_classifier_route not in [
            "global",
            "mean",
            "energy_weighted",
        ]:
            raise ValueError("Unsupported bscr_classifier_route")
        if self.supa_anchor_mode not in [
            "prev_avg",
            "sent",
        ]:
            raise ValueError(
                "supa_anchor_mode must be one of "
                "['prev_avg', 'sent']"
            )

        if self.bsr_grid_size < 3:
            raise ValueError(
                "bsr_grid_size must be >= 3"
            )

        if self.bsr_similarity not in [
            "energy",
            "direction",
            "hybrid",
        ]:
            raise ValueError(
                "Unsupported bsr_similarity"
            )

        if not (
            0.0
            <= self.bsr_direction_weight
            <= 1.0
        ):
            raise ValueError(
                "bsr_direction_weight must be in [0,1]"
            )

        if self.bsr_energy_tau <= 0.0:
            raise ValueError(
                "bsr_energy_tau must be > 0"
            )

        if self.bsr_recon_ridge < 0.0:
            raise ValueError(
                "bsr_recon_ridge must be >= 0"
            )

        if self.bsr_classifier_route not in [
            "global",
            "mean",
            "energy_weighted",
        ]:
            raise ValueError(
                "Unsupported bsr_classifier_route"
            )

        if self.supa_blend_scope not in [
            "all",
            "spectral",
        ]:
            raise ValueError(
                "supa_blend_scope must be "
                "one of ['all', 'spectral'], "
                f"got {self.supa_blend_scope}"
            )

        if self.supa_beta < 0.0 or self.supa_beta > 1.0:
            raise ValueError(f"supa_beta must be in [0, 1], got {self.supa_beta}")

        if self.supa_tau <= 0.0:
            raise ValueError(f"supa_tau must be > 0, got {self.supa_tau}")

        if self.supa_normalize not in ["l1", "l2", "none"]:
            raise ValueError(
                f"supa_normalize must be one of ['l1', 'l2', 'none'], "
                f"got {self.supa_normalize}"
            )

    # ------------------------------------------------------------------
    # Basic server message
    # ------------------------------------------------------------------
    def send_message(self):
        self.message_pool["server"] = {
            "round": self.round,
            "global_state": self.global_state if self.global_state is not None else {},
            "global_state_by_client": self.global_state_by_client,
            "supa_summary": getattr(self, "supa_summary", {}),
        }

    # ------------------------------------------------------------------
    # Main aggregation
    # ------------------------------------------------------------------
    def execute(self):
        if self.supa_route_mode in {
            "bsr",
            "bsr_uniform_peer",
            "bscr",
        }:
            return self._execute_bsr()
        return self._execute_single()

    def _is_bsr_classifier_key(
        self,
        key: str,
    ) -> bool:
        return (
            key == "conv2.bias"
            or key.startswith("fc.")
        )

    def _execute_bsr(self):
        sampled_clients = self.message_pool[
            "sampled_clients"
        ]

        sent_snapshot = {
            client_id: self._clone_state(state)
            for client_id, state in (
                self.global_state_by_client.items()
            )
        }

        active_client_ids = []
        global_states = []
        num_samples = []

        for client_id in sampled_clients:
            key = f"client_{client_id}"

            if key not in self.message_pool:
                continue

            state = self.message_pool[key].get(
                "global_state",
                {},
            )
            num_client_samples = (
                self.message_pool[key].get(
                    "num_samples",
                    0,
                )
            )

            if state and num_client_samples > 0:
                active_client_ids.append(
                    client_id
                )
                global_states.append(state)
                num_samples.append(
                    num_client_samples
                )

        if len(global_states) == 0:
            return

        compatible_keys = (
            self._get_compatible_keys(
                global_states
            )
        )

        if len(compatible_keys) == 0:
            raise RuntimeError(
                "No compatible keys found among "
                "client global states."
            )

        base_weights = (
            self._base_agg_weights(
                num_samples
            )
        )
        avg_state = (
            self._weighted_sum_states(
                states=global_states,
                keys=compatible_keys,
                weights=base_weights,
            )
        )

        self.supa_summary = {
            "active": 0,
            "route_mode_bsr": 1.0,
            "beta": float(self.supa_beta),
            "tau": float(self.supa_tau),
            "num_clients": int(
                len(active_client_ids)
            ),
            "anchor_exact_rate": 0.0,
            "bsr_num_bands": float(
                len(self.bsr_band_edges) - 1
            ),
            "bsr_route_diversity_l1": 0.0,
            "bsr_reconstruction_error": 0.0,
        }

        use_bsr = (
            self.spectral_update_agg
            and self.prev_avg_state is not None
            and self.round
            >= self.supa_start_round
            and len(global_states) > 1
        )

        global_state_by_client = {
            client_id: self._clone_state(
                avg_state
            )
            for client_id in active_client_ids
        }

        if use_bsr:
            spectral_keys = [
                key
                for key in compatible_keys
                if self._is_supa_theta_key(key)
                and key in self.prev_avg_state
            ]

            if len(spectral_keys) != 1:
                raise RuntimeError(
                    "BSR-v1 expects exactly one "
                    "shared spectral tensor. "
                    f"Found: {spectral_keys}. "
                    "Use --supa_layers conv2."
                )

            theta_key = spectral_keys[0]
            average_theta = (
                avg_state[theta_key]
                .detach()
                .float()
                .cpu()
            )

            local_thetas = torch.stack(
                [
                    state[theta_key]
                    .detach()
                    .float()
                    .cpu()
                    for state in global_states
                ],
                dim=0,
            )

            anchor_thetas = []
            exact_count = 0

            for client_id in active_client_ids:
                anchor = None

                if (
                    self.supa_anchor_mode == "sent"
                    and client_id in sent_snapshot
                    and theta_key
                    in sent_snapshot[client_id]
                    and tuple(
                        sent_snapshot[
                            client_id
                        ][theta_key].shape
                    )
                    == tuple(average_theta.shape)
                ):
                    anchor = (
                        sent_snapshot[
                            client_id
                        ][theta_key]
                        .detach()
                        .float()
                        .cpu()
                    )
                    exact_count += 1

                if anchor is None:
                    anchor = (
                        self.prev_avg_state[
                            theta_key
                        ]
                        .detach()
                        .float()
                        .cpu()
                    )

                anchor_thetas.append(anchor)

            anchor_thetas = torch.stack(
                anchor_thetas,
                dim=0,
            )
            delta_thetas = (
                local_thetas
                - anchor_thetas
            )

            if float(
                torch.sum(
                    torch.abs(delta_thetas)
                ).item()
            ) > 1e-12:
                (
                    lambdas,
                    cheb_matrix,
                ) = (
                    build_chebyshev_response_matrix(
                        self.bsr_grid_size,
                        local_thetas.size(1),
                        device=local_thetas.device,
                        dtype=local_thetas.dtype,
                    )
                )

                band_masks = build_band_masks(
                    lambdas,
                    self.bsr_band_edges,
                )
                local_responses = (
                    project_chebyshev_response(
                        local_thetas,
                        cheb_matrix,
                    )
                )
                delta_responses = (
                    project_chebyshev_response(
                        delta_thetas,
                        cheb_matrix,
                    )
                )
                average_response = (
                    project_chebyshev_response(
                        average_theta,
                        cheb_matrix,
                    )
                )

                bscr_diagnostics = {}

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

                    # Keep the old BSR beta so this is a clean attribution study.
                    mean_route = routes.mean(dim=0)
                    fallback_beta = self._compute_adaptive_beta(mean_route)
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
                        # Preserve each row's self weight; make only peers uniform.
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
                    # Step 1: remove the cross-client common update direction.
                    residual_responses, _ = remove_weighted_consensus(
                        delta_responses,
                        base_weights,
                    )

                    # Step 2: maintain client-keyed time-stable fingerprints.
                    ema_responses = update_ema_by_client(
                        residual_responses,
                        active_client_ids,
                        self.bscr_ema_by_client,
                        self.bscr_ema_mu,
                    )

                    # Step 3: construct peer-only mutual-Top-k sparse routes.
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
                        stability_threshold=self.bscr_stability_threshold,
                        alpha_min=self.bscr_alpha_min,
                        alpha_max=self.bscr_alpha_max,
                        agreement_gate=self.bscr_agreement_gate,
                        warmup_active=warmup_active,
                        agreement_mode=(
                            self.bscr_agreement_mode
                        ),
                        agreement_margin=(
                            self.bscr_agreement_margin
                        ),
                        agreement_temperature=(
                            self.bscr_agreement_temperature
                        ),
                        strength_mode=(
                            self.bscr_strength_mode
                        ),
                        peer_lambda_max=(
                            self.bscr_peer_lambda_max
                        ),
                        peer_conf_threshold=(
                            self.bscr_peer_conf_threshold
                        ),
                    )

                    normalized_energy = bscr_diagnostics[
                        "normalized_energy"
                    ]
                    direction_similarity = bscr_diagnostics[
                        "direction_similarity"
                    ]
                    # For BSCR this is peer-only entropy.
                    band_entropy = bscr_diagnostics["peer_entropy"]

                    (
                        classifier_routes,
                        classifier_betas,
                    ) = combine_classifier_routes(
                        routes,
                        band_betas,
                        normalized_energy,
                        self.bscr_classifier_route,
                    )

                    # Save the actual route strength used in reconstruction.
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

                self._save_bsr_route_snapshot(
                    active_client_ids=active_client_ids,
                    routes=routes,
                    band_betas=band_betas,
                    band_entropy=band_entropy,
                    normalized_energy=normalized_energy,
                    direction_similarity=direction_similarity,
                    classifier_routes=classifier_routes,
                    classifier_betas=classifier_betas,
                    base_weights=base_weights,
                    exact_count=exact_count,
                )

                # Optional BSR route snapshot export.
                # This block only writes diagnostics and does not
                # modify routes, aggregation, or model parameters.
                import os

                save_routes = os.environ.get(
                    "BSR_SAVE_ROUTES",
                    "0",
                ).strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }

                route_dir_text = os.environ.get(
                    "BSR_ROUTE_DIR",
                    "",
                ).strip()

                if save_routes and route_dir_text:
                    from pathlib import Path
                    import numpy as np

                    round_id = int(
                        getattr(self, "round", -1)
                    )

                    try:
                        save_every = max(
                            1,
                            int(
                                os.environ.get(
                                    "BSR_SAVE_ROUTE_EVERY",
                                    "1",
                                )
                            ),
                        )
                    except ValueError:
                        save_every = 1

                    selected_text = os.environ.get(
                        "BSR_SAVE_ROUTE_ROUNDS",
                        "",
                    ).strip()

                    if selected_text:
                        selected_rounds = {
                            int(item)
                            for item in selected_text.replace(
                                ",",
                                " ",
                            ).split()
                            if item
                        }
                        should_save = (
                            round_id in selected_rounds
                        )
                    else:
                        should_save = (
                            round_id % save_every == 0
                        )

                    if should_save:
                        route_dir = Path(
                            route_dir_text
                        )
                        route_dir.mkdir(
                            parents=True,
                            exist_ok=True,
                        )

                        destination = (
                            route_dir
                            / f"round_{round_id:04d}.npz"
                        )
                        temporary = (
                            route_dir
                            / (
                                f"round_{round_id:04d}"
                                ".npz.tmp"
                            )
                        )

                        def as_numpy(value):
                            if hasattr(
                                value,
                                "detach",
                            ):
                                value = (
                                    value.detach()
                                    .float()
                                    .cpu()
                                    .numpy()
                                )
                            return np.asarray(value)

                        exact_rate = (
                            float(exact_count)
                            / float(
                                max(
                                    len(
                                        active_client_ids
                                    ),
                                    1,
                                )
                            )
                        )

                        payload = {
                            "round": np.asarray(
                                round_id,
                                dtype=np.int64,
                            ),
                            "client_ids": np.asarray(
                                active_client_ids,
                                dtype=np.int64,
                            ),
                            "routes": as_numpy(
                                routes
                            ),
                            "band_betas": as_numpy(
                                band_betas
                            ),
                            "band_entropy": as_numpy(
                                band_entropy
                            ),
                            "normalized_energy": (
                                as_numpy(
                                    normalized_energy
                                )
                            ),
                            "direction_similarity": (
                                as_numpy(
                                    direction_similarity
                                )
                            ),
                            "classifier_routes": (
                                as_numpy(
                                    classifier_routes
                                )
                            ),
                            "classifier_betas": (
                                as_numpy(
                                    classifier_betas
                                )
                            ),
                            "base_weights": as_numpy(
                                base_weights
                            ),
                            "band_edges": np.asarray(
                                self.bsr_band_edges,
                                dtype=np.float64,
                            ),
                            "anchor_exact_rate": (
                                np.asarray(
                                    exact_rate,
                                    dtype=np.float64,
                                )
                            ),
                            "anchor_mode": np.asarray(
                                str(
                                    self.supa_anchor_mode
                                )
                            ),
                            "similarity": np.asarray(
                                str(
                                    self.bsr_similarity
                                )
                            ),
                            "classifier_route_mode": (
                                np.asarray(
                                    str(
                                        self.bsr_classifier_route
                                    )
                                )
                            ),
                            "band_gate": np.asarray(
                                int(
                                    bool(
                                        self.bsr_band_gate
                                    )
                                ),
                                dtype=np.int64,
                            ),
                        }

                        with temporary.open(
                            "wb"
                        ) as handle:
                            np.savez_compressed(
                                handle,
                                **payload,
                            )

                        os.replace(
                            temporary,
                            destination,
                        )

                reconstruction_errors = []

                for row_index, client_id in enumerate(
                    active_client_ids
                ):
                    target_response = (
                        average_response.clone()
                    )

                    for (
                        band_index,
                        band_mask,
                    ) in enumerate(band_masks):
                        routed_response = (
                            torch.einsum(
                                "m,mgio->gio",
                                routes[
                                    band_index,
                                    row_index,
                                ],
                                local_responses,
                            )
                        )
                        beta = band_betas[
                            band_index,
                            row_index,
                        ]

                        target_response[
                            band_mask
                        ] = (
                            average_response[
                                band_mask
                            ]
                            + beta
                            * (
                                routed_response[
                                    band_mask
                                ]
                                - average_response[
                                    band_mask
                                ]
                            )
                        )

                    (
                        personalized_theta,
                        reconstruction_error,
                    ) = (
                        reconstruct_chebyshev_coefficients(
                            cheb_matrix,
                            target_response,
                            average_theta,
                            self.bsr_recon_ridge,
                        )
                    )
                    reconstruction_errors.append(
                        reconstruction_error
                    )

                    personalized_state = (
                        self._clone_state(
                            avg_state
                        )
                    )
                    personalized_state[
                        theta_key
                    ] = personalized_theta.to(
                        device=avg_state[
                            theta_key
                        ].device,
                        dtype=avg_state[
                            theta_key
                        ].dtype,
                    )

                    if (
                        classifier_routes
                        is not None
                        and classifier_betas
                        is not None
                    ):
                        route_weights = (
                            classifier_routes[
                                row_index
                            ]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        classifier_beta = float(
                            classifier_betas[
                                row_index
                            ].item()
                        )

                        for key in compatible_keys:
                            if not (
                                self._is_bsr_classifier_key(
                                    key
                                )
                            ):
                                continue

                            average_value = avg_state[key]

                            if not (
                                torch.is_tensor(
                                    average_value
                                )
                                and torch.is_floating_point(
                                    average_value
                                )
                            ):
                                continue

                            routed_value = (
                                torch.zeros_like(
                                    average_value
                                )
                            )

                            for (
                                state,
                                weight,
                            ) in zip(
                                global_states,
                                route_weights,
                            ):
                                routed_value += (
                                    state[key].to(
                                        device=(
                                            routed_value.device
                                        ),
                                        dtype=(
                                            routed_value.dtype
                                        ),
                                    )
                                    * float(weight)
                                )

                            personalized_state[
                                key
                            ] = (
                                average_value
                                + classifier_beta
                                * (
                                    routed_value
                                    - average_value
                                )
                            ).detach().clone()

                    global_state_by_client[
                        client_id
                    ] = personalized_state

                diagonal = torch.diagonal(
                    routes,
                    dim1=1,
                    dim2=2,
                )

                band_names = [
                    "low",
                    "mid",
                    "high",
                ]

                summary = {
                    "active": 1,
                    "route_mode_bsr": 1.0,
                    "beta": float(
                        self.supa_beta
                    ),
                    "tau": float(
                        self.supa_tau
                    ),
                    "num_clients": int(
                        len(active_client_ids)
                    ),
                    "fingerprint_dim": int(
                        self.bsr_grid_size
                    ),
                    "anchor_exact_rate": float(
                        exact_count
                        / max(
                            1,
                            len(active_client_ids),
                        )
                    ),
                    "bsr_num_bands": float(
                        len(band_masks)
                    ),
                    "bsr_route_diversity_l1": (
                        route_diversity_l1(
                            routes
                        )
                    ),
                    "bsr_reconstruction_error": float(
                        sum(reconstruction_errors)
                        / max(
                            1,
                            len(
                                reconstruction_errors
                            ),
                        )
                    ),
                    "active_client_ratio": float(
                        (
                            band_betas.mean(
                                dim=0
                            )
                            > 0
                        )
                        .float()
                        .mean()
                        .item()
                    ),
                    "bsr_direction_similarity_mean": float(
                        direction_similarity.mean().item()
                    ),
                }

                for band_index in range(
                    len(band_masks)
                ):
                    band_name = (
                        band_names[band_index]
                        if band_index
                        < len(band_names)
                        else f"band{band_index}"
                    )
                    summary[
                        f"bsr_beta_{band_name}_mean"
                    ] = float(
                        band_betas[
                            band_index
                        ].mean().item()
                    )
                    summary[
                        f"bsr_entropy_{band_name}_mean"
                    ] = float(
                        band_entropy[
                            band_index
                        ].mean().item()
                    )
                    summary[
                        f"bsr_self_{band_name}_mean"
                    ] = float(
                        diagonal[
                            band_index
                        ].mean().item()
                    )
                    summary[
                        f"bsr_energy_{band_name}_mean"
                    ] = float(
                        normalized_energy[
                            :,
                            band_index,
                        ].mean().item()
                    )

                self.supa_summary = summary
                if self.supa_route_mode == "bsr_uniform_peer":
                    self.supa_summary[
                        "route_mode_bsr_uniform_peer"
                    ] = 1.0
                elif self.supa_route_mode == "bscr":
                    self.supa_summary["route_mode_bscr"] = 1.0
                    self.supa_summary["bscr_lambda_mean"] = float(
                        band_betas.mean().item()
                    )
                    self.supa_summary[
                        "bscr_peer_confidence_mean"
                    ] = float(
                        bscr_diagnostics["peer_confidence"].mean().item()
                    )
                    self.supa_summary["bscr_stability_mean"] = float(
                        bscr_diagnostics["stability"].mean().item()
                    )
                    self.supa_summary["bscr_agreement_mean"] = float(
                        bscr_diagnostics["agreement"].mean().item()
                    )
                    self.supa_summary[
                        "bscr_raw_agreement_mean"
                    ] = float(
                        bscr_diagnostics[
                            "raw_agreement"
                        ].mean().item()
                    )
                    self.supa_summary[
                        "bscr_agreement_gate_mean"
                    ] = float(
                        bscr_diagnostics[
                            "agreement_gate"
                        ].mean().item()
                    )
                    self.supa_summary[
                        "bscr_self_retention_mean"
                    ] = float(
                        bscr_diagnostics["self_retention"].mean().item()
                    )
                    self.supa_summary[
                        "bscr_effective_neighbors_mean"
                    ] = float(
                        bscr_diagnostics[
                            "effective_neighbors"
                        ].mean().item()
                    )
                    self.supa_summary["bscr_peer_gap_mean"] = float(
                        bscr_diagnostics["peer_gap"].mean().item()
                    )

        self.global_state = avg_state
        self.global_state_by_client = (
            global_state_by_client
        )
        self.prev_avg_state = (
            self._clone_state(
                avg_state
            )
        )
        self.round += 1

        self.message_pool["server"] = {
            "round": self.round,
            "global_state": self.global_state,
            "global_state_by_client": (
                self.global_state_by_client
            ),
            "supa_summary": self.supa_summary,
        }
    def _save_bsr_route_snapshot(
        self,
        *,
        active_client_ids,
        routes,
        band_betas,
        band_entropy,
        normalized_energy,
        direction_similarity,
        classifier_routes,
        classifier_betas,
        base_weights,
        exact_count,
    ):
        # Save BSR routing tensors without changing training.
        import os
        from pathlib import Path

        import numpy as np

        enabled = os.environ.get(
            "BSR_SAVE_ROUTES",
            "0",
        ).strip().lower()

        if enabled not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return

        round_id = int(
            getattr(self, "round", -1)
        )

        every_text = os.environ.get(
            "BSR_SAVE_ROUTE_EVERY",
            "1",
        )
        try:
            every = max(
                1,
                int(every_text),
            )
        except ValueError:
            every = 1

        selected_text = os.environ.get(
            "BSR_SAVE_ROUTE_ROUNDS",
            "",
        ).strip()

        if selected_text:
            selected_rounds = {
                int(item)
                for item in selected_text.replace(
                    ",",
                    " ",
                ).split()
                if item
            }
            if round_id not in selected_rounds:
                return
        elif round_id % every != 0:
            return

        args = getattr(
            self,
            "args",
            None,
        )
        result_root = getattr(
            args,
            "result_root",
            "./results",
        )
        exp_name = getattr(
            args,
            "exp",
            None,
        )

        if not exp_name:
            return

        route_dir = (
            Path(result_root)
            / str(exp_name)
            / "bsr_routes"
        )
        route_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination = (
            route_dir
            / f"round_{round_id:04d}.npz"
        )
        temporary = destination.with_suffix(
            ".npz.tmp"
        )

        def as_numpy(value):
            if hasattr(value, "detach"):
                value = (
                    value.detach()
                    .float()
                    .cpu()
                    .numpy()
                )
            return np.asarray(value)

        num_clients = len(
            active_client_ids
        )
        exact_rate = (
            float(exact_count)
            / float(max(num_clients, 1))
        )

        payload = {
            "round": np.asarray(
                round_id,
                dtype=np.int64,
            ),
            "client_ids": np.asarray(
                active_client_ids,
                dtype=np.int64,
            ),
            "routes": as_numpy(routes),
            "band_betas": as_numpy(
                band_betas
            ),
            "band_entropy": as_numpy(
                band_entropy
            ),
            "normalized_energy": as_numpy(
                normalized_energy
            ),
            "direction_similarity": as_numpy(
                direction_similarity
            ),
            "classifier_routes": as_numpy(
                classifier_routes
            ),
            "classifier_betas": as_numpy(
                classifier_betas
            ),
            "base_weights": as_numpy(
                base_weights
            ),
            "band_edges": np.asarray(
                self.bsr_band_edges,
                dtype=np.float64,
            ),
            "anchor_exact_rate": np.asarray(
                exact_rate,
                dtype=np.float64,
            ),
            "anchor_mode": np.asarray(
                str(self.supa_anchor_mode)
            ),
            "similarity": np.asarray(
                str(self.bsr_similarity)
            ),
            "classifier_route_mode": np.asarray(
                str(
                    self.bsr_classifier_route
                )
            ),
            "band_gate": np.asarray(
                int(bool(self.bsr_band_gate)),
                dtype=np.int64,
            ),
        }

        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                **payload,
            )

        os.replace(
            temporary,
            destination,
        )

    def _execute_single(self):
        sampled_clients = self.message_pool["sampled_clients"]

        active_client_ids = []
        global_states = []
        num_samples = []

        for client_id in sampled_clients:
            key = f"client_{client_id}"
            if key not in self.message_pool:
                continue

            state = self.message_pool[key].get("global_state", {})
            n = self.message_pool[key].get("num_samples", 0)

            if state and n > 0:
                active_client_ids.append(client_id)
                global_states.append(state)
                num_samples.append(n)

        if len(global_states) == 0:
            return

        compatible_keys = self._get_compatible_keys(global_states)
        if len(compatible_keys) == 0:
            raise RuntimeError(
                "No compatible keys found among client global states. "
                "Please check global_state_dict() and cross-domain dimensions."
            )

        base_weights = self._base_agg_weights(num_samples)

        # Ordinary weighted average. This is also the global anchor in SUPA.
        avg_state = self._weighted_sum_states(
            states=global_states,
            keys=compatible_keys,
            weights=base_weights,
        )

        use_supa = (
            self.spectral_update_agg
            and self.prev_avg_state is not None
            and self.round >= self.supa_start_round
            and len(global_states) > 1
        )

        self.supa_summary = {
            "active": 0,
            "beta": float(self.supa_beta),
            "tau": float(self.supa_tau),
            "num_clients": int(len(active_client_ids)),
            "fingerprint_dim": 0,
            "self_weight_mean": 0.0,
            "self_weight_min": 0.0,
            "self_weight_max": 0.0,
            "entropy_mean": 0.0,
        }

        if use_supa:
            fingerprints, fp_keys = self._compute_spectral_update_fingerprints(
                states=global_states,
                prev_state=self.prev_avg_state,
                keys=compatible_keys,
            )

            if fingerprints is not None and fingerprints.size(1) > 0:
                pi = self._compute_supa_weights(
                    fingerprints=fingerprints,
                    base_weights=base_weights,
                )

                global_state_by_client = {}

                beta_vec = self._compute_adaptive_beta(pi)

                global_state_by_client = {}

                for row_idx, client_id in enumerate(active_client_ids):
                    sim_state = self._weighted_sum_states(
                        states=global_states,
                        keys=compatible_keys,
                        weights=pi[row_idx].detach().cpu().tolist(),
                    )

                    personalized_state = self._blend_states(
                        avg_state=avg_state,
                        sim_state=sim_state,
                        beta=float(beta_vec[row_idx].item()),
                    )

                    global_state_by_client[client_id] = personalized_state

                diag_weights = torch.diag(pi)
                entropy = -(pi * torch.log(pi + 1e-12)).sum(dim=1)

                self.supa_summary = {
                    "active": 1,
                    "beta": float(self.supa_beta),
                    "beta_mean": float(beta_vec.mean().item()),
                    "beta_min": float(beta_vec.min().item()),
                    "beta_max": float(beta_vec.max().item()),
                    "tau": float(self.supa_tau),
                    "num_clients": int(len(active_client_ids)),
                    "fingerprint_dim": int(fingerprints.size(1)),
                    "self_weight_mean": float(diag_weights.mean().item()),
                    "self_weight_min": float(diag_weights.min().item()),
                    "self_weight_max": float(diag_weights.max().item()),
                    "entropy_mean": float(entropy.mean().item()),
                    "center_fingerprint": float(self.supa_center_fingerprint),
                    "mask_self": float(self.supa_mask_self),
                    "adaptive_beta": float(self.supa_adaptive_beta),
                    "conf_threshold": float(self.supa_conf_threshold),
                    "active_client_ratio": float(
                        (beta_vec > 0).float().mean().item()
                    ),
                }
            else:
                # If no spectral keys are available, fallback to FedAvg.
                global_state_by_client = {
                    client_id: self._clone_state(avg_state)
                    for client_id in active_client_ids
                }
        else:
            global_state_by_client = {
                client_id: self._clone_state(avg_state)
                for client_id in active_client_ids
            }

        self.global_state = avg_state
        self.global_state_by_client = global_state_by_client

        # Store previous average state as the common anchor for next-round update.
        self.prev_avg_state = self._clone_state(avg_state)

        self.round += 1

        self.message_pool["server"] = {
            "round": self.round,
            "global_state": self.global_state,
            "global_state_by_client": self.global_state_by_client,
            "supa_summary": self.supa_summary,
        }

    # ------------------------------------------------------------------
    # State aggregation helpers
    # ------------------------------------------------------------------
    def _get_compatible_keys(self, states: List[Dict[str, torch.Tensor]]) -> List[str]:
        common_keys = set(states[0].keys())
        for state in states[1:]:
            common_keys &= set(state.keys())

        compatible_keys = []

        for key in sorted(common_keys):
            first_value = states[0][key]

            if not torch.is_tensor(first_value):
                continue

            first_shape = tuple(first_value.shape)
            ok = True

            for state in states[1:]:
                value = state[key]
                if (not torch.is_tensor(value)) or tuple(value.shape) != first_shape:
                    ok = False
                    break

            if ok:
                compatible_keys.append(key)

        return compatible_keys

    def _base_agg_weights(self, num_samples: List[int]) -> List[float]:
        agg_weight = getattr(self.args, "agg_weight", "sample")

        if agg_weight not in ["sample", "uniform"]:
            raise ValueError(f"Unsupported agg_weight: {agg_weight}")

        if agg_weight == "sample":
            total_samples = float(sum(num_samples))
            return [float(n) / total_samples for n in num_samples]

        return [1.0 / float(len(num_samples)) for _ in num_samples]

    def _weighted_sum_states(
        self,
        states: List[Dict[str, torch.Tensor]],
        keys: List[str],
        weights: List[float],
    ) -> Dict[str, torch.Tensor]:
        out = {}

        for key in keys:
            first_value = states[0][key]

            if not torch.is_tensor(first_value):
                continue

            if not torch.is_floating_point(first_value):
                out[key] = first_value.detach().clone()
                continue

            avg_value = torch.zeros_like(first_value)

            for state, weight in zip(states, weights):
                value = state[key].to(
                    device=avg_value.device,
                    dtype=avg_value.dtype,
                )
                avg_value += value * float(weight)

            out[key] = avg_value.detach().clone()

        return out

    def _should_personalize_key(
        self,
        key: str,
    ) -> bool:
        """Return whether a shared tensor uses SUPA mixing."""
        if self.supa_blend_scope == "all":
            return True

        return key == "conv2.Theta_g"

    def _blend_states(
        self,
        avg_state: Dict[str, torch.Tensor],
        sim_state: Dict[str, torch.Tensor],
        beta: float,
    ) -> Dict[str, torch.Tensor]:
        out = {}

        for key, avg_value in avg_state.items():
            can_blend = (
                self._should_personalize_key(key)
                and key in sim_state
                and torch.is_tensor(avg_value)
                and torch.is_tensor(sim_state[key])
                and torch.is_floating_point(avg_value)
            )

            if can_blend:
                sim_value = sim_state[key].to(
                    device=avg_value.device,
                    dtype=avg_value.dtype,
                )
                out[key] = (
                    (1.0 - beta) * avg_value
                    + beta * sim_value
                ).detach().clone()
            else:
                out[key] = (
                    avg_value.detach().clone()
                )

        return out

    def _clone_state(self, state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().clone() if torch.is_tensor(v) else v
            for k, v in state.items()
        }

    # ------------------------------------------------------------------
    # SUPA fingerprint helpers
    # ------------------------------------------------------------------
    def _selected_supa_layers(self) -> Optional[List[str]]:
        layers = self.supa_layers.strip().lower()

        if layers in ["all", "*"]:
            return None

        if layers in ["none", ""]:
            return []

        return [x.strip() for x in layers.split(",") if x.strip()]

    def _is_supa_theta_key(self, key: str) -> bool:
        # We only use Chebyshev spectral response tensors.
        # Typical key: conv2.Theta_g
        if not key.endswith("Theta_g"):
            return False

        layers = self._selected_supa_layers()

        if layers is None:
            return True

        if len(layers) == 0:
            return False

        key_lower = key.lower()

        for layer in layers:
            # Accept "conv2" matching "conv2.Theta_g".
            if key_lower == f"{layer}.theta_g":
                return True
            if key_lower.startswith(f"{layer}.") and key_lower.endswith("theta_g"):
                return True

        return False

    def _compute_spectral_update_fingerprints(
        self,
        states: List[Dict[str, torch.Tensor]],
        prev_state: Dict[str, torch.Tensor],
        keys: List[str],
    ) -> Tuple[Optional[torch.Tensor], List[str]]:
        spectral_keys = [
            key for key in keys
            if self._is_supa_theta_key(key) and key in prev_state
        ]

        usable_keys = []

        for key in spectral_keys:
            prev_value = prev_state[key]
            if not torch.is_tensor(prev_value):
                continue
            if not torch.is_floating_point(prev_value):
                continue

            shape_ok = True
            prev_shape = tuple(prev_value.shape)

            for state in states:
                if key not in state:
                    shape_ok = False
                    break
                value = state[key]
                if (not torch.is_tensor(value)) or tuple(value.shape) != prev_shape:
                    shape_ok = False
                    break

            if shape_ok:
                usable_keys.append(key)

        if len(usable_keys) == 0:
            return None, []

        fingerprints = []

        for state in states:
            parts = []

            for key in usable_keys:
                value = state[key].detach().float().cpu()
                prev_value = prev_state[key].detach().float().cpu()

                delta = value - prev_value

                # For Chebyshev matrix-valued response:
                #   Theta_g: [K, d_in, d_out]
                # fingerprint uses per-order Frobenius norm.
                if delta.dim() >= 3:
                    delta_flat = delta.reshape(delta.shape[0], -1)
                    norms = torch.norm(delta_flat, p=2, dim=1)
                else:
                    norms = torch.norm(delta.reshape(1, -1), p=2, dim=1)

                parts.append(torch.log1p(norms))

            q = torch.cat(parts, dim=0)

            if self.supa_normalize == "l1":
                q = q / (q.sum() + 1e-12)
            elif self.supa_normalize == "l2":
                q = q / (torch.norm(q, p=2) + 1e-12)
            elif self.supa_normalize == "none":
                pass

            fingerprints.append(q)

        fingerprints = torch.stack(fingerprints, dim=0)

        # If all fingerprints are zero, cosine similarity is meaningless.
        if float(torch.sum(torch.abs(fingerprints)).item()) <= 1e-12:
            return None, usable_keys

        return fingerprints, usable_keys

    def _compute_supa_weights(
        self,
        fingerprints: torch.Tensor,
        base_weights: List[float],
    ) -> torch.Tensor:
        """
        fingerprints: [num_clients, fingerprint_dim]

        SUPA-v2:
        1. optionally center fingerprints across clients;
        2. compute cosine similarity;
        3. optionally mask self-similarity to avoid trivial self-dominance;
        4. optionally include sample weights.
        """
        q = fingerprints.float()

        if self.supa_center_fingerprint:
            q = q - q.mean(dim=0, keepdim=True)

        q = F.normalize(q, p=2, dim=1, eps=1e-12)
        sim = torch.matmul(q, q.t())

        num_clients = sim.size(0)

        if self.supa_mask_self and num_clients > 1:
            eye = torch.eye(
                num_clients,
                dtype=torch.bool,
                device=sim.device,
            )
            sim = sim.masked_fill(eye, -1e9)

        logits = sim / self.supa_tau

        if self.supa_include_sample_weight:
            base = torch.tensor(
                base_weights,
                dtype=logits.dtype,
                device=logits.device,
            )

            if self.supa_mask_self and num_clients > 1:
                # For each row, remove self from sample-weight normalization.
                base_matrix = base.view(1, -1).repeat(num_clients, 1)
                eye = torch.eye(
                    num_clients,
                    dtype=torch.bool,
                    device=logits.device,
                )
                base_matrix = base_matrix.masked_fill(eye, 0.0)
                base_matrix = base_matrix / (
                    base_matrix.sum(dim=1, keepdim=True) + 1e-12
                )
                logits = logits + torch.log(base_matrix + 1e-12)
            else:
                logits = logits + torch.log(base.view(1, -1) + 1e-12)

        pi = torch.softmax(logits, dim=1)

        return pi
    
    def _compute_adaptive_beta(self, pi: torch.Tensor) -> torch.Tensor:
        """
        Heterogeneity-adaptive beta.

        The confidence is computed from the entropy of personalized
        aggregation weights:

            confidence_i = 1 - H(pi_i) / log(N)

        If the confidence is below supa_conf_threshold, the similarity
        distribution is too close to uniform, indicating weak or ambiguous
        heterogeneity. In this case, SUPA is disabled for client i and
        the model degenerates to the global anchor.
        """
        num_clients = pi.size(1)

        if not self.supa_adaptive_beta or num_clients <= 1:
            return torch.full(
                (pi.size(0),),
                fill_value=float(self.supa_beta),
                dtype=pi.dtype,
                device=pi.device,
            )

        entropy = -(pi * torch.log(pi + 1e-12)).sum(dim=1)
        max_entropy = math.log(float(num_clients))

        confidence = 1.0 - entropy / (max_entropy + 1e-12)
        confidence = torch.clamp(confidence, min=0.0, max=1.0)

        beta = self.supa_min_beta + (
            self.supa_beta - self.supa_min_beta
        ) * confidence

        beta = torch.clamp(
            beta,
            min=float(self.supa_min_beta),
            max=float(self.supa_beta),
        )

        if self.supa_conf_threshold > 0.0:
            beta = torch.where(
                confidence >= float(self.supa_conf_threshold),
                beta,
                torch.zeros_like(beta),
            )

        return beta