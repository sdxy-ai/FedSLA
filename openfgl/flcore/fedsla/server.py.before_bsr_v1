import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from openfgl.flcore.base import BaseServer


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
        super().__init__(args, global_data, data_dir, message_pool, device)

        # Cross-domain graph classification may have client-specific input dims.
        # Do not rely on a server-side model forward.
        self.task.model = None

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