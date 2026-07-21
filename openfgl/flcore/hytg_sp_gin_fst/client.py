from __future__ import annotations

import copy
import os
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.probe import spectral_update_fingerprint
from openfgl.flcore.hytg_sp_gin.utils import clone_state, relative_update_norm
from openfgl.flcore.hytg_sp_gin_fst.fst_utils import (
    Band,
    band_shaping_operator,
    band_similarity,
    desired_band_scale,
    normalize_profile,
    paired_gain_statistics,
    parse_bands,
    raw_band_energy_profile,
)
from openfgl.flcore.hytg_sp_gin_fst.model import upgrade_model_to_fst


TensorState = Dict[str, torch.Tensor]


class HyTGSPGINFSTClient(HyTGSPGINClient):
    """HyTG-SP-GIN v2.1 plus utility-constrained frequency-selective transfer.

    ``FST_MODE=off`` is the identity branch.
    ``FST_MODE=probe`` evaluates pair-band candidates but restores identity.
    ``FST_MODE=on`` applies only calibration-accepted band shaping.
    """

    def __init__(
        self,
        args,
        client_id,
        data,
        data_dir,
        message_pool,
        device,
    ) -> None:
        super().__init__(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

        self.fst_mode = str(os.environ.get("FST_MODE", "off")).strip().lower()
        self.fst_bands: Tuple[Band, ...] = parse_bands(
            os.environ.get(
                "FST_BANDS",
                "low:0:0.6666667|mid:0.6666667:1.3333333|high:1.3333333:2",
            )
        )
        self.fst_warmup_rounds = int(os.environ.get("FST_WARMUP_ROUNDS", "10"))
        self.fst_probe_every = int(os.environ.get("FST_PROBE_EVERY", "5"))
        self.fst_max_strength = float(os.environ.get("FST_MAX_STRENGTH", "0.10"))
        self.fst_probe_strength = float(
            os.environ.get("FST_PROBE_STRENGTH", "1.0")
        )
        self.fst_min_point_scale = float(
            os.environ.get("FST_MIN_POINT_SCALE", "0.75")
        )
        self.fst_max_point_scale = float(
            os.environ.get("FST_MAX_POINT_SCALE", "1.25")
        )
        self.fst_probe_min_point_scale = float(
            os.environ.get("FST_PROBE_MIN_POINT_SCALE", "0.50")
        )
        self.fst_probe_max_point_scale = float(
            os.environ.get("FST_PROBE_MAX_POINT_SCALE", "2.00")
        )
        self.fst_diagnostic_gamma = float(
            os.environ.get("FST_DIAGNOSTIC_GAMMA", "0.20")
        )
        self.fst_lcb_z = float(os.environ.get("FST_LCB_Z", "1.0"))
        self.fst_gain_margin = float(os.environ.get("FST_GAIN_MARGIN", "0.001"))
        self.fst_f1_tolerance = float(
            os.environ.get("FST_F1_TOLERANCE", "1e-12")
        )
        self.fst_grid_size = int(os.environ.get("FST_GRID_SIZE", "65"))
        self.fst_ridge = float(os.environ.get("FST_RIDGE", "0.0001"))
        self.fst_temperature = float(os.environ.get("FST_TEMPERATURE", "0.5"))
        self.fst_pair_probe = self._env_bool(
            "FST_PAIR_PROBE",
            default=(self.fst_mode == "probe"),
        )
        self.fst_pair_probe_max_sources = int(
            os.environ.get("FST_PAIR_PROBE_MAX_SOURCES", "0")
        )
        self.fst_reuse_between_probes = self._env_bool(
            "FST_REUSE_BETWEEN_PROBES",
            default=True,
        )
        self._validate_fst_config()

        # The parent creates the audited v2.1 model. Upgrade it without changing
        # learned parameters, private optimizer semantics, or shared key names.
        if self.spectral_enabled:
            upgraded = upgrade_model_to_fst(self.task.model)
            self.task.load_custom_model(upgraded)
            spectral_parameters = [
                parameter
                for name, parameter in self.task.model.named_parameters()
                if name.startswith(self.SPECTRAL_PREFIX)
            ]
            self._spectral_optimizer = torch.optim.Adam(
                spectral_parameters,
                lr=self.spectral_lr,
                weight_decay=self.spectral_weight_decay,
            )
            self.shared_parameter_names = tuple(
                name
                for name, _ in self.task.model.named_parameters()
                if name.startswith(self.SHARED_PREFIX)
            )
            self.private_parameter_names = tuple(
                name
                for name, _ in self.task.model.named_parameters()
                if name not in self.shared_parameter_names
            )
            self._received_shared_state = self._shared_state()
            self._trained_shared_state = clone_state(self._received_shared_state)

        band_count = len(self.fst_bands)
        self._fst_round_number = 0
        self._fst_server_profiles: Dict[int, torch.Tensor] = {}
        self._fst_peer_profile = normalize_profile(torch.ones(band_count))
        self._fst_local_profile = normalize_profile(torch.ones(band_count))
        self._fst_route_weights: Dict[str, List[float]] = {}
        self._fst_pair_probe_rows: List[Dict[str, float]] = []
        self._fst_band_decisions: List[Dict[str, float]] = []
        self._fst_selected_mixing = torch.eye(
            self.readout_order - 1,
            dtype=torch.float32,
        )
        self._fst_last_accepted_mixing = self._fst_selected_mixing.clone()
        self._fst_accepted_band_count = 0
        self._fst_fallback = 1
        self._fst_decision_round = 0
        self._fst_base_loss = 0.0
        self._fst_selected_loss = 0.0
        self._fst_base_macro_f1 = 0.0
        self._fst_selected_macro_f1 = 0.0

    @staticmethod
    def _env_bool(name: str, *, default: bool) -> bool:
        raw = os.environ.get(name)
        if raw is None:
            return bool(default)
        value = str(raw).strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return True
        if value in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"{name} must be a boolean value")

    def _validate_fst_config(self) -> None:
        if self.fst_mode not in {"off", "probe", "on"}:
            raise ValueError("FST_MODE must be one of: off, probe, on")
        if self.fst_warmup_rounds < 0:
            raise ValueError("FST_WARMUP_ROUNDS must be non-negative")
        if self.fst_probe_every < 1:
            raise ValueError("FST_PROBE_EVERY must be positive")
        if not 0.0 <= self.fst_max_strength <= 1.0:
            raise ValueError("FST_MAX_STRENGTH must be in [0,1]")
        if not 0.0 <= self.fst_probe_strength <= 1.0:
            raise ValueError("FST_PROBE_STRENGTH must be in [0,1]")
        if self.fst_min_point_scale <= 0.0:
            raise ValueError("FST_MIN_POINT_SCALE must be positive")
        if self.fst_max_point_scale < self.fst_min_point_scale:
            raise ValueError("FST_MAX_POINT_SCALE must be >= FST_MIN_POINT_SCALE")
        if self.fst_probe_min_point_scale <= 0.0:
            raise ValueError("FST_PROBE_MIN_POINT_SCALE must be positive")
        if self.fst_probe_max_point_scale < self.fst_probe_min_point_scale:
            raise ValueError(
                "FST_PROBE_MAX_POINT_SCALE must be >= FST_PROBE_MIN_POINT_SCALE"
            )
        if self.fst_diagnostic_gamma < 0.0:
            raise ValueError("FST_DIAGNOSTIC_GAMMA must be non-negative")
        if self.fst_lcb_z < 0.0:
            raise ValueError("FST_LCB_Z must be non-negative")
        if self.fst_gain_margin < 0.0:
            raise ValueError("FST_GAIN_MARGIN must be non-negative")
        if self.fst_f1_tolerance < 0.0:
            raise ValueError("FST_F1_TOLERANCE must be non-negative")
        if self.fst_grid_size < 9:
            raise ValueError("FST_GRID_SIZE must be at least 9")
        if self.fst_ridge <= 0.0:
            raise ValueError("FST_RIDGE must be positive")
        if self.fst_temperature <= 0.0:
            raise ValueError("FST_TEMPERATURE must be positive")
        if self.fst_pair_probe_max_sources < 0:
            raise ValueError("FST_PAIR_PROBE_MAX_SOURCES must be non-negative")

    @staticmethod
    def _mapping_value(mapping, key):
        if not isinstance(mapping, dict):
            return None
        value = mapping.get(key)
        if value is None:
            value = mapping.get(str(key))
        return value

    def _load_server_state_and_cap(self) -> None:
        super()._load_server_state_and_cap()
        server_message = self.message_pool.get("server", {})
        self._fst_round_number = int(server_message.get("round", 0)) + 1

        if self.spectral_enabled:
            self.task.model.reset_spectral_order_mixing()

        profiles = server_message.get("fst_band_profiles_by_client", {})
        resolved_profiles: Dict[int, torch.Tensor] = {}
        if isinstance(profiles, dict):
            for raw_key, raw_value in profiles.items():
                try:
                    client_key = int(raw_key)
                    profile = normalize_profile(torch.as_tensor(raw_value))
                except (TypeError, ValueError, RuntimeError):
                    continue
                if profile.numel() == len(self.fst_bands):
                    resolved_profiles[client_key] = profile
        self._fst_server_profiles = resolved_profiles

        peer_mapping = server_message.get("fst_peer_profile_by_client", {})
        peer_value = self._mapping_value(peer_mapping, self.client_id)
        if peer_value is not None:
            try:
                peer = normalize_profile(torch.as_tensor(peer_value))
                if peer.numel() == len(self.fst_bands):
                    self._fst_peer_profile = peer
            except (TypeError, ValueError, RuntimeError):
                pass

        routes = server_message.get("fst_route_by_band_by_client", {})
        target_routes = self._mapping_value(routes, self.client_id)
        self._fst_route_weights = (
            dict(target_routes) if isinstance(target_routes, dict) else {}
        )

    def _fst_eval_max_batches(self) -> int:
        if self.gate_eval_source == "calibration":
            return int(self.calibration_max_batches)
        return int(self.spectral_val_max_batches)

    @torch.no_grad()
    def _fst_evaluate(
        self,
        loader,
        *,
        gate_override: Optional[float] = None,
    ) -> Dict[str, object]:
        if loader is None:
            return {
                "losses": torch.empty(0),
                "labels": torch.empty(0, dtype=torch.long),
                "predictions": torch.empty(0, dtype=torch.long),
                "loss": 0.0,
                "macro_f1": 0.0,
                "accuracy": 0.0,
                "graph_count": 0,
            }

        model = self.task.model
        previous_training = bool(model.training)
        previous_gate = float(model.spectral_gate())
        evaluation_gate = (
            float(self._selected_gamma)
            if gate_override is None
            else float(gate_override)
        )
        model.set_spectral_gate(evaluation_gate)
        model.eval()

        losses_all: List[torch.Tensor] = []
        labels_all: List[torch.Tensor] = []
        predictions_all: List[torch.Tensor] = []
        try:
            for batch in self._limited_batches(loader, self._fst_eval_max_batches()):
                batch = self._batch_to_device(batch)
                labels = batch.y.reshape(-1).long()
                _, logits = model(batch)
                losses = F.cross_entropy(logits, labels, reduction="none")
                predictions = torch.argmax(logits, dim=-1).reshape(-1)
                losses_all.append(losses.detach().cpu())
                labels_all.append(labels.detach().cpu())
                predictions_all.append(predictions.detach().cpu())
        finally:
            model.set_spectral_gate(previous_gate)
            model.train(previous_training)

        if not losses_all:
            return {
                "losses": torch.empty(0),
                "labels": torch.empty(0, dtype=torch.long),
                "predictions": torch.empty(0, dtype=torch.long),
                "loss": 0.0,
                "macro_f1": 0.0,
                "accuracy": 0.0,
                "graph_count": 0,
            }

        losses = torch.cat(losses_all)
        labels = torch.cat(labels_all)
        predictions = torch.cat(predictions_all)
        return {
            "losses": losses,
            "labels": labels,
            "predictions": predictions,
            "loss": float(losses.mean().item()),
            "macro_f1": float(self._macro_f1(labels, predictions)),
            "accuracy": float((labels == predictions).float().mean().item()),
            "graph_count": int(labels.numel()),
        }

    def _fst_should_decide(self) -> bool:
        if self.fst_mode == "off" or not self.spectral_enabled:
            return False
        if self._fst_round_number < self.fst_warmup_rounds:
            return False
        return self._fst_round_number % self.fst_probe_every == 0

    def _fst_operator_for_band(
        self,
        *,
        band_index: int,
        source_profile: torch.Tensor,
        strength: Optional[float] = None,
        min_point_scale: Optional[float] = None,
        max_point_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, float, float, float]:
        local_value = float(self._fst_local_profile[band_index].item())
        source_value = float(source_profile[band_index].item())
        scale = desired_band_scale(source_value, local_value)
        resolved_strength = (
            self.fst_max_strength if strength is None else float(strength)
        )
        resolved_min_scale = (
            self.fst_min_point_scale
            if min_point_scale is None
            else float(min_point_scale)
        )
        resolved_max_scale = (
            self.fst_max_point_scale
            if max_point_scale is None
            else float(max_point_scale)
        )
        operator = band_shaping_operator(
            self.readout_order,
            band=self.fst_bands[band_index],
            desired_scale_value=scale,
            strength=resolved_strength,
            grid_size=self.fst_grid_size,
            ridge=self.fst_ridge,
            min_point_scale=resolved_min_scale,
            max_point_scale=resolved_max_scale,
        )
        similarity = band_similarity(
            source_value,
            local_value,
            temperature=self.fst_temperature,
        )
        return operator, local_value, source_value, similarity

    def _fst_pairwise_probe(
        self,
        loader,
        base: Dict[str, object],
        global_base: Dict[str, object],
        *,
        evaluation_gamma: float,
    ) -> None:
        self._fst_pair_probe_rows = []
        if not self.fst_pair_probe or not self._fst_server_profiles:
            return

        source_ids = sorted(
            client_id
            for client_id in self._fst_server_profiles
            if int(client_id) != int(self.client_id)
        )
        if self.fst_pair_probe_max_sources > 0:
            source_ids = source_ids[: self.fst_pair_probe_max_sources]

        identity = torch.eye(self.readout_order - 1, dtype=torch.float32)
        self.task.model.reset_spectral_order_mixing()
        noop = self._fst_evaluate(
            loader,
            gate_override=evaluation_gamma,
        )
        noop_stats = paired_gain_statistics(
            base["losses"],
            noop["losses"],
            lcb_z=self.fst_lcb_z,
        )
        base_spectral_stats = paired_gain_statistics(
            global_base["losses"],
            base["losses"],
            lcb_z=self.fst_lcb_z,
        )

        for source_id in source_ids:
            source_profile = self._fst_server_profiles[source_id]
            for band_index, band in enumerate(self.fst_bands):
                operator, local_value, source_value, similarity = (
                    self._fst_operator_for_band(
                        band_index=band_index,
                        source_profile=source_profile,
                        strength=self.fst_probe_strength,
                        min_point_scale=self.fst_probe_min_point_scale,
                        max_point_scale=self.fst_probe_max_point_scale,
                    )
                )
                self.task.model.set_spectral_order_mixing(operator @ identity)
                candidate = self._fst_evaluate(
                    loader,
                    gate_override=evaluation_gamma,
                )
                if int(candidate["graph_count"]) <= 0:
                    continue
                incremental = paired_gain_statistics(
                    base["losses"],
                    candidate["losses"],
                    lcb_z=self.fst_lcb_z,
                )
                total = paired_gain_statistics(
                    global_base["losses"],
                    candidate["losses"],
                    lcb_z=self.fst_lcb_z,
                )
                self._fst_pair_probe_rows.append(
                    {
                        "round": float(self._fst_round_number),
                        "target": float(self.client_id),
                        "source": float(source_id),
                        "band_index": float(band_index),
                        "band": band.name,
                        "similarity": float(similarity),
                        "local_energy": float(local_value),
                        "source_energy": float(source_value),
                        "desired_scale": float(
                            desired_band_scale(source_value, local_value)
                        ),
                        "diagnostic_gamma": float(evaluation_gamma),
                        "selected_gamma": float(self._selected_gamma),
                        "probe_strength": float(self.fst_probe_strength),
                        "probe_min_point_scale": float(
                            self.fst_probe_min_point_scale
                        ),
                        "probe_max_point_scale": float(
                            self.fst_probe_max_point_scale
                        ),
                        "global_loss": float(global_base["loss"]),
                        "base_loss": float(base["loss"]),
                        "candidate_loss": float(candidate["loss"]),
                        "global_macro_f1": float(global_base["macro_f1"]),
                        "base_macro_f1": float(base["macro_f1"]),
                        "candidate_macro_f1": float(candidate["macro_f1"]),
                        "macro_f1_gain": float(
                            candidate["macro_f1"] - base["macro_f1"]
                        ),
                        "total_macro_f1_gain": float(
                            candidate["macro_f1"] - global_base["macro_f1"]
                        ),
                        "noop_mean_gain": float(noop_stats["mean_gain"]),
                        "noop_lcb_gain": float(noop_stats["lcb_gain"]),
                        "base_spectral_mean_gain": float(
                            base_spectral_stats["mean_gain"]
                        ),
                        "base_spectral_lcb_gain": float(
                            base_spectral_stats["lcb_gain"]
                        ),
                        "total_mean_gain": float(total["mean_gain"]),
                        "total_lcb_gain": float(total["lcb_gain"]),
                        **{
                            key: float(value)
                            for key, value in incremental.items()
                        },
                    }
                )
        self.task.model.reset_spectral_order_mixing()

    def _fst_routed_selection(
        self,
        loader,
        base: Dict[str, object],
        *,
        evaluation_gamma: float,
    ) -> None:
        current_mixing = torch.eye(self.readout_order - 1, dtype=torch.float32)
        current = base
        decisions: List[Dict[str, float]] = []

        for band_index, band in enumerate(self.fst_bands):
            operator, local_value, peer_value, similarity = self._fst_operator_for_band(
                band_index=band_index,
                source_profile=self._fst_peer_profile,
            )
            candidate_mixing = operator @ current_mixing
            self.task.model.set_spectral_order_mixing(candidate_mixing)
            candidate = self._fst_evaluate(
                loader,
                gate_override=evaluation_gamma,
            )
            if int(candidate["graph_count"]) <= 0:
                self.task.model.set_spectral_order_mixing(current_mixing)
                continue

            stats = paired_gain_statistics(
                current["losses"],
                candidate["losses"],
                lcb_z=self.fst_lcb_z,
            )
            f1_gain = float(candidate["macro_f1"] - current["macro_f1"])
            accepted = bool(
                stats["lcb_gain"] > self.fst_gain_margin
                and float(candidate["macro_f1"]) + self.fst_f1_tolerance
                >= float(current["macro_f1"])
            )
            decisions.append(
                {
                    "round": float(self._fst_round_number),
                    "target": float(self.client_id),
                    "band_index": float(band_index),
                    "band": band.name,
                    "similarity": float(similarity),
                    "local_energy": float(local_value),
                    "peer_energy": float(peer_value),
                    "desired_scale": float(
                        desired_band_scale(peer_value, local_value)
                    ),
                    "base_loss": float(current["loss"]),
                    "candidate_loss": float(candidate["loss"]),
                    "base_macro_f1": float(current["macro_f1"]),
                    "candidate_macro_f1": float(candidate["macro_f1"]),
                    "macro_f1_gain": f1_gain,
                    "accepted": float(accepted),
                    "applied": float(accepted and self.fst_mode == "on"),
                    **{key: float(value) for key, value in stats.items()},
                }
            )

            if accepted:
                current_mixing = candidate_mixing
                current = candidate
            else:
                self.task.model.set_spectral_order_mixing(current_mixing)

        self._fst_band_decisions = decisions
        self._fst_decision_round = int(self._fst_round_number)
        self._fst_accepted_band_count = int(
            sum(int(record["accepted"] > 0.5) for record in decisions)
        )
        self._fst_fallback = int(self._fst_accepted_band_count == 0)
        self._fst_base_loss = float(base["loss"])
        self._fst_selected_loss = float(current["loss"])
        self._fst_base_macro_f1 = float(base["macro_f1"])
        self._fst_selected_macro_f1 = float(current["macro_f1"])

        if self.fst_mode == "on" and self._fst_accepted_band_count > 0:
            self._fst_selected_mixing = current_mixing.detach().cpu().clone()
            self._fst_last_accepted_mixing = self._fst_selected_mixing.clone()
            self.task.model.set_spectral_order_mixing(self._fst_selected_mixing)
        else:
            self._fst_selected_mixing = torch.eye(
                self.readout_order - 1,
                dtype=torch.float32,
            )
            self.task.model.reset_spectral_order_mixing()

    def _run_fst_stage(self, gate_evaluation_loader) -> None:
        self._fst_pair_probe_rows = []
        self._fst_band_decisions = []
        self._fst_accepted_band_count = 0
        self._fst_fallback = 1
        self._fst_selected_mixing = torch.eye(
            self.readout_order - 1,
            dtype=torch.float32,
        )

        if self.fst_mode == "off" or not self.spectral_enabled:
            return

        raw_response = self.task.model.spectral_raw_response_matrix()
        self._fst_local_profile = raw_band_energy_profile(
            raw_response,
            bands=self.fst_bands,
            grid_size=self.fst_grid_size,
        )

        if self.fst_mode == "on" and self._selected_gamma <= 0.0:
            self.task.model.reset_spectral_order_mixing()
            return

        evaluation_gamma = float(self._selected_gamma)
        if evaluation_gamma <= 0.0 and self.fst_mode == "probe":
            evaluation_gamma = float(self.fst_diagnostic_gamma)
        if evaluation_gamma <= 0.0:
            self.task.model.reset_spectral_order_mixing()
            return

        if not self._fst_should_decide():
            if (
                self.fst_mode == "on"
                and self.fst_reuse_between_probes
                and self._fst_round_number >= self.fst_warmup_rounds
            ):
                self._fst_selected_mixing = self._fst_last_accepted_mixing.clone()
                self.task.model.set_spectral_order_mixing(self._fst_selected_mixing)
                self._fst_fallback = int(
                    torch.allclose(
                        self._fst_selected_mixing,
                        torch.eye(self.readout_order - 1),
                        rtol=0.0,
                        atol=1e-8,
                    )
                )
            return

        self.task.model.reset_spectral_order_mixing()
        global_base = self._fst_evaluate(
            gate_evaluation_loader,
            gate_override=0.0,
        )
        base = self._fst_evaluate(
            gate_evaluation_loader,
            gate_override=evaluation_gamma,
        )
        if int(base["graph_count"]) < 2:
            return
        self._fst_pairwise_probe(
            gate_evaluation_loader,
            base,
            global_base,
            evaluation_gamma=evaluation_gamma,
        )
        self._fst_routed_selection(
            gate_evaluation_loader,
            base,
            evaluation_gamma=evaluation_gamma,
        )

    def execute(self) -> None:
        """Copy the audited v2.1 protocol and append Stage D only."""

        self._load_server_state_and_cap()
        self._received_shared_state = self._shared_state()

        train_loader = self._train_loader()
        probe_loader = self._probe_loader(train_loader)
        if self.spectral_enabled:
            spectral_train_loader, gate_evaluation_loader = (
                self._spectral_protocol_loaders(train_loader, probe_loader)
            )
        else:
            spectral_train_loader = probe_loader
            gate_evaluation_loader = probe_loader
            self._spectral_eval_split = "disabled"
            self._spectral_train_graph_count = int(
                len(self._source_dataset(train_loader))
            )
            self._calibration_graph_count = 0
            self._calibration_split_digest = "disabled"

        self._probe_before = self._probe(probe_loader)

        if self.spectral_enabled:
            self._set_training_scope(spectral_only=False)
            self.task.model.set_spectral_gate(0.0)
            self.task.model.reset_spectral_order_mixing()

        self.task.train()
        self._probe_after = self._probe(probe_loader)

        self._trained_shared_state = self._shared_state()
        self._update_norm = relative_update_norm(
            self._trained_shared_state,
            self._received_shared_state,
        )
        self._signature = spectral_update_fingerprint(
            self._probe_before,
            self._probe_after,
            eps=self.sp_eps,
            mode=self.sp_signature_mode,
        )
        if int(self._signature.numel()) != self.sp_k:
            raise RuntimeError("Unexpected spectral fingerprint dimension")

        self._load_shared_state(self._received_shared_state)
        self._run_spectral_stage(
            spectral_train_loader,
            gate_evaluation_loader,
        )
        self._run_fst_stage(gate_evaluation_loader)

    def send_message(self) -> None:
        super().send_message()
        message = self.message_pool[f"client_{self.client_id}"]
        if self.fst_mode == "off":
            # Preserve the parent v2.1 payload and communication accounting.
            return
        message.update(
            {
                "fst_mode": self.fst_mode,
                "fst_round": int(self._fst_round_number),
                "fst_band_names": [band.name for band in self.fst_bands],
                "fst_band_profile": self._fst_local_profile.tolist(),
                "fst_pair_band_probe": list(self._fst_pair_probe_rows),
                "fst_band_decisions": list(self._fst_band_decisions),
                "fst_selected_order_mixing": self._fst_selected_mixing.tolist(),
                "fst_accepted_band_count": int(self._fst_accepted_band_count),
                "fst_fallback": int(self._fst_fallback),
                "fst_decision_round": int(self._fst_decision_round),
                "fst_base_loss": float(self._fst_base_loss),
                "fst_selected_loss": float(self._fst_selected_loss),
                "fst_base_macro_f1": float(self._fst_base_macro_f1),
                "fst_selected_macro_f1": float(self._fst_selected_macro_f1),
                "fst_max_strength": float(self.fst_max_strength),
                "fst_probe_strength": float(self.fst_probe_strength),
                "fst_diagnostic_gamma": float(self.fst_diagnostic_gamma),
                "fst_lcb_z": float(self.fst_lcb_z),
                "fst_gain_margin": float(self.fst_gain_margin),
            }
        )
        # Only the compact band profile is required by the deployed protocol.
        # Pairwise probes and decisions are audit payloads used in probe studies.
        message["num_upload_params"] = int(
            message.get("num_upload_params", 0) + len(self.fst_bands)
        )


__all__ = ["HyTGSPGINFSTClient"]
