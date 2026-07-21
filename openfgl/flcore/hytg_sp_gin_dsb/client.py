from __future__ import annotations

import os
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.probe import spectral_update_fingerprint
from openfgl.flcore.hytg_sp_gin.utils import clone_state, relative_update_norm
from openfgl.flcore.hytg_sp_gin_dsb.dsb_utils import (
    align_basis_to_target,
    align_factor_pair_to_reference,
    basis_cosine_similarity,
    canonicalize_factor_pair,
    interpolate_shared_basis,
    paired_gain_statistics,
    parse_float_candidates,
)
from openfgl.flcore.hytg_sp_gin_dsb.model import upgrade_model_to_dsb


TensorState = Dict[str, torch.Tensor]


class HyTGSPGINDSBClient(HyTGSPGINClient):
    """Decoupled Shared Spectral Basis client.

    Modes
    -----
    off:
        Exact parent-method branch.
    probe:
        Diagnose transferability of U, V, UV, and the server barycenter.
        Every temporary intervention is rolled back.
    on:
        Calibrate a conservative shrinkage coefficient that moves the local
        continuous order basis toward the aligned server basis while keeping
        the channel loading private.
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

        self.dsb_mode = str(
            os.environ.get("DSB_MODE", "off")
        ).strip().lower()
        self.dsb_warmup_rounds = int(
            os.environ.get("DSB_WARMUP_ROUNDS", "10")
        )
        self.dsb_probe_every = int(
            os.environ.get("DSB_PROBE_EVERY", "5")
        )
        self.dsb_diagnostic_gamma = float(
            os.environ.get("DSB_DIAGNOSTIC_GAMMA", "0.20")
        )
        self.dsb_blend_candidates = parse_float_candidates(
            os.environ.get(
                "DSB_BLEND_CANDIDATES",
                "0.25,0.5,0.75,1.0",
            )
        )
        self.dsb_lcb_z = float(
            os.environ.get("DSB_LCB_Z", "1.0")
        )
        self.dsb_gain_margin = float(
            os.environ.get("DSB_GAIN_MARGIN", "0.0001")
        )
        self.dsb_f1_tolerance = float(
            os.environ.get("DSB_F1_TOLERANCE", "1e-12")
        )
        self.dsb_pair_probe = self._env_bool(
            "DSB_PAIR_PROBE",
            default=(self.dsb_mode == "probe"),
        )
        self.dsb_pair_probe_max_sources = int(
            os.environ.get("DSB_PAIR_PROBE_MAX_SOURCES", "0")
        )
        self.dsb_upload_loading_probe = self._env_bool(
            "DSB_UPLOAD_CHANNEL_LOADING_PROBE",
            default=(self.dsb_mode == "probe"),
        )
        self._validate_dsb_config()

        # The exact off branch must not replace the model or optimizer.
        if self.dsb_mode != "off" and self.spectral_enabled:
            upgraded = upgrade_model_to_dsb(self.task.model)
            self.task.load_custom_model(upgraded)
            spectral_parameters = [
                parameter
                for name, parameter
                in self.task.model.named_parameters()
                if name.startswith(self.SPECTRAL_PREFIX)
            ]
            self._spectral_optimizer = torch.optim.Adam(
                spectral_parameters,
                lr=self.spectral_lr,
                weight_decay=self.spectral_weight_decay,
            )
            self.shared_parameter_names = tuple(
                name
                for name, _
                in self.task.model.named_parameters()
                if name.startswith(self.SHARED_PREFIX)
            )
            self.private_parameter_names = tuple(
                name
                for name, _
                in self.task.model.named_parameters()
                if name not in self.shared_parameter_names
            )
            self._received_shared_state = self._shared_state()
            self._trained_shared_state = clone_state(
                self._received_shared_state
            )

        self._dsb_round_number = 0
        self._dsb_global_basis: Optional[torch.Tensor] = None
        self._dsb_factor_bank: Dict[
            int, Tuple[torch.Tensor, Optional[torch.Tensor]]
        ] = {}
        self._dsb_probe_rows: List[Dict[str, object]] = []
        self._dsb_decision_rows: List[Dict[str, object]] = []
        self._dsb_selected_alpha = 0.0
        self._dsb_accepted = False
        self._dsb_fallback = True
        self._dsb_local_basis_before: Optional[torch.Tensor] = None
        self._dsb_local_loading_before: Optional[torch.Tensor] = None
        self._dsb_local_spectral_gain_vs_global = 0.0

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

    def _validate_dsb_config(self) -> None:
        if self.dsb_mode not in {"off", "probe", "on"}:
            raise ValueError("DSB_MODE must be off, probe, or on")
        if self.dsb_warmup_rounds < 0:
            raise ValueError("DSB_WARMUP_ROUNDS must be non-negative")
        if self.dsb_probe_every < 1:
            raise ValueError("DSB_PROBE_EVERY must be positive")
        if not 0.0 <= self.dsb_diagnostic_gamma <= 1.0:
            raise ValueError("DSB_DIAGNOSTIC_GAMMA must be in [0,1]")
        if self.dsb_lcb_z < 0.0:
            raise ValueError("DSB_LCB_Z must be non-negative")
        if self.dsb_gain_margin < 0.0:
            raise ValueError("DSB_GAIN_MARGIN must be non-negative")
        if self.dsb_f1_tolerance < 0.0:
            raise ValueError("DSB_F1_TOLERANCE must be non-negative")
        if self.dsb_pair_probe_max_sources < 0:
            raise ValueError(
                "DSB_PAIR_PROBE_MAX_SOURCES must be non-negative"
            )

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
        if self.dsb_mode == "off":
            return

        server_message = self.message_pool.get("server", {})
        self._dsb_round_number = int(
            server_message.get("round", 0)
        ) + 1

        global_value = server_message.get("dsb_global_order_basis")
        if global_value is not None:
            try:
                resolved = torch.as_tensor(
                    global_value,
                    dtype=torch.float32,
                )
                expected = (
                    self.readout_order - 1,
                    self.readout_rank,
                )
                if (
                    tuple(resolved.shape) == expected
                    and torch.isfinite(resolved).all()
                ):
                    self._dsb_global_basis = resolved
            except (TypeError, ValueError, RuntimeError):
                pass

        bank = server_message.get("dsb_factor_bank", {})
        resolved_bank: Dict[
            int, Tuple[torch.Tensor, Optional[torch.Tensor]]
        ] = {}
        if isinstance(bank, dict):
            for raw_key, raw_record in bank.items():
                if not isinstance(raw_record, dict):
                    continue
                try:
                    client_id = int(raw_key)
                    basis = torch.as_tensor(
                        raw_record.get("order_basis"),
                        dtype=torch.float32,
                    )
                    loading_raw = raw_record.get("channel_loading")
                    loading = (
                        None
                        if loading_raw is None
                        else torch.as_tensor(
                            loading_raw,
                            dtype=torch.float32,
                        )
                    )
                except (TypeError, ValueError, RuntimeError):
                    continue
                if tuple(basis.shape) != (
                    self.readout_order - 1,
                    self.readout_rank,
                ):
                    continue
                if not torch.isfinite(basis).all():
                    continue
                if loading is not None:
                    if tuple(loading.shape) != (
                        self.readout_rank,
                        int(self.args.hid_dim),
                    ):
                        loading = None
                    elif not torch.isfinite(loading).all():
                        loading = None
                resolved_bank[client_id] = (basis, loading)
        self._dsb_factor_bank = resolved_bank

    def _dsb_eval_max_batches(self) -> int:
        if self.gate_eval_source == "calibration":
            return int(self.calibration_max_batches)
        return int(self.spectral_val_max_batches)

    @torch.no_grad()
    def _dsb_evaluate(
        self,
        loader,
        *,
        gamma: float,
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
        model.set_spectral_gate(float(gamma))
        model.eval()

        losses_all: List[torch.Tensor] = []
        labels_all: List[torch.Tensor] = []
        predictions_all: List[torch.Tensor] = []
        try:
            for batch in self._limited_batches(
                loader,
                self._dsb_eval_max_batches(),
            ):
                batch = self._batch_to_device(batch)
                labels = batch.y.reshape(-1).long()
                _, logits = model(batch)
                losses = F.cross_entropy(
                    logits,
                    labels,
                    reduction="none",
                )
                predictions = torch.argmax(
                    logits,
                    dim=-1,
                ).reshape(-1)
                losses_all.append(losses.detach().cpu())
                labels_all.append(labels.detach().cpu())
                predictions_all.append(
                    predictions.detach().cpu()
                )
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
            "macro_f1": float(
                self._macro_f1(labels, predictions)
            ),
            "accuracy": float(
                (labels == predictions).float().mean().item()
            ),
            "graph_count": int(labels.numel()),
        }

    def _dsb_should_probe(self) -> bool:
        if self.dsb_mode == "off" or not self.spectral_enabled:
            return False
        if self._dsb_round_number < self.dsb_warmup_rounds:
            return False
        return (
            self._dsb_round_number
            % self.dsb_probe_every
            == 0
        )

    def _factor_state(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.task.model.spectral_order_basis(),
            self.task.model.spectral_channel_loading(),
        )

    @torch.no_grad()
    def _set_factor_state(
        self,
        order_basis: torch.Tensor,
        channel_loading: torch.Tensor,
    ) -> None:
        self.task.model.set_spectral_factor_pair(
            order_basis,
            channel_loading,
        )

    def _evaluate_candidate(
        self,
        loader,
        *,
        gamma: float,
        order_basis: torch.Tensor,
        channel_loading: torch.Tensor,
        original_basis: torch.Tensor,
        original_loading: torch.Tensor,
    ) -> Dict[str, object]:
        try:
            self._set_factor_state(
                order_basis,
                channel_loading,
            )
            return self._dsb_evaluate(
                loader,
                gamma=gamma,
            )
        finally:
            self._set_factor_state(
                original_basis,
                original_loading,
            )

    @staticmethod
    def _prefixed_stats(
        prefix: str,
        base_losses: torch.Tensor,
        candidate_losses: torch.Tensor,
        *,
        lcb_z: float,
    ) -> Dict[str, float]:
        values = paired_gain_statistics(
            base_losses,
            candidate_losses,
            lcb_z=lcb_z,
        )
        return {
            f"{prefix}_{key}": float(value)
            for key, value in values.items()
        }

    def _append_probe_row(
        self,
        *,
        candidate_type: str,
        source: int,
        gamma: float,
        global_base: Mapping[str, object],
        local_base: Mapping[str, object],
        candidate: Mapping[str, object],
        basis_similarity: float,
    ) -> None:
        incremental = self._prefixed_stats(
            "incremental",
            local_base["losses"],
            candidate["losses"],
            lcb_z=self.dsb_lcb_z,
        )
        total = self._prefixed_stats(
            "total",
            global_base["losses"],
            candidate["losses"],
            lcb_z=self.dsb_lcb_z,
        )
        row: Dict[str, object] = {
            "round": int(self._dsb_round_number),
            "target": int(self.client_id),
            "source": int(source),
            "candidate_type": candidate_type,
            "gamma": float(gamma),
            "basis_similarity": float(basis_similarity),
            "global_base_loss": float(global_base["loss"]),
            "local_base_loss": float(local_base["loss"]),
            "candidate_loss": float(candidate["loss"]),
            "global_base_macro_f1": float(
                global_base["macro_f1"]
            ),
            "local_base_macro_f1": float(
                local_base["macro_f1"]
            ),
            "candidate_macro_f1": float(
                candidate["macro_f1"]
            ),
            "local_spectral_gain_vs_global": float(
                global_base["loss"] - local_base["loss"]
            ),
            "candidate_macro_f1_gain_vs_local": float(
                candidate["macro_f1"]
                - local_base["macro_f1"]
            ),
            "candidate_macro_f1_gain_vs_global": float(
                candidate["macro_f1"]
                - global_base["macro_f1"]
            ),
        }
        row.update(incremental)
        row.update(total)
        self._dsb_probe_rows.append(row)

    def _run_pair_probe(
        self,
        loader,
        *,
        gamma: float,
        global_base: Mapping[str, object],
        local_base: Mapping[str, object],
        local_basis: torch.Tensor,
        local_loading: torch.Tensor,
    ) -> None:
        # Repeat evaluation without touching factors to quantify evaluator noise.
        repeat = self._dsb_evaluate(loader, gamma=gamma)
        self._append_probe_row(
            candidate_type="noop_repeat",
            source=int(self.client_id),
            gamma=gamma,
            global_base=global_base,
            local_base=local_base,
            candidate=repeat,
            basis_similarity=1.0,
        )

        local_u, local_v = canonicalize_factor_pair(
            local_basis,
            local_loading,
        )
        canonical_candidate = self._evaluate_candidate(
            loader,
            gamma=gamma,
            order_basis=local_u,
            channel_loading=local_v,
            original_basis=local_basis,
            original_loading=local_loading,
        )
        self._append_probe_row(
            candidate_type="canonical_local",
            source=int(self.client_id),
            gamma=gamma,
            global_base=global_base,
            local_base=local_base,
            candidate=canonical_candidate,
            basis_similarity=1.0,
        )

        if self._dsb_global_basis is not None:
            global_u, global_v = interpolate_shared_basis(
                local_basis,
                local_loading,
                self._dsb_global_basis,
                1.0,
            )
            global_candidate = self._evaluate_candidate(
                loader,
                gamma=gamma,
                order_basis=global_u,
                channel_loading=global_v,
                original_basis=local_basis,
                original_loading=local_loading,
            )
            self._append_probe_row(
                candidate_type="global_U_local_V",
                source=-1,
                gamma=gamma,
                global_base=global_base,
                local_base=local_base,
                candidate=global_candidate,
                basis_similarity=basis_cosine_similarity(
                    local_basis,
                    self._dsb_global_basis,
                ),
            )

        if not self.dsb_pair_probe:
            return

        source_ids = sorted(
            client_id
            for client_id in self._dsb_factor_bank
            if int(client_id) != int(self.client_id)
        )
        if self.dsb_pair_probe_max_sources > 0:
            source_ids = source_ids[
                : self.dsb_pair_probe_max_sources
            ]

        for source_id in source_ids:
            source_basis, source_loading = (
                self._dsb_factor_bank[source_id]
            )
            if source_loading is None:
                continue
            aligned_source_u, aligned_source_v = (
                align_factor_pair_to_reference(
                    source_basis,
                    source_loading,
                    local_u,
                )
            )
            similarity = basis_cosine_similarity(
                local_u,
                aligned_source_u,
            )

            candidates = (
                (
                    "source_U_local_V",
                    aligned_source_u,
                    local_v,
                ),
                (
                    "local_U_source_V",
                    local_u,
                    aligned_source_v,
                ),
                (
                    "source_U_source_V",
                    aligned_source_u,
                    aligned_source_v,
                ),
            )
            for candidate_type, candidate_u, candidate_v in candidates:
                result = self._evaluate_candidate(
                    loader,
                    gamma=gamma,
                    order_basis=candidate_u,
                    channel_loading=candidate_v,
                    original_basis=local_basis,
                    original_loading=local_loading,
                )
                self._append_probe_row(
                    candidate_type=candidate_type,
                    source=int(source_id),
                    gamma=gamma,
                    global_base=global_base,
                    local_base=local_base,
                    candidate=result,
                    basis_similarity=similarity,
                )

    def _run_shared_basis_selection(
        self,
        loader,
        *,
        gamma: float,
        local_base: Mapping[str, object],
        local_basis: torch.Tensor,
        local_loading: torch.Tensor,
    ) -> None:
        self._dsb_decision_rows = []
        self._dsb_selected_alpha = 0.0
        self._dsb_accepted = False
        self._dsb_fallback = True
        if self._dsb_global_basis is None:
            return

        accepted_candidates: List[
            Tuple[float, Dict[str, object], torch.Tensor, torch.Tensor]
        ] = []

        for alpha in self.dsb_blend_candidates:
            candidate_u, candidate_v = interpolate_shared_basis(
                local_basis,
                local_loading,
                self._dsb_global_basis,
                alpha,
            )
            candidate = self._evaluate_candidate(
                loader,
                gamma=gamma,
                order_basis=candidate_u,
                channel_loading=candidate_v,
                original_basis=local_basis,
                original_loading=local_loading,
            )
            stats = paired_gain_statistics(
                local_base["losses"],
                candidate["losses"],
                lcb_z=self.dsb_lcb_z,
            )
            accepted = bool(
                stats["lcb_gain"] > self.dsb_gain_margin
                and float(candidate["macro_f1"])
                + self.dsb_f1_tolerance
                >= float(local_base["macro_f1"])
            )
            row: Dict[str, object] = {
                "round": int(self._dsb_round_number),
                "target": int(self.client_id),
                "alpha": float(alpha),
                "basis_similarity": basis_cosine_similarity(
                    local_basis,
                    self._dsb_global_basis,
                ),
                "base_loss": float(local_base["loss"]),
                "candidate_loss": float(candidate["loss"]),
                "base_macro_f1": float(
                    local_base["macro_f1"]
                ),
                "candidate_macro_f1": float(
                    candidate["macro_f1"]
                ),
                "macro_f1_gain": float(
                    candidate["macro_f1"]
                    - local_base["macro_f1"]
                ),
                "accepted": int(accepted),
                **{
                    key: float(value)
                    for key, value in stats.items()
                },
            }
            self._dsb_decision_rows.append(row)
            if accepted:
                accepted_candidates.append(
                    (
                        float(alpha),
                        candidate,
                        candidate_u,
                        candidate_v,
                    )
                )

        if not accepted_candidates:
            return

        # Validation-first selection: Macro-F1, then paired NLL gain,
        # then the smallest alpha for a conservative tie break.
        def key(item):
            alpha, candidate, _, _ = item
            gain = float(
                local_base["loss"] - candidate["loss"]
            )
            return (
                float(candidate["macro_f1"]),
                gain,
                -float(alpha),
            )

        selected = max(accepted_candidates, key=key)
        alpha, _, selected_u, selected_v = selected
        self._set_factor_state(selected_u, selected_v)
        # Factor replacement changes parameter coordinates. Clear Adam moments
        # for the two private factors so stale momentum does not undo the
        # calibrated shrinkage in the next local spectral stage.
        if self._spectral_optimizer is not None:
            readout = self.task.model.spectral_readout
            for parameter in (
                readout.order_factors,
                readout.channel_factors,
            ):
                self._spectral_optimizer.state.pop(
                    parameter,
                    None,
                )
        self._dsb_selected_alpha = float(alpha)
        self._dsb_accepted = True
        self._dsb_fallback = False

        for row in self._dsb_decision_rows:
            row["selected"] = int(
                abs(float(row["alpha"]) - float(alpha)) < 1e-12
            )

    def _run_dsb_stage(self, gate_evaluation_loader) -> None:
        self._dsb_probe_rows = []
        self._dsb_decision_rows = []
        self._dsb_selected_alpha = 0.0
        self._dsb_accepted = False
        self._dsb_fallback = True

        if (
            self.dsb_mode == "off"
            or not self.spectral_enabled
            or not self._dsb_should_probe()
        ):
            return

        local_basis, local_loading = self._factor_state()
        self._dsb_local_basis_before = local_basis.clone()
        self._dsb_local_loading_before = local_loading.clone()

        gamma = float(self._selected_gamma)
        if self.dsb_mode == "probe" and gamma <= 0.0:
            gamma = min(
                float(self.gamma_max),
                float(self.dsb_diagnostic_gamma),
            )
        if gamma <= 0.0:
            return

        global_base = self._dsb_evaluate(
            gate_evaluation_loader,
            gamma=0.0,
        )
        local_base = self._dsb_evaluate(
            gate_evaluation_loader,
            gamma=gamma,
        )
        if (
            int(global_base["graph_count"]) < 2
            or int(local_base["graph_count"]) < 2
        ):
            return

        self._dsb_local_spectral_gain_vs_global = float(
            global_base["loss"] - local_base["loss"]
        )

        if self.dsb_mode == "probe":
            try:
                self._run_pair_probe(
                    gate_evaluation_loader,
                    gamma=gamma,
                    global_base=global_base,
                    local_base=local_base,
                    local_basis=local_basis,
                    local_loading=local_loading,
                )
            finally:
                self._set_factor_state(
                    local_basis,
                    local_loading,
                )
            return

        # Formal mode uses only the server barycenter and never receives V_j.
        if self._selected_gamma <= 0.0:
            return
        self._run_shared_basis_selection(
            gate_evaluation_loader,
            gamma=float(self._selected_gamma),
            local_base=local_base,
            local_basis=local_basis,
            local_loading=local_loading,
        )

    def execute(self) -> None:
        if self.dsb_mode == "off":
            super().execute()
            return

        self._load_server_state_and_cap()
        self._received_shared_state = self._shared_state()

        train_loader = self._train_loader()
        probe_loader = self._probe_loader(train_loader)
        if self.spectral_enabled:
            spectral_train_loader, gate_evaluation_loader = (
                self._spectral_protocol_loaders(
                    train_loader,
                    probe_loader,
                )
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
            raise RuntimeError(
                "Unexpected spectral fingerprint dimension"
            )

        self._load_shared_state(self._received_shared_state)
        self._run_spectral_stage(
            spectral_train_loader,
            gate_evaluation_loader,
        )
        self._run_dsb_stage(gate_evaluation_loader)

    def send_message(self) -> None:
        super().send_message()
        if self.dsb_mode == "off":
            return

        message = self.message_pool[
            f"client_{self.client_id}"
        ]
        if not self.spectral_enabled:
            message.update(
                {
                    "dsb_mode": self.dsb_mode,
                    "dsb_enabled": 0,
                }
            )
            return

        order_basis, channel_loading = self._factor_state()
        canonical_u, canonical_v = canonicalize_factor_pair(
            order_basis,
            channel_loading,
        )

        message.update(
            {
                "dsb_mode": self.dsb_mode,
                "dsb_enabled": 1,
                "dsb_round": int(self._dsb_round_number),
                "dsb_order_basis": canonical_u.tolist(),
                "dsb_probe_rows": list(self._dsb_probe_rows),
                "dsb_decision_rows": list(
                    self._dsb_decision_rows
                ),
                "dsb_selected_alpha": float(
                    self._dsb_selected_alpha
                ),
                "dsb_accepted": int(self._dsb_accepted),
                "dsb_fallback": int(self._dsb_fallback),
                "dsb_local_spectral_gain_vs_global": float(
                    self._dsb_local_spectral_gain_vs_global
                ),
                "dsb_basis_similarity_to_global": (
                    float(
                        basis_cosine_similarity(
                            canonical_u,
                            self._dsb_global_basis,
                        )
                    )
                    if self._dsb_global_basis is not None
                    else 0.0
                ),
            }
        )

        if (
            self.dsb_mode == "probe"
            and self.dsb_upload_loading_probe
        ):
            message["dsb_channel_loading_probe"] = (
                canonical_v.tolist()
            )
            message["dsb_diagnostic_upload_params"] = int(
                canonical_u.numel() + canonical_v.numel()
            )
        else:
            message["dsb_channel_loading_probe"] = None
            message["dsb_diagnostic_upload_params"] = 0

        # Deployed protocol uploads only U_i, not V_i.
        message["num_upload_params"] = int(
            message.get("num_upload_params", 0)
            + canonical_u.numel()
        )


__all__ = ["HyTGSPGINDSBClient"]
