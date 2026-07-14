from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from openfgl.flcore.fedsla.client import FedSLAClient
from openfgl.flcore.fedsla_hytg.utils import (
    clone_state,
    relative_update_norm,
    spectral_update_signature,
)


TensorState = Dict[str, torch.Tensor]


class FedSLAHyTGClient(FedSLAClient):
    """FedSLA-HyTG client with validation-utility personalization.

    The server provides two shared candidates:

    * ``global_state``: the all-client global model;
    * ``cluster_state_by_client[i]``: client i's pure cluster model.

    Before local training, the client evaluates convex combinations

        theta_i(gamma) = (1-gamma) theta_global
                         + gamma theta_cluster

    on its local validation set. The selected state is used as the start
    point for the normal local training budget. If no personalized candidate
    improves validation utility, gamma=0 safely falls back to the global model.
    """

    def __init__(
        self,
        args,
        client_id,
        data,
        data_dir,
        message_pool,
        device,
    ):
        super().__init__(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

        self.personalized = True
        self.hytg_signature_layer = str(
            getattr(
                args,
                "hytg_signature_layer",
                "conv2",
            )
        ).strip().lower()
        self.hytg_common_init = bool(
            getattr(
                args,
                "hytg_common_init",
                True,
            )
        )
        self.hytg_mode = str(
            getattr(
                args,
                "hytg_mode",
                "cluster_only",
            )
        ).strip().lower()

        self.hytg_utility_enabled = bool(
            getattr(
                args,
                "hytg_utility_enabled",
                True,
            )
        )
        self.hytg_utility_metric = str(
            getattr(
                args,
                "hytg_utility_metric",
                "macro_f1",
            )
        ).strip().lower()
        self.hytg_utility_candidates = (
            self._parse_utility_candidates(
                getattr(
                    args,
                    "hytg_utility_candidates",
                    "0,0.25,0.5,0.75,1",
                )
            )
        )
        self.hytg_utility_margin = float(
            getattr(
                args,
                "hytg_utility_margin",
                0.0,
            )
        )
        self.hytg_utility_loss_margin = float(
            getattr(
                args,
                "hytg_utility_loss_margin",
                1e-4,
            )
        )
        self.hytg_utility_score_tolerance = float(
            getattr(
                args,
                "hytg_utility_score_tolerance",
                1e-12,
            )
        )

        if self.hytg_utility_metric not in {
            "accuracy",
            "macro_f1",
        }:
            raise ValueError(
                "hytg_utility_metric must be "
                "'accuracy' or 'macro_f1'"
            )
        if self.hytg_utility_margin < 0.0:
            raise ValueError(
                "hytg_utility_margin must be non-negative"
            )
        if self.hytg_utility_loss_margin < 0.0:
            raise ValueError(
                "hytg_utility_loss_margin must be non-negative"
            )
        if self.hytg_utility_score_tolerance < 0.0:
            raise ValueError(
                "hytg_utility_score_tolerance must be non-negative"
            )

        if self.hytg_common_init:
            self._reset_common_initialization()

        self._hytg_received_state: TensorState = {}
        self._hytg_signature = torch.empty(
            0,
            dtype=torch.float32,
        )
        self._hytg_update_norm = 0.0

        self._hytg_utility_eligible = 0.0
        self._hytg_utility_gate = 0.0
        self._hytg_utility_raw_gate = 0.0
        self._hytg_utility_global_score = 0.0
        self._hytg_utility_cluster_score = 0.0
        self._hytg_utility_selected_score = 0.0
        self._hytg_utility_gain = 0.0
        self._hytg_utility_global_loss = 0.0
        self._hytg_utility_cluster_loss = 0.0
        self._hytg_utility_selected_loss = 0.0
        self._hytg_utility_loss_gain = 0.0
        self._hytg_utility_scores: Dict[str, float] = {}
        self._hytg_utility_losses: Dict[str, float] = {}

    @staticmethod
    def _parse_utility_candidates(
        value,
    ) -> List[float]:
        if isinstance(value, str):
            candidates = [
                float(item.strip())
                for item in value.split(",")
                if item.strip()
            ]
        elif isinstance(value, (list, tuple)):
            candidates = [
                float(item)
                for item in value
            ]
        else:
            raise ValueError(
                "Unsupported hytg_utility_candidates: "
                f"{value!r}"
            )

        if not candidates:
            candidates = [
                0.0,
                0.25,
                0.5,
                0.75,
                1.0,
            ]

        candidates.extend([0.0, 1.0])
        candidates = sorted(set(candidates))

        for gamma in candidates:
            if not 0.0 <= gamma <= 1.0:
                raise ValueError(
                    "HyTG utility candidate must be "
                    f"in [0,1], got {gamma}"
                )

        return candidates

    def _reset_common_initialization(
        self,
    ) -> None:
        seed = (
            int(
                getattr(
                    self.args,
                    "seed",
                    0,
                )
            )
            + 73191
        )
        cuda_devices = []

        if self.device.type == "cuda":
            cuda_devices = [
                int(
                    self.device.index
                    if self.device.index
                    is not None
                    else 0
                )
            ]

        with torch.random.fork_rng(
            devices=cuda_devices
        ):
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(
                    seed
                )

            for module in (
                self.task.model.modules()
            ):
                if module is self.task.model:
                    continue
                reset = getattr(
                    module,
                    "reset_parameters",
                    None,
                )
                if callable(reset):
                    reset()

        self._set_adapter_scale(
            0.0
            if self.safe_adapter
            else 1.0
        )

    def _shared_state(
        self,
    ) -> TensorState:
        if not hasattr(
            self.task.model,
            "global_state_dict",
        ):
            raise RuntimeError(
                "FedSLA-HyTG requires "
                "global_state_dict()"
            )

        return clone_state(
            self.task.model.global_state_dict()
        )

    def _execute_safe_adapter(
        self,
    ) -> None:
        """Preserve the total local epoch budget during Adapter warmup."""
        current_round = int(
            self.message_pool.get(
                "round",
                0,
            )
        )

        if (
            current_round
            < self.adapter_warmup_rounds
        ):
            train_loader = (
                self.task.processed_data[
                    "train_dataloader"
                ]
            )
            total_epochs = (
                self.global_epochs
                + self.adapter_epochs
            )

            if total_epochs > 0:
                self._train_epochs(
                    train_loader=train_loader,
                    epochs=total_epochs,
                    train_local=False,
                    adapter_scale=0.0,
                    include_adapter_reg=False,
                )

            self.selected_adapter_score = (
                None
            )
            self._set_adapter_scale(0.0)
            return

        super()._execute_safe_adapter()

    @staticmethod
    def _state_for_client(
        mapping,
        client_id: int,
    ) -> Optional[TensorState]:
        if not isinstance(mapping, dict):
            return None

        state = mapping.get(client_id)
        if state is None:
            state = mapping.get(
                str(client_id)
            )

        return state

    @staticmethod
    def _blend_shared_states(
        global_state: TensorState,
        cluster_state: TensorState,
        gamma: float,
    ) -> TensorState:
        gamma = float(
            min(
                max(gamma, 0.0),
                1.0,
            )
        )

        common = (
            set(global_state)
            & set(cluster_state)
        )
        if not common:
            raise RuntimeError(
                "Global and cluster candidates "
                "have no common state keys"
            )

        output: TensorState = {}

        for key in sorted(common):
            global_value = global_state[key]
            cluster_value = (
                cluster_state[key]
            )

            if not (
                torch.is_tensor(global_value)
                and torch.is_tensor(
                    cluster_value
                )
            ):
                continue
            if (
                tuple(global_value.shape)
                != tuple(
                    cluster_value.shape
                )
            ):
                raise RuntimeError(
                    "Candidate shape mismatch for "
                    f"{key}: "
                    f"{tuple(global_value.shape)} "
                    "vs "
                    f"{tuple(cluster_value.shape)}"
                )

            cluster_value = (
                cluster_value.to(
                    device=global_value.device,
                    dtype=global_value.dtype,
                )
            )

            if (
                torch.is_floating_point(
                    global_value
                )
                or torch.is_complex(
                    global_value
                )
            ):
                value = (
                    (1.0 - gamma)
                    * global_value
                    + gamma
                    * cluster_value
                )
            else:
                value = (
                    cluster_value
                    if gamma >= 0.5
                    else global_value
                )

            output[key] = (
                value.detach().clone()
            )

        return output

    def _validation_loader(self):
        processed = getattr(
            self.task,
            "processed_data",
            {},
        )
        loader = processed.get(
            "val_dataloader"
        )

        if loader is not None:
            return loader

        split_data = getattr(
            self.task,
            "splitted_data",
            {},
        )
        loader = split_data.get(
            "val_dataloader"
        )

        if loader is None:
            raise RuntimeError(
                "HyTG utility selection requires "
                "a validation dataloader"
            )

        return loader

    def _set_selected_server_state(
        self,
        server_msg: dict,
        state: TensorState,
    ) -> None:
        mapping = server_msg.get(
            "global_state_by_client"
        )

        if not isinstance(mapping, dict):
            mapping = {}
            server_msg[
                "global_state_by_client"
            ] = mapping

        mapping[self.client_id] = (
            clone_state(state)
        )

    def _reset_utility_diagnostics(
        self,
    ) -> None:
        self._hytg_utility_eligible = 0.0
        self._hytg_utility_gate = 0.0
        self._hytg_utility_raw_gate = 0.0
        self._hytg_utility_global_score = (
            0.0
        )
        self._hytg_utility_cluster_score = (
            0.0
        )
        self._hytg_utility_selected_score = (
            0.0
        )
        self._hytg_utility_gain = 0.0
        self._hytg_utility_global_loss = 0.0
        self._hytg_utility_cluster_loss = 0.0
        self._hytg_utility_selected_loss = 0.0
        self._hytg_utility_loss_gain = 0.0
        self._hytg_utility_scores = {}
        self._hytg_utility_losses = {}

    def _evaluate_loader_loss(
        self,
        loader,
    ) -> float:
        self.task.model.eval()

        total_loss = 0.0
        total_samples = 0
        prepare_batch = getattr(
            self.task,
            "_prepare_batch",
            None,
        )

        with torch.inference_mode():
            for batch in loader:
                if callable(prepare_batch):
                    batch = prepare_batch(batch)
                else:
                    batch = batch.to(
                        self.device,
                        non_blocking=True,
                    )

                embedding, logits = (
                    self.task.model.forward(batch)
                )
                full_mask = torch.ones_like(
                    batch.y,
                    dtype=torch.bool,
                )
                loss = self.task.loss_fn(
                    embedding,
                    logits,
                    batch.y,
                    full_mask,
                )

                sample_count = int(
                    batch.y.numel()
                )
                total_loss += (
                    float(loss.item())
                    * sample_count
                )
                total_samples += sample_count

        if total_samples <= 0:
            raise RuntimeError(
                "Empty validation loader in HyTG utility selection"
            )

        return float(
            total_loss / total_samples
        )

    def _select_utility_state(
        self,
    ) -> Optional[TensorState]:
        self._reset_utility_diagnostics()

        server_msg = self.message_pool.get(
            "server",
            {},
        )
        server_round = int(
            server_msg.get(
                "round",
                0,
            )
        )

        if server_round <= 0:
            return None

        global_state = server_msg.get(
            "global_state",
            {},
        )
        cluster_mapping = (
            server_msg.get(
                "cluster_state_by_client"
            )
            or server_msg.get(
                "global_state_by_client"
            )
            or {}
        )
        cluster_state = (
            self._state_for_client(
                cluster_mapping,
                self.client_id,
            )
        )

        if not global_state:
            return None
        if not cluster_state:
            cluster_state = global_state

        cluster_count = int(
            round(
                float(
                    server_msg.get(
                        "hytg_summary",
                        {},
                    ).get(
                        "hytg_cluster_count",
                        1.0,
                    )
                )
            )
        )

        # Before the first split, the cluster and global candidates are
        # equivalent. Use the global state directly and avoid redundant
        # validation passes.
        if (
            not self.hytg_utility_enabled
            or cluster_count <= 1
        ):
            selected = clone_state(
                global_state
            )
            self.task.model.load_global_state_dict(
                selected
            )
            self._set_selected_server_state(
                server_msg,
                selected,
            )
            return selected

        self._hytg_utility_eligible = 1.0
        val_loader = (
            self._validation_loader()
        )

        # Utility selection concerns only the shared candidate state.
        # Private Adapter effects are disabled during candidate scoring.
        self._set_adapter_scale(0.0)

        best_gamma = 0.0
        best_score = -math.inf
        best_loss = math.inf
        score_by_gamma: Dict[
            float,
            float,
        ] = {}
        loss_by_gamma: Dict[
            float,
            float,
        ] = {}
        state_by_gamma: Dict[
            float,
            TensorState,
        ] = {}

        for gamma in (
            self.hytg_utility_candidates
        ):
            candidate_state = (
                self._blend_shared_states(
                    global_state,
                    cluster_state,
                    gamma,
                )
            )
            self.task.model.load_global_state_dict(
                candidate_state
            )

            score = float(
                self._evaluate_loader_metric(
                    loader=val_loader,
                    metric=(
                        self.hytg_utility_metric
                    ),
                )
            )
            loss = float(
                self._evaluate_loader_loss(
                    val_loader
                )
            )
            gamma = float(gamma)

            score_by_gamma[gamma] = score
            loss_by_gamma[gamma] = loss
            state_by_gamma[gamma] = candidate_state

            score_improved = (
                score
                > best_score
                + self.hytg_utility_score_tolerance
            )
            score_tied = (
                abs(score - best_score)
                <= self.hytg_utility_score_tolerance
            )
            loss_improved = (
                loss
                < best_loss
                - self.hytg_utility_loss_margin
            )
            loss_tied = (
                abs(loss - best_loss)
                <= self.hytg_utility_loss_margin
            )

            if (
                score_improved
                or (
                    score_tied
                    and (
                        loss_improved
                        or (
                            loss_tied
                            and gamma < best_gamma
                        )
                    )
                )
            ):
                best_score = score
                best_loss = loss
                best_gamma = gamma

        global_score = float(
            score_by_gamma[0.0]
        )
        cluster_score = float(
            score_by_gamma[1.0]
        )
        global_loss = float(
            loss_by_gamma[0.0]
        )
        cluster_loss = float(
            loss_by_gamma[1.0]
        )
        raw_gamma = float(best_gamma)

        score_gain = float(
            best_score - global_score
        )
        loss_gain = float(
            global_loss - best_loss
        )

        should_fallback = False
        if best_gamma > 0.0:
            if (
                score_gain
                + self.hytg_utility_score_tolerance
                < self.hytg_utility_margin
            ):
                should_fallback = True
            elif (
                abs(score_gain)
                <= self.hytg_utility_score_tolerance
                and loss_gain
                < self.hytg_utility_loss_margin
            ):
                should_fallback = True

        if should_fallback:
            best_gamma = 0.0
            best_score = global_score
            best_loss = global_loss

        selected_state = (
            state_by_gamma[
                float(best_gamma)
            ]
        )

        self.task.model.load_global_state_dict(
            selected_state
        )
        self._set_selected_server_state(
            server_msg,
            selected_state,
        )

        self._hytg_utility_gate = float(
            best_gamma
        )
        self._hytg_utility_raw_gate = float(
            raw_gamma
        )
        self._hytg_utility_global_score = (
            global_score
        )
        self._hytg_utility_cluster_score = (
            cluster_score
        )
        self._hytg_utility_selected_score = (
            float(best_score)
        )
        self._hytg_utility_gain = float(
            best_score - global_score
        )
        self._hytg_utility_global_loss = float(
            global_loss
        )
        self._hytg_utility_cluster_loss = float(
            cluster_loss
        )
        self._hytg_utility_selected_loss = float(
            best_loss
        )
        self._hytg_utility_loss_gain = float(
            global_loss - best_loss
        )
        self._hytg_utility_scores = {
            f"{gamma:.6g}": float(score)
            for gamma, score
            in sorted(
                score_by_gamma.items()
            )
        }
        self._hytg_utility_losses = {
            f"{gamma:.6g}": float(loss)
            for gamma, loss
            in sorted(
                loss_by_gamma.items()
            )
        }

        return clone_state(
            selected_state
        )

    def execute(self) -> None:
        selected_state = (
            self._select_utility_state()
        )

        if selected_state is None:
            self._load_server_global_state_if_needed()

        self._hytg_received_state = (
            self._shared_state()
        )

        # The utility-selected state has been written into
        # server["global_state_by_client"][client_id], so the inherited
        # load is idempotent and will not overwrite the selected blend.
        super().execute()

        current_state = self._shared_state()
        self._hytg_update_norm = (
            relative_update_norm(
                current_state,
                self._hytg_received_state,
            )
        )
        self._hytg_signature = (
            spectral_update_signature(
                current_state,
                self._hytg_received_state,
                layer_token=(
                    self.hytg_signature_layer
                ),
            )
        )

    def send_message(self) -> None:
        super().send_message()

        message = self.message_pool[
            f"client_{self.client_id}"
        ]
        signature = (
            self._hytg_signature
            .detach()
            .float()
            .cpu()
        )

        current_round = int(
            self.message_pool.get(
                "round",
                0,
            )
        )
        raw_adapter_scale = float(
            message.get(
                "adapter_gate",
                0.0,
            )
        )
        effective_adapter_scale = (
            0.0
            if self.hytg_mode
            == "cluster_only"
            else raw_adapter_scale
        )
        adapter_eligible = float(
            self.hytg_mode
            == "cluster_adapter"
            and current_round
            >= self.adapter_warmup_rounds
        )

        message.update(
            {
                "hytg_signature": signature,
                "hytg_signature_dim": int(
                    signature.numel()
                ),
                "hytg_update_norm": float(
                    self._hytg_update_norm
                ),
                "hytg_mode": self.hytg_mode,
                "hytg_raw_adapter_scale": (
                    raw_adapter_scale
                ),
                "hytg_effective_adapter_scale": (
                    effective_adapter_scale
                ),
                "hytg_adapter_eligible": (
                    adapter_eligible
                ),
                "hytg_utility_enabled": bool(
                    self.hytg_utility_enabled
                ),
                "hytg_utility_metric": (
                    self.hytg_utility_metric
                ),
                "hytg_utility_eligible": float(
                    self._hytg_utility_eligible
                ),
                "hytg_utility_gate": float(
                    self._hytg_utility_gate
                ),
                "hytg_utility_raw_gate": float(
                    self._hytg_utility_raw_gate
                ),
                "hytg_utility_global_score": float(
                    self._hytg_utility_global_score
                ),
                "hytg_utility_cluster_score": float(
                    self._hytg_utility_cluster_score
                ),
                "hytg_utility_selected_score": float(
                    self._hytg_utility_selected_score
                ),
                "hytg_utility_gain": float(
                    self._hytg_utility_gain
                ),
                "hytg_utility_global_loss": float(
                    self._hytg_utility_global_loss
                ),
                "hytg_utility_cluster_loss": float(
                    self._hytg_utility_cluster_loss
                ),
                "hytg_utility_selected_loss": float(
                    self._hytg_utility_selected_loss
                ),
                "hytg_utility_loss_gain": float(
                    self._hytg_utility_loss_gain
                ),
                "hytg_utility_scores": dict(
                    self._hytg_utility_scores
                ),
                "hytg_utility_losses": dict(
                    self._hytg_utility_losses
                ),
            }
        )

        message["num_upload_params"] = int(
            message.get(
                "num_upload_params",
                0,
            )
            + signature.numel()
            + 11
        )