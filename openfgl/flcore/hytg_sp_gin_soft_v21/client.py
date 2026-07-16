from __future__ import annotations
import json
from pathlib import Path

import copy
import hashlib
import os
from typing import (
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
)

import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from openfgl.flcore.base import BaseClient
from openfgl.flcore.hytg_sp_gin_soft_v21.model import (
    GraphSpectralReadoutGIN,
    ProbeGIN,
)
from openfgl.flcore.hytg_sp_gin_soft_v21.probe import (
    ProbeResult,
    compute_spectral_energy,
    spectral_update_fingerprint,
)
from openfgl.flcore.hytg_sp_gin_soft_v21.utils import (
    clone_state,
    relative_update_norm,
)


TensorState = Dict[str, torch.Tensor]


class HyTGSPGINClient(BaseClient):
    """HyTG-SP-GIN v2.1 client with an independent calibration gate.

    Stage A:
        Run the protocol-aligned base GIN on the complete official training
        split with spectral gate zero. Only ``graph_convs.*`` is uploaded;
        ``pre/post/readout`` remains private.

    Stage B:
        Restore the received global graph-convolution state, freeze the base
        model, and optimize only the private low-rank graph spectral readout on
        a deterministic ``spectral-train`` subset of the official train split.

    Stage C:
        Search discrete gamma candidates on a disjoint deterministic
        ``calibration`` subset taken from the official train split. The official
        validation split is not touched by v2.1 gate selection and remains
        available only to the outer trainer for communication-round selection.

    ``SPECTRAL_GATE_EVAL_SOURCE=official_val`` is retained solely as a v2.0
    compatibility/ablation mode. Rejected readout and optimizer updates are
    rolled back completely.
    """

    SHARED_PREFIX = "graph_convs."
    SPECTRAL_PREFIX = "spectral_readout."

    def __init__(
        self,
        args,
        client_id,
        data,
        data_dir,
        message_pool,
        device,
    ):
        try:
            super().__init__(
                args,
                client_id,
                data,
                data_dir,
                message_pool,
                device,
                personalized=True,
            )
        except TypeError:
            super().__init__(
                args,
                client_id,
                data,
                data_dir,
                message_pool,
                device,
            )
            self.personalized = True

        self.personalized = True

        self.sp_k = int(
            getattr(args, "sp_k", 7)
        )
        self.sp_eps = float(
            getattr(args, "sp_eps", 1e-8)
        )
        self.sp_feature_norm = str(
            getattr(
                args,
                "sp_feature_norm",
                "graph_fro",
            )
        ).strip().lower()
        self.sp_signature_mode = str(
            getattr(
                args,
                "sp_signature_mode",
                "log_delta",
            )
        ).strip().lower()
        self.sp_max_batches = int(
            getattr(
                args,
                "sp_max_batches",
                0,
            )
        )

        self.readout_order = int(
            os.environ.get(
                "SPECTRAL_READOUT_K",
                getattr(
                    args,
                    "spectral_readout_k",
                    5,
                ),
            )
        )
        self.readout_rank = int(
            os.environ.get(
                "SPECTRAL_READOUT_RANK",
                getattr(
                    args,
                    "spectral_readout_rank",
                    2,
                ),
            )
        )
        self.gamma_max = float(
            os.environ.get(
                "SPECTRAL_GAMMA_MAX",
                getattr(
                    args,
                    "spectral_gamma_max",
                    0.2,
                ),
            )
        )
        self.max_residual_ratio = float(
            os.environ.get(
                "SPECTRAL_MAX_RESIDUAL_RATIO",
                getattr(
                    args,
                    "spectral_max_residual_ratio",
                    1.0,
                ),
            )
        )
        self.spectral_epochs = int(
            os.environ.get(
                "SPECTRAL_EPOCHS",
                getattr(
                    args,
                    "spectral_epochs",
                    2,
                ),
            )
        )
        self.spectral_lr = float(
            os.environ.get(
                "SPECTRAL_LR",
                getattr(
                    args,
                    "spectral_lr",
                    0.005,
                ),
            )
        )
        self.spectral_weight_decay = float(
            os.environ.get(
                "SPECTRAL_WEIGHT_DECAY",
                getattr(
                    args,
                    "spectral_weight_decay",
                    1e-4,
                ),
            )
        )
        self.spectral_train_max_batches = int(
            os.environ.get(
                "SPECTRAL_TRAIN_MAX_BATCHES",
                getattr(
                    args,
                    "spectral_train_max_batches",
                    0,
                ),
            )
        )
        self.spectral_val_max_batches = int(
            os.environ.get(
                "SPECTRAL_VAL_MAX_BATCHES",
                getattr(
                    args,
                    "spectral_val_max_batches",
                    0,
                ),
            )
        )

        self.gate_eval_source = str(
            os.environ.get(
                "SPECTRAL_GATE_EVAL_SOURCE",
                getattr(
                    args,
                    "spectral_gate_eval_source",
                    "calibration",
                ),
            )
        ).strip().lower()
        self.calibration_ratio = float(
            os.environ.get(
                "SPECTRAL_CALIBRATION_RATIO",
                getattr(
                    args,
                    "spectral_calibration_ratio",
                    0.2,
                ),
            )
        )
        self.calibration_seed_offset = int(
            os.environ.get(
                "SPECTRAL_CALIBRATION_SEED_OFFSET",
                getattr(
                    args,
                    "spectral_calibration_seed_offset",
                    410003,
                ),
            )
        )
        self.calibration_min_graphs = int(
            os.environ.get(
                "SPECTRAL_CALIBRATION_MIN_GRAPHS",
                getattr(
                    args,
                    "spectral_calibration_min_graphs",
                    2,
                ),
            )
        )
        self.calibration_max_batches = int(
            os.environ.get(
                "SPECTRAL_CALIBRATION_MAX_BATCHES",
                getattr(
                    args,
                    "spectral_calibration_max_batches",
                    self.spectral_val_max_batches,
                ),
            )
        )

        self.f1_margin = float(
            os.environ.get(
                "SPECTRAL_F1_MARGIN",
                getattr(
                    args,
                    "spectral_f1_margin",
                    0.005,
                ),
            )
        )
        self.f1_tolerance = float(
            os.environ.get(
                "SPECTRAL_F1_TOLERANCE",
                getattr(
                    args,
                    "spectral_f1_tolerance",
                    1e-12,
                ),
            )
        )
        self.loss_margin = float(
            os.environ.get(
                "SPECTRAL_LOSS_MARGIN",
                getattr(
                    args,
                    "spectral_loss_margin",
                    0.001,
                ),
            )
        )
        self.gain_ema_mu = float(
            os.environ.get(
                "SPECTRAL_GAIN_EMA_MU",
                getattr(
                    args,
                    "spectral_gain_ema_mu",
                    0.8,
                ),
            )
        )
        self.f1_ema_margin = float(
            os.environ.get(
                "SPECTRAL_F1_EMA_MARGIN",
                getattr(
                    args,
                    "spectral_f1_ema_margin",
                    0.001,
                ),
            )
        )
        self.loss_ema_margin = float(
            os.environ.get(
                "SPECTRAL_LOSS_EMA_MARGIN",
                getattr(
                    args,
                    "spectral_loss_ema_margin",
                    0.0005,
                ),
            )
        )
        self.gamma_factors = self._parse_gamma_factors(
            os.environ.get(
                "SPECTRAL_GAMMA_CANDIDATES",
                str(
                    getattr(
                        args,
                        "spectral_gamma_candidates",
                        "0,0.25,0.5,1.0",
                    )
                ),
            )
        )


        # FedSLA v2.1 soft-gate controls.
        self.soft_tau_f1 = float(
            os.environ.get(
                "SPECTRAL_SOFT_TAU_F1",
                "0.005",
            )
        )
        self.soft_tau_loss = float(
            os.environ.get(
                "SPECTRAL_SOFT_TAU_LOSS",
                "0.01",
            )
        )
        self.soft_loss_weight = float(
            os.environ.get(
                "SPECTRAL_SOFT_LOSS_WEIGHT",
                "0.5",
            )
        )
        self.soft_ema_mu = float(
            os.environ.get(
                "SPECTRAL_SOFT_EMA_MU",
                "0.8",
            )
        )
        self.soft_max_step = float(
            os.environ.get(
                "SPECTRAL_SOFT_MAX_STEP",
                "0.03",
            )
        )
        self.soft_min_gamma = float(
            os.environ.get(
                "SPECTRAL_SOFT_MIN_GAMMA",
                "1e-8",
            )
        )
        self.anchor_lambda = float(
            os.environ.get(
                "SPECTRAL_ANCHOR_LAMBDA",
                "0.001",
            )
        )
        self.anchor_norm_lambda = float(
            os.environ.get(
                "SPECTRAL_ANCHOR_NORM_LAMBDA",
                "0.00001",
            )
        )

        self._soft_previous_gamma = 0.0
        self._soft_previous_gamma_input = 0.0
        self._soft_target_gamma = 0.0
        self._soft_ema_gamma = 0.0
        self._soft_score = 0.0
        self._soft_scale = 0.0
        self._soft_f1_component = 0.0
        self._soft_loss_component = 0.0
        self._soft_step_clipped = False
        self._anchor_penalty_mean = 0.0
        self._anchor_norm_penalty_mean = 0.0
        self._anchor_distance_before = 0.0
        self._anchor_distance_after = 0.0
        self._validate_config()

        # gamma_max=0 is a true identity branch with no private readout module.
        self.spectral_enabled = bool(
            self.gamma_max > 0.0
        )

        common_model_kwargs = {
            "input_dim": int(
                self.task.num_feats
            ),
            "hid_dim": int(
                self.args.hid_dim
            ),
            "output_dim": int(
                self.task.num_global_classes
            ),
            "num_layers": int(
                self.args.num_layers
            ),
            "dropout": float(
                self.args.dropout
            ),
        }

        if self.spectral_enabled:
            model = GraphSpectralReadoutGIN(
                **common_model_kwargs,
                spectral_order=(
                    self.readout_order
                ),
                spectral_rank=(
                    self.readout_rank
                ),
                spectral_max_residual_ratio=(
                    self.max_residual_ratio
                ),
            )
        else:
            model = ProbeGIN(
                **common_model_kwargs
            )

        self.task.load_custom_model(model)

        self._spectral_optimizer = None

        if self.spectral_enabled:
            spectral_parameters = [
                parameter
                for name, parameter
                in self.task.model.named_parameters()
                if name.startswith(
                    self.SPECTRAL_PREFIX
                )
            ]

            if not spectral_parameters:
                raise RuntimeError(
                    "Spectral-enabled model exposes no "
                    "low-rank graph readout parameters"
                )

            self._spectral_optimizer = torch.optim.Adam(
                spectral_parameters,
                lr=self.spectral_lr,
                weight_decay=(
                    self.spectral_weight_decay
                ),
            )

        self.shared_parameter_names = tuple(
            name
            for name, _ in self.task.model.named_parameters()
            if name.startswith(
                self.SHARED_PREFIX
            )
        )

        if not self.shared_parameter_names:
            raise RuntimeError(
                "HyTG-SP-GIN exposes no graph_convs "
                "shared parameters"
            )

        self.private_parameter_names = tuple(
            name
            for name, _ in self.task.model.named_parameters()
            if name not in self.shared_parameter_names
        )

        self._received_shared_state = (
            self._shared_state()
        )
        self._trained_shared_state = clone_state(
            self._received_shared_state
        )

        self._signature = torch.zeros(
            self.sp_k,
            dtype=torch.float32,
        )
        self._update_norm = 0.0
        self._probe_before: Optional[
            ProbeResult
        ] = None
        self._probe_after: Optional[
            ProbeResult
        ] = None

        self._probe_loader_cache = None
        self._spectral_train_loader_cache = None
        self._spectral_val_loader_cache = None
        self._spectral_calibration_loader_cache = None

        self._spectral_train_indices: List[int] = []
        self._calibration_indices: List[int] = []
        self._calibration_split_seed = (
            int(getattr(self.args, "seed", 0))
            + int(self.calibration_seed_offset)
            + int(self.client_id) * 1009
        )
        self._calibration_split_digest = ""
        self._spectral_train_graph_count = 0
        self._calibration_graph_count = 0
        self._spectral_train_label_hist: Dict[str, int] = {}
        self._calibration_label_hist: Dict[str, int] = {}

        self._gamma_cap = 0.0
        self._selected_gamma = 0.0
        self._spectral_distance = 0.0
        self._normalized_drift = 0.0
        self._gate_scale = 0.0

        self._spectral_accepted = False
        self._spectral_accept_reason = "disabled"
        self._spectral_train_loss_mean = 0.0
        self._spectral_train_batches = 0

        self._val_base_loss = 0.0
        self._val_best_loss = 0.0
        self._val_loss_relative_gain = 0.0
        self._val_base_macro_f1 = 0.0
        self._val_best_macro_f1 = 0.0
        self._val_macro_f1_gain = 0.0

        self._f1_gain_ema = 0.0
        self._loss_gain_ema = 0.0
        self._spectral_eval_split = "none"
        self._spectral_candidates: List[
            Dict[str, float]
        ] = []


    @staticmethod
    def _soft_scale_from_score(
        score: float,
    ) -> float:
        value = torch.tensor(
            float(score),
            dtype=torch.float64,
        )
        scale = (
            2.0
            * torch.sigmoid(value)
            - 1.0
        )
        return float(
            torch.clamp(
                scale,
                min=0.0,
                max=1.0,
            ).item()
        )

    @staticmethod
    def _state_distance(
        current: TensorState,
        reference: TensorState,
        eps: float = 1e-12,
    ) -> float:
        numerator = 0.0
        denominator = 0.0

        for name, value in current.items():
            if name not in reference:
                continue

            current_value = (
                value.detach().float()
            )
            reference_value = (
                reference[name]
                .detach()
                .to(
                    device=current_value.device,
                    dtype=current_value.dtype,
                )
            )
            numerator += float(
                torch.sum(
                    (
                        current_value
                        - reference_value
                    ).pow(2)
                ).item()
            )
            denominator += float(
                torch.sum(
                    reference_value.pow(2)
                ).item()
            )

        return float(
            numerator ** 0.5
            / (
                denominator ** 0.5
                + float(eps)
            )
        )

    @staticmethod
    def _parse_gamma_factors(
        raw_value: str,
    ) -> Tuple[float, ...]:
        values: List[float] = []

        for token in str(raw_value).split(","):
            token = token.strip()

            if not token:
                continue

            value = float(token)

            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    "Every gamma factor must be in [0,1]"
                )

            values.append(value)

        values.extend([0.0, 1.0])
        return tuple(sorted(set(values)))

    def _validate_config(self) -> None:
        if self.sp_k < 2:
            raise ValueError(
                "sp_k must be at least 2"
            )
        if self.sp_eps <= 0.0:
            raise ValueError(
                "sp_eps must be positive"
            )
        if self.sp_max_batches < 0:
            raise ValueError(
                "sp_max_batches must be non-negative"
            )
        if self.readout_order < 2:
            raise ValueError(
                "SPECTRAL_READOUT_K must be at least 2"
            )
        if self.readout_rank <= 0:
            raise ValueError(
                "SPECTRAL_READOUT_RANK must be positive"
            )
        if self.readout_rank > min(
            self.readout_order - 1,
            int(self.args.hid_dim),
        ):
            raise ValueError(
                "SPECTRAL_READOUT_RANK is too large"
            )
        if not 0.0 <= self.gamma_max <= 1.0:
            raise ValueError(
                "SPECTRAL_GAMMA_MAX must be in [0,1]"
            )
        if self.max_residual_ratio <= 0.0:
            raise ValueError(
                "SPECTRAL_MAX_RESIDUAL_RATIO must be positive"
            )
        if self.spectral_epochs < 0:
            raise ValueError(
                "SPECTRAL_EPOCHS must be non-negative"
            )
        if self.spectral_lr <= 0.0:
            raise ValueError(
                "SPECTRAL_LR must be positive"
            )
        if self.spectral_weight_decay < 0.0:
            raise ValueError(
                "SPECTRAL_WEIGHT_DECAY must be non-negative"
            )
        if self.spectral_train_max_batches < 0:
            raise ValueError(
                "SPECTRAL_TRAIN_MAX_BATCHES must be non-negative"
            )
        if self.spectral_val_max_batches < 0:
            raise ValueError(
                "SPECTRAL_VAL_MAX_BATCHES must be non-negative"
            )
        if self.gate_eval_source not in {
            "calibration",
            "official_val",
        }:
            raise ValueError(
                "SPECTRAL_GATE_EVAL_SOURCE must be "
                "'calibration' or 'official_val'"
            )
        if not 0.0 < self.calibration_ratio < 1.0:
            raise ValueError(
                "SPECTRAL_CALIBRATION_RATIO must be in (0,1)"
            )
        if self.calibration_min_graphs < 1:
            raise ValueError(
                "SPECTRAL_CALIBRATION_MIN_GRAPHS must be positive"
            )
        if self.calibration_max_batches < 0:
            raise ValueError(
                "SPECTRAL_CALIBRATION_MAX_BATCHES must be non-negative"
            )
        if self.f1_margin < 0.0:
            raise ValueError(
                "SPECTRAL_F1_MARGIN must be non-negative"
            )
        if self.f1_tolerance < 0.0:
            raise ValueError(
                "SPECTRAL_F1_TOLERANCE must be non-negative"
            )
        if self.loss_margin < 0.0:
            raise ValueError(
                "SPECTRAL_LOSS_MARGIN must be non-negative"
            )
        if not 0.0 <= self.gain_ema_mu < 1.0:
            raise ValueError(
                "SPECTRAL_GAIN_EMA_MU must be in [0,1)"
            )
        if self.f1_ema_margin < 0.0:
            raise ValueError(
                "SPECTRAL_F1_EMA_MARGIN must be non-negative"
            )
        if self.loss_ema_margin < 0.0:
            raise ValueError(
                "SPECTRAL_LOSS_EMA_MARGIN must be non-negative"
            )

        if self.soft_tau_f1 <= 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_TAU_F1 "
                "must be positive"
            )
        if self.soft_tau_loss <= 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_TAU_LOSS "
                "must be positive"
            )
        if self.soft_loss_weight < 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_LOSS_WEIGHT "
                "must be non-negative"
            )
        if not 0.0 <= self.soft_ema_mu < 1.0:
            raise ValueError(
                "SPECTRAL_SOFT_EMA_MU "
                "must be in [0,1)"
            )
        if self.soft_max_step <= 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_MAX_STEP "
                "must be positive"
            )
        if self.soft_min_gamma < 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_MIN_GAMMA "
                "must be non-negative"
            )
        if self.anchor_lambda < 0.0:
            raise ValueError(
                "SPECTRAL_ANCHOR_LAMBDA "
                "must be non-negative"
            )
        if self.anchor_norm_lambda < 0.0:
            raise ValueError(
                "SPECTRAL_ANCHOR_NORM_LAMBDA "
                "must be non-negative"
            )

    def _named_parameters(
        self,
    ) -> Dict[str, torch.nn.Parameter]:
        return dict(
            self.task.model.named_parameters()
        )

    def _shared_state(
        self,
    ) -> TensorState:
        parameters = self._named_parameters()
        return {
            name: parameters[name].detach().clone()
            for name in self.shared_parameter_names
        }

    def _load_shared_state(
        self,
        state: TensorState,
    ) -> None:
        if not state:
            return

        expected = set(
            self.shared_parameter_names
        )
        received = set(state)
        missing = sorted(expected - received)
        unexpected = sorted(received - expected)

        if missing or unexpected:
            raise RuntimeError(
                "Shared-state key mismatch. "
                f"missing={missing}; "
                f"unexpected={unexpected}"
            )

        parameters = self._named_parameters()

        with torch.no_grad():
            for name in self.shared_parameter_names:
                target = parameters[name]
                source = state[name].to(
                    device=target.device,
                    dtype=target.dtype,
                )

                if tuple(target.shape) != tuple(
                    source.shape
                ):
                    raise RuntimeError(
                        f"Shape mismatch for {name}: "
                        f"target={tuple(target.shape)}, "
                        f"source={tuple(source.shape)}"
                    )

                target.copy_(source)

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

    def _load_server_state_and_cap(
        self,
    ) -> None:
        server_message = self.message_pool.get(
            "server",
            {},
        )

        state = self._state_for_client(
            server_message.get(
                "global_state_by_client",
                {},
            ),
            self.client_id,
        )

        if state is None:
            state = server_message.get(
                "global_state",
                {},
            )

        if not state:
            raise RuntimeError(
                "Server did not provide a shared "
                "graph-convolution state"
            )

        self._load_shared_state(state)

        def value_for_client(
            name: str,
            default: float = 0.0,
        ) -> float:
            mapping = server_message.get(name, {})

            if not isinstance(mapping, dict):
                return float(default)

            value = mapping.get(self.client_id)

            if value is None:
                value = mapping.get(
                    str(self.client_id),
                    default,
                )

            return float(value)

        self._gamma_cap = float(
            min(
                self.gamma_max,
                max(
                    0.0,
                    value_for_client(
                        "spectral_gamma_cap_by_client",
                        0.0,
                    ),
                ),
            )
        )
        self._spectral_distance = value_for_client(
            "spectral_distance_by_client",
            0.0,
        )
        self._normalized_drift = value_for_client(
            "spectral_normalized_drift_by_client",
            0.0,
        )
        self._gate_scale = float(
            server_message.get(
                "spectral_gate_scale",
                0.0,
            )
        )

        self._selected_gamma = 0.0

        if self.spectral_enabled:
            self.task.model.set_spectral_gate(
                0.0
            )

    def _train_loader(self):
        processed = getattr(
            self.task,
            "processed_data",
            {},
        )
        loader = (
            processed.get("train_dataloader")
            if isinstance(processed, dict)
            else None
        )

        if loader is None:
            split = getattr(
                self.task,
                "splitted_data",
                {},
            )
            if isinstance(split, dict):
                loader = split.get(
                    "train_dataloader"
                )

        if loader is None:
            raise RuntimeError(
                "Missing training dataloader"
            )

        return loader

    def _val_loader(self):
        processed = getattr(
            self.task,
            "processed_data",
            {},
        )
        loader = (
            processed.get("val_dataloader")
            if isinstance(processed, dict)
            else None
        )

        if loader is None:
            split = getattr(
                self.task,
                "splitted_data",
                {},
            )
            if isinstance(split, dict):
                loader = split.get(
                    "val_dataloader"
                )

        return loader

    @staticmethod
    def _limited_batches(
        loader,
        max_batches: int,
    ) -> Iterable:
        for batch_index, batch in enumerate(loader):
            if (
                max_batches > 0
                and batch_index >= max_batches
            ):
                break
            yield batch

    def _batch_to_device(self, batch):
        if hasattr(batch, "to"):
            return batch.to(self.device)
        return batch

    def _deterministic_loader(
        self,
        source_loader,
        cache_name: str,
        seed_offset: int,
    ):
        cached = getattr(
            self,
            cache_name,
        )

        if cached is not None:
            return cached

        if isinstance(
            source_loader,
            (list, tuple),
        ):
            resolved = tuple(source_loader)
            setattr(
                self,
                cache_name,
                resolved,
            )
            return resolved

        dataset = getattr(
            source_loader,
            "dataset",
            None,
        )

        if dataset is None:
            raise RuntimeError(
                "Cannot build deterministic loader: "
                "source loader has no dataset"
            )

        generator = torch.Generator()
        generator.manual_seed(
            int(getattr(self.args, "seed", 0))
            + int(seed_offset)
            + int(self.client_id)
        )

        resolved = DataLoader(
            dataset,
            batch_size=int(
                self.args.batch_size
            ),
            shuffle=False,
            num_workers=0,
            drop_last=False,
            generator=generator,
        )
        setattr(
            self,
            cache_name,
            resolved,
        )
        return resolved

    def _probe_loader(
        self,
        train_loader,
    ):
        return self._deterministic_loader(
            source_loader=train_loader,
            cache_name="_probe_loader_cache",
            seed_offset=100003,
        )

    @staticmethod
    def _cpu_graph(graph):
        if hasattr(graph, "cpu"):
            return graph.cpu()
        return graph

    def _source_dataset(
        self,
        source_loader,
    ):
        dataset = getattr(
            source_loader,
            "dataset",
            None,
        )

        if dataset is not None:
            return dataset

        if isinstance(
            source_loader,
            (list, tuple),
        ):
            graphs = []

            for item in source_loader:
                if hasattr(
                    item,
                    "to_data_list",
                ):
                    graphs.extend(
                        self._cpu_graph(graph)
                        for graph
                        in item.to_data_list()
                    )
                elif isinstance(
                    item,
                    (list, tuple),
                ):
                    graphs.extend(
                        self._cpu_graph(graph)
                        for graph in item
                    )
                else:
                    graphs.append(
                        self._cpu_graph(item)
                    )

            if not graphs:
                raise RuntimeError(
                    "Cached training batches contain no graphs"
                )

            return graphs

        raise RuntimeError(
            "Cannot recover the graph dataset from "
            "the training dataloader"
        )

    @staticmethod
    def _dataset_label(
        dataset,
        index: int,
    ) -> int:
        graph = dataset[int(index)]

        if isinstance(graph, tuple):
            graph = graph[0]

        if not hasattr(graph, "y"):
            raise RuntimeError(
                f"Graph {index} has no label attribute"
            )

        label = torch.as_tensor(
            graph.y
        ).detach().cpu().reshape(-1)

        if label.numel() != 1:
            raise RuntimeError(
                f"Graph {index} has non-scalar label "
                f"shape={tuple(label.shape)}"
            )

        return int(label.item())

    @staticmethod
    def _histogram_from_labels(
        labels: List[int],
        indices: List[int],
    ) -> Dict[str, int]:
        histogram: Dict[str, int] = {}

        for index in indices:
            key = str(
                int(labels[int(index)])
            )
            histogram[key] = int(
                histogram.get(key, 0)
                + 1
            )

        return histogram

    def _build_calibration_loaders(
        self,
        train_loader,
    ):
        if (
            self._spectral_train_loader_cache
            is not None
            and self._spectral_calibration_loader_cache
            is not None
        ):
            return (
                self._spectral_train_loader_cache,
                self._spectral_calibration_loader_cache,
            )

        dataset = self._source_dataset(
            train_loader
        )
        graph_count = int(len(dataset))

        if graph_count < 2:
            raise RuntimeError(
                "v2.1 calibration requires at least "
                "two local training graphs"
            )

        labels = [
            self._dataset_label(
                dataset,
                index,
            )
            for index in range(graph_count)
        ]

        indices_by_class: Dict[
            int, List[int]
        ] = {}

        for index, label in enumerate(
            labels
        ):
            indices_by_class.setdefault(
                int(label),
                [],
            ).append(int(index))

        generator = torch.Generator()
        generator.manual_seed(
            int(self._calibration_split_seed)
        )

        train_by_class: Dict[
            int, List[int]
        ] = {}
        calibration_by_class: Dict[
            int, List[int]
        ] = {}

        for label in sorted(
            indices_by_class
        ):
            class_indices = (
                indices_by_class[label]
            )
            permutation = torch.randperm(
                len(class_indices),
                generator=generator,
            ).tolist()
            shuffled = [
                int(class_indices[position])
                for position in permutation
            ]

            if len(shuffled) <= 1:
                calibration_count = 0
            else:
                calibration_count = int(
                    round(
                        self.calibration_ratio
                        * len(shuffled)
                    )
                )
                calibration_count = max(
                    1,
                    calibration_count,
                )
                calibration_count = min(
                    len(shuffled) - 1,
                    calibration_count,
                )

            calibration_by_class[label] = (
                shuffled[:calibration_count]
            )
            train_by_class[label] = (
                shuffled[calibration_count:]
            )

        target_minimum = min(
            int(self.calibration_min_graphs),
            graph_count - 1,
        )

        while (
            sum(
                len(values)
                for values
                in calibration_by_class.values()
            )
            < target_minimum
        ):
            movable_labels = [
                label
                for label, values
                in train_by_class.items()
                if len(values) > 1
            ]

            if not movable_labels:
                movable_labels = [
                    label
                    for label, values
                    in train_by_class.items()
                    if len(values) > 0
                    and sum(
                        len(group)
                        for group
                        in train_by_class.values()
                    ) > 1
                ]

            if not movable_labels:
                break

            selected_label = max(
                movable_labels,
                key=lambda label: (
                    len(
                        train_by_class[label]
                    ),
                    -int(label),
                ),
            )
            calibration_by_class[
                selected_label
            ].append(
                train_by_class[
                    selected_label
                ].pop()
            )

        spectral_train_indices = sorted(
            int(index)
            for values
            in train_by_class.values()
            for index in values
        )
        calibration_indices = sorted(
            int(index)
            for values
            in calibration_by_class.values()
            for index in values
        )

        combined = (
            spectral_train_indices
            + calibration_indices
        )

        if len(combined) != graph_count:
            raise RuntimeError(
                "Calibration split does not cover "
                "the complete official train set"
            )
        if len(set(combined)) != graph_count:
            raise RuntimeError(
                "Calibration split contains duplicate "
                "or missing local graph indices"
            )
        if not spectral_train_indices:
            raise RuntimeError(
                "Spectral-train subset is empty"
            )
        if not calibration_indices:
            raise RuntimeError(
                "Calibration subset is empty"
            )

        self._spectral_train_indices = (
            spectral_train_indices
        )
        self._calibration_indices = (
            calibration_indices
        )
        self._spectral_train_graph_count = int(
            len(spectral_train_indices)
        )
        self._calibration_graph_count = int(
            len(calibration_indices)
        )
        self._spectral_train_label_hist = (
            self._histogram_from_labels(
                labels,
                spectral_train_indices,
            )
        )
        self._calibration_label_hist = (
            self._histogram_from_labels(
                labels,
                calibration_indices,
            )
        )

        digest_input = (
            f"seed={self._calibration_split_seed};"
            f"train={','.join(map(str, spectral_train_indices))};"
            f"calibration={','.join(map(str, calibration_indices))}"
        )
        self._calibration_split_digest = (
            hashlib.sha256(
                digest_input.encode(
                    "utf-8"
                )
            ).hexdigest()[:16]
        )

        train_subset = Subset(
            dataset,
            spectral_train_indices,
        )
        calibration_subset = Subset(
            dataset,
            calibration_indices,
        )

        train_generator = torch.Generator()
        train_generator.manual_seed(
            int(self._calibration_split_seed)
            + 1
        )
        calibration_generator = (
            torch.Generator()
        )
        calibration_generator.manual_seed(
            int(self._calibration_split_seed)
            + 2
        )

        self._spectral_train_loader_cache = (
            DataLoader(
                train_subset,
                batch_size=int(
                    self.args.batch_size
                ),
                shuffle=False,
                num_workers=0,
                drop_last=False,
                generator=train_generator,
            )
        )
        self._spectral_calibration_loader_cache = (
            DataLoader(
                calibration_subset,
                batch_size=int(
                    self.args.batch_size
                ),
                shuffle=False,
                num_workers=0,
                drop_last=False,
                generator=(
                    calibration_generator
                ),
            )
        )
        self._spectral_eval_split = (
            "train_calibration"
        )

        print(
            "[v2.1 calibration split] "
            f"client={self.client_id} "
            f"seed={self._calibration_split_seed} "
            f"spectral_train={self._spectral_train_graph_count} "
            f"calibration={self._calibration_graph_count} "
            f"digest={self._calibration_split_digest}"
        )

        return (
            self._spectral_train_loader_cache,
            self._spectral_calibration_loader_cache,
        )

    def _official_validation_protocol_loaders(
        self,
        train_loader,
        probe_loader,
    ):
        spectral_train_loader = (
            self._deterministic_loader(
                source_loader=train_loader,
                cache_name=(
                    "_spectral_train_loader_cache"
                ),
                seed_offset=200003,
            )
        )
        val_loader = self._val_loader()

        if val_loader is None:
            self._spectral_eval_split = (
                "train_probe_fallback"
            )
            gate_loader = probe_loader
        else:
            self._spectral_eval_split = (
                "official_validation"
            )
            gate_loader = (
                self._deterministic_loader(
                    source_loader=val_loader,
                    cache_name=(
                        "_spectral_val_loader_cache"
                    ),
                    seed_offset=300003,
                )
            )

        dataset = self._source_dataset(
            train_loader
        )
        graph_count = int(len(dataset))
        self._spectral_train_graph_count = (
            graph_count
        )
        self._calibration_graph_count = 0
        self._spectral_train_indices = list(
            range(graph_count)
        )
        self._calibration_indices = []
        self._calibration_split_digest = (
            "official-validation-ablation"
        )
        self._spectral_train_label_hist = {}
        self._calibration_label_hist = {}

        return (
            spectral_train_loader,
            gate_loader,
        )

    def _spectral_protocol_loaders(
        self,
        train_loader,
        probe_loader,
    ):
        if (
            self.gate_eval_source
            == "official_val"
        ):
            return (
                self
                ._official_validation_protocol_loaders(
                    train_loader,
                    probe_loader,
                )
            )

        return self._build_calibration_loaders(
            train_loader
        )


    def _set_training_scope(
        self,
        spectral_only: bool,
    ) -> None:
        for name, parameter in (
            self.task.model.named_parameters()
        ):
            is_spectral = name.startswith(
                self.SPECTRAL_PREFIX
            )
            parameter.requires_grad_(
                is_spectral
                if spectral_only
                else not is_spectral
            )

    def _restore_all_trainable(self) -> None:
        for _, parameter in (
            self.task.model.named_parameters()
        ):
            parameter.requires_grad_(True)

    def _rng_devices(self) -> Sequence[int]:
        if self.device.type != "cuda":
            return []
        return [
            int(
                self.device.index
                if self.device.index is not None
                else 0
            )
        ]

    def _probe(
        self,
        loader,
    ) -> ProbeResult:
        model = self.task.model
        previous_gate = 0.0

        if self.spectral_enabled:
            previous_gate = float(
                model.spectral_gate()
            )
            model.set_spectral_gate(0.0)

        try:
            with torch.random.fork_rng(
                devices=list(
                    self._rng_devices()
                ),
                enabled=True,
            ):
                return compute_spectral_energy(
                    model=model,
                    loader=loader,
                    device=self.device,
                    order_count=self.sp_k,
                    feature_norm=(
                        self.sp_feature_norm
                    ),
                    eps=self.sp_eps,
                    max_batches=(
                        self.sp_max_batches
                    ),
                    task=self.task,
                )
        finally:
            if self.spectral_enabled:
                model.set_spectral_gate(
                    previous_gate
                )

    def _spectral_parameter_state(
        self,
    ) -> TensorState:
        return {
            name: parameter.detach().clone()
            for name, parameter
            in self.task.model.named_parameters()
            if name.startswith(
                self.SPECTRAL_PREFIX
            )
        }

    def _load_spectral_parameter_state(
        self,
        state: TensorState,
    ) -> None:
        parameters = self._named_parameters()

        with torch.no_grad():
            for name, value in state.items():
                parameters[name].copy_(
                    value.to(
                        device=parameters[name].device,
                        dtype=parameters[name].dtype,
                    )
                )

    def _spectral_parameter_count(
        self,
    ) -> int:
        return int(
            sum(
                parameter.numel()
                for name, parameter
                in self.task.model.named_parameters()
                if name.startswith(
                    self.SPECTRAL_PREFIX
                )
            )
        )

    def _spectral_parameter_norm(
        self,
    ) -> float:
        if not self.spectral_enabled:
            return 0.0
        return float(
            self.task.model
            .spectral_parameter_norm()
        )

    def _spectral_response_norm(
        self,
    ) -> float:
        if not self.spectral_enabled:
            return 0.0
        return float(
            self.task.model
            .spectral_response_norm()
        )

    def _spectral_order_norms(
        self,
    ) -> List[float]:
        if not self.spectral_enabled:
            return []
        return [
            float(value)
            for value in (
                self.task.model
                .spectral_order_response_norms()
                .cpu()
                .tolist()
            )
        ]

    @staticmethod
    def _macro_f1(
        labels: torch.Tensor,
        predictions: torch.Tensor,
    ) -> float:
        labels = labels.detach().cpu().long().reshape(-1)
        predictions = (
            predictions.detach().cpu().long().reshape(-1)
        )

        if labels.numel() == 0:
            return 0.0

        classes = torch.unique(
            torch.cat(
                [labels, predictions],
                dim=0,
            )
        )
        values: List[float] = []

        for class_id in classes.tolist():
            truth = labels == int(class_id)
            guessed = predictions == int(class_id)

            true_positive = int(
                torch.logical_and(
                    truth,
                    guessed,
                ).sum().item()
            )
            false_positive = int(
                torch.logical_and(
                    torch.logical_not(truth),
                    guessed,
                ).sum().item()
            )
            false_negative = int(
                torch.logical_and(
                    truth,
                    torch.logical_not(guessed),
                ).sum().item()
            )
            denominator = (
                2 * true_positive
                + false_positive
                + false_negative
            )
            value = (
                0.0
                if denominator <= 0
                else (
                    2.0
                    * true_positive
                    / denominator
                )
            )
            values.append(float(value))

        return (
            float(sum(values) / len(values))
            if values
            else 0.0
        )

    def _evaluate_metrics(
        self,
        loader,
        gamma: float,
        max_batches: int,
    ) -> Dict[str, float]:
        if loader is None:
            return {
                "loss": 0.0,
                "macro_f1": 0.0,
                "accuracy": 0.0,
                "graph_count": 0.0,
            }

        model = self.task.model
        previous_training = bool(
            model.training
        )
        previous_gate = 0.0

        if self.spectral_enabled:
            previous_gate = float(
                model.spectral_gate()
            )
            model.set_spectral_gate(gamma)

        model.eval()

        weighted_loss = 0.0
        total_graphs = 0
        labels_all: List[torch.Tensor] = []
        predictions_all: List[torch.Tensor] = []

        try:
            with torch.no_grad():
                for batch in self._limited_batches(
                    loader,
                    max_batches,
                ):
                    batch = self._batch_to_device(
                        batch
                    )
                    labels = batch.y.reshape(-1)
                    embedding, logits = model(
                        batch
                    )
                    mask = torch.ones_like(
                        labels,
                        dtype=torch.bool,
                    )
                    loss = self.task.loss_fn(
                        embedding,
                        logits,
                        labels,
                        mask,
                    )
                    predictions = torch.argmax(
                        logits,
                        dim=-1,
                    ).reshape(-1)
                    graph_count = int(
                        labels.numel()
                    )
                    weighted_loss += (
                        float(loss.item())
                        * graph_count
                    )
                    total_graphs += graph_count
                    labels_all.append(
                        labels.detach().cpu()
                    )
                    predictions_all.append(
                        predictions.detach().cpu()
                    )
        finally:
            if self.spectral_enabled:
                model.set_spectral_gate(
                    previous_gate
                )
            model.train(previous_training)

        if total_graphs <= 0:
            return {
                "loss": 0.0,
                "macro_f1": 0.0,
                "accuracy": 0.0,
                "graph_count": 0.0,
            }

        labels_tensor = torch.cat(
            labels_all,
            dim=0,
        )
        predictions_tensor = torch.cat(
            predictions_all,
            dim=0,
        )

        return {
            "loss": float(
                weighted_loss / total_graphs
            ),
            "macro_f1": float(
                self._macro_f1(
                    labels_tensor,
                    predictions_tensor,
                )
            ),
            "accuracy": float(
                (
                    predictions_tensor
                    == labels_tensor
                ).float().mean().item()
            ),
            "graph_count": float(
                total_graphs
            ),
        }


    def _train_spectral_readout(
        self,
        train_loader,
        gamma_cap: float,
        anchor_state: Optional[
            TensorState
        ] = None,
    ) -> Tuple[float, int]:
        if (
            not self.spectral_enabled
            or gamma_cap <= 0.0
            or self.spectral_epochs <= 0
            or self._spectral_optimizer
            is None
        ):
            self._anchor_penalty_mean = 0.0
            self._anchor_norm_penalty_mean = 0.0
            return 0.0, 0

        model = self.task.model
        previous_training = bool(
            model.training
        )
        previous_gate = float(
            model.spectral_gate()
        )

        spectral_named = [
            (
                name,
                parameter,
            )
            for name, parameter
            in model.named_parameters()
            if name.startswith(
                self.SPECTRAL_PREFIX
            )
        ]

        if not spectral_named:
            raise RuntimeError(
                "No spectral parameters "
                "were found"
            )

        total_numel = float(
            sum(
                parameter.numel()
                for _, parameter
                in spectral_named
            )
        )

        self._set_training_scope(
            spectral_only=True
        )
        model.eval()
        model.set_spectral_gate(
            gamma_cap
        )

        loss_sum = 0.0
        anchor_sum = 0.0
        norm_sum = 0.0
        step_count = 0

        try:
            with torch.random.fork_rng(
                devices=list(
                    self._rng_devices()
                ),
                enabled=True,
            ):
                for _ in range(
                    self.spectral_epochs
                ):
                    for batch in self._limited_batches(
                        train_loader,
                        self.spectral_train_max_batches,
                    ):
                        batch = self._batch_to_device(
                            batch
                        )
                        labels = batch.y.reshape(
                            -1
                        )
                        self._spectral_optimizer.zero_grad(
                            set_to_none=True
                        )
                        embedding, logits = model(
                            batch
                        )
                        mask = torch.ones_like(
                            labels,
                            dtype=torch.bool,
                        )
                        task_loss = self.task.loss_fn(
                            embedding,
                            logits,
                            labels,
                            mask,
                        )

                        anchor_penalty = (
                            task_loss.new_zeros(())
                        )
                        norm_penalty = (
                            task_loss.new_zeros(())
                        )

                        for name, parameter in (
                            spectral_named
                        ):
                            norm_penalty = (
                                norm_penalty
                                + torch.sum(
                                    parameter.pow(2)
                                )
                            )

                            if (
                                anchor_state
                                is not None
                                and name
                                in anchor_state
                            ):
                                reference = (
                                    anchor_state[
                                        name
                                    ]
                                    .to(
                                        device=(
                                            parameter.device
                                        ),
                                        dtype=(
                                            parameter.dtype
                                        ),
                                    )
                                )
                                anchor_penalty = (
                                    anchor_penalty
                                    + torch.sum(
                                        (
                                            parameter
                                            - reference
                                        ).pow(2)
                                    )
                                )

                        anchor_penalty = (
                            anchor_penalty
                            / total_numel
                        )
                        norm_penalty = (
                            norm_penalty
                            / total_numel
                        )

                        objective = (
                            task_loss
                            + self.anchor_lambda
                            * anchor_penalty
                            + self.anchor_norm_lambda
                            * norm_penalty
                        )

                        if not torch.isfinite(
                            objective
                        ):
                            raise FloatingPointError(
                                "Non-finite spectral "
                                "objective"
                            )

                        objective.backward()
                        self._spectral_optimizer.step()

                        loss_sum += float(
                            task_loss.item()
                        )
                        anchor_sum += float(
                            anchor_penalty.item()
                        )
                        norm_sum += float(
                            norm_penalty.item()
                        )
                        step_count += 1
        finally:
            self._restore_all_trainable()
            model.set_spectral_gate(
                previous_gate
            )
            model.train(
                previous_training
            )

        self._anchor_penalty_mean = float(
            anchor_sum / step_count
            if step_count > 0
            else 0.0
        )
        self._anchor_norm_penalty_mean = float(
            norm_sum / step_count
            if step_count > 0
            else 0.0
        )

        return (
            loss_sum / step_count
            if step_count > 0
            else 0.0,
            step_count,
        )


    def _run_spectral_stage(
        self,
        spectral_train_loader,
        gate_evaluation_loader,
    ) -> None:
        self._selected_gamma = 0.0
        self._spectral_accepted = False
        self._spectral_accept_reason = (
            "disabled"
        )
        self._spectral_train_loss_mean = 0.0
        self._spectral_train_batches = 0
        self._val_base_loss = 0.0
        self._val_best_loss = 0.0
        self._val_loss_relative_gain = 0.0
        self._val_base_macro_f1 = 0.0
        self._val_best_macro_f1 = 0.0
        self._val_macro_f1_gain = 0.0
        self._spectral_candidates = []

        self._soft_target_gamma = 0.0
        self._soft_ema_gamma = 0.0
        self._soft_score = 0.0
        self._soft_scale = 0.0
        self._soft_f1_component = 0.0
        self._soft_loss_component = 0.0
        self._soft_step_clipped = False
        self._anchor_penalty_mean = 0.0
        self._anchor_norm_penalty_mean = 0.0
        self._anchor_distance_before = 0.0
        self._anchor_distance_after = 0.0

        if not self.spectral_enabled:
            self._soft_previous_gamma = 0.0
            return

        model = self.task.model
        gamma_cap = float(
            min(
                self.gamma_max,
                max(
                    0.0,
                    self._gamma_cap,
                ),
            )
        )
        model.set_spectral_gate(0.0)

        previous_gamma = float(
            min(
                gamma_cap,
                max(
                    0.0,
                    self._soft_previous_gamma,
                ),
            )
        )
        self._soft_previous_gamma_input = float(
            previous_gamma
        )

        if gamma_cap <= 0.0:
            self._spectral_accept_reason = (
                "zero_gamma_cap"
            )
            self._soft_previous_gamma = 0.0
            self._f1_gain_ema *= (
                self.gain_ema_mu
            )
            self._loss_gain_ema *= (
                self.gain_ema_mu
            )
            return

        parameter_snapshot = (
            self._spectral_parameter_state()
        )
        optimizer_snapshot = (
            copy.deepcopy(
                self._spectral_optimizer
                .state_dict()
            )
        )

        self._anchor_distance_before = (
            self._state_distance(
                parameter_snapshot,
                parameter_snapshot,
                eps=self.sp_eps,
            )
        )

        try:
            (
                self._spectral_train_loss_mean,
                self._spectral_train_batches,
            ) = self._train_spectral_readout(
                spectral_train_loader,
                gamma_cap,
                anchor_state=(
                    parameter_snapshot
                ),
            )

            trained_state = (
                self._spectral_parameter_state()
            )
            self._anchor_distance_after = (
                self._state_distance(
                    trained_state,
                    parameter_snapshot,
                    eps=self.sp_eps,
                )
            )

            gate_eval_max_batches = (
                self.calibration_max_batches
                if self.gate_eval_source
                == "calibration"
                else self.spectral_val_max_batches
            )

            base_metrics = (
                self._evaluate_metrics(
                    gate_evaluation_loader,
                    gamma=0.0,
                    max_batches=(
                        gate_eval_max_batches
                    ),
                )
            )
            full_metrics = (
                self._evaluate_metrics(
                    gate_evaluation_loader,
                    gamma=gamma_cap,
                    max_batches=(
                        gate_eval_max_batches
                    ),
                )
            )

            self._val_base_loss = float(
                base_metrics["loss"]
            )
            self._val_base_macro_f1 = float(
                base_metrics["macro_f1"]
            )

            full_loss_gain = float(
                (
                    self._val_base_loss
                    - float(
                        full_metrics["loss"]
                    )
                )
                / (
                    abs(
                        self._val_base_loss
                    )
                    + self.sp_eps
                )
            )
            full_f1_gain = float(
                float(
                    full_metrics[
                        "macro_f1"
                    ]
                )
                - self._val_base_macro_f1
            )

            self._soft_f1_component = float(
                full_f1_gain
                / self.soft_tau_f1
            )
            self._soft_loss_component = float(
                self.soft_loss_weight
                * full_loss_gain
                / self.soft_tau_loss
            )
            self._soft_score = float(
                self._soft_f1_component
                + self._soft_loss_component
            )
            self._soft_scale = (
                self._soft_scale_from_score(
                    self._soft_score
                )
            )
            self._soft_target_gamma = float(
                gamma_cap
                * self._soft_scale
            )
            self._soft_ema_gamma = float(
                self.soft_ema_mu
                * previous_gamma
                + (
                    1.0
                    - self.soft_ema_mu
                )
                * self._soft_target_gamma
            )

            lower = float(
                max(
                    0.0,
                    previous_gamma
                    - self.soft_max_step,
                )
            )
            upper = float(
                min(
                    gamma_cap,
                    previous_gamma
                    + self.soft_max_step,
                )
            )
            selected_gamma = float(
                min(
                    upper,
                    max(
                        lower,
                        self._soft_ema_gamma,
                    ),
                )
            )
            self._soft_step_clipped = bool(
                abs(
                    selected_gamma
                    - self._soft_ema_gamma
                )
                > 1e-15
            )

            if (
                selected_gamma
                < self.soft_min_gamma
            ):
                selected_gamma = 0.0

            selected_metrics = (
                base_metrics
                if selected_gamma <= 0.0
                else self._evaluate_metrics(
                    gate_evaluation_loader,
                    gamma=selected_gamma,
                    max_batches=(
                        gate_eval_max_batches
                    ),
                )
            )

            values_to_check = [
                self._soft_score,
                self._soft_scale,
                self._soft_target_gamma,
                self._soft_ema_gamma,
                selected_gamma,
                float(
                    selected_metrics[
                        "loss"
                    ]
                ),
                float(
                    selected_metrics[
                        "macro_f1"
                    ]
                ),
            ]

            if not all(
                torch.isfinite(
                    torch.tensor(
                        value,
                        dtype=torch.float64,
                    )
                ).item()
                for value in values_to_check
            ):
                raise FloatingPointError(
                    "Non-finite soft-gate "
                    "diagnostic"
                )

            self._selected_gamma = float(
                selected_gamma
            )
            self._soft_previous_gamma = float(
                selected_gamma
            )
            self._spectral_accepted = bool(
                selected_gamma
                > self.soft_min_gamma
            )

            if self._spectral_accepted:
                self._spectral_accept_reason = (
                    "soft_positive_score"
                    if self._soft_target_gamma
                    > 0.0
                    else "ema_memory"
                )
            else:
                self._spectral_accept_reason = (
                    "soft_zero"
                )

            self._val_best_loss = float(
                selected_metrics["loss"]
            )
            self._val_best_macro_f1 = float(
                selected_metrics[
                    "macro_f1"
                ]
            )
            self._val_loss_relative_gain = float(
                (
                    self._val_base_loss
                    - self._val_best_loss
                )
                / (
                    abs(
                        self._val_base_loss
                    )
                    + self.sp_eps
                )
            )
            self._val_macro_f1_gain = float(
                self._val_best_macro_f1
                - self._val_base_macro_f1
            )

            self._f1_gain_ema = float(
                self.gain_ema_mu
                * self._f1_gain_ema
                + (
                    1.0
                    - self.gain_ema_mu
                )
                * self._val_macro_f1_gain
            )
            self._loss_gain_ema = float(
                self.gain_ema_mu
                * self._loss_gain_ema
                + (
                    1.0
                    - self.gain_ema_mu
                )
                * self._val_loss_relative_gain
            )

            self._spectral_candidates = [
                {
                    "kind": "base",
                    "factor": 0.0,
                    "gamma": 0.0,
                    "loss": float(
                        base_metrics["loss"]
                    ),
                    "macro_f1": float(
                        base_metrics[
                            "macro_f1"
                        ]
                    ),
                    "accuracy": float(
                        base_metrics[
                            "accuracy"
                        ]
                    ),
                    "graph_count": float(
                        base_metrics[
                            "graph_count"
                        ]
                    ),
                },
                {
                    "kind": "full_cap_probe",
                    "factor": 1.0,
                    "gamma": float(
                        gamma_cap
                    ),
                    "loss": float(
                        full_metrics["loss"]
                    ),
                    "macro_f1": float(
                        full_metrics[
                            "macro_f1"
                        ]
                    ),
                    "accuracy": float(
                        full_metrics[
                            "accuracy"
                        ]
                    ),
                    "graph_count": float(
                        full_metrics[
                            "graph_count"
                        ]
                    ),
                },
                {
                    "kind": "soft_selected",
                    "factor": float(
                        selected_gamma
                        / (
                            gamma_cap
                            + self.sp_eps
                        )
                    ),
                    "gamma": float(
                        selected_gamma
                    ),
                    "loss": float(
                        selected_metrics[
                            "loss"
                        ]
                    ),
                    "macro_f1": float(
                        selected_metrics[
                            "macro_f1"
                        ]
                    ),
                    "accuracy": float(
                        selected_metrics[
                            "accuracy"
                        ]
                    ),
                    "graph_count": float(
                        selected_metrics[
                            "graph_count"
                        ]
                    ),
                },
            ]

            model.set_spectral_gate(
                self._selected_gamma
            )
        except Exception:
            self._load_spectral_parameter_state(
                parameter_snapshot
            )
            self._spectral_optimizer.load_state_dict(
                optimizer_snapshot
            )
            self._soft_previous_gamma = 0.0
            self._selected_gamma = 0.0
            self._spectral_accepted = False
            self._spectral_accept_reason = (
                "soft_nonfinite_rollback"
            )
            model.set_spectral_gate(0.0)
            raise

    def execute(self) -> None:
        self._load_server_state_and_cap()
        self._received_shared_state = (
            self._shared_state()
        )

        train_loader = self._train_loader()
        probe_loader = self._probe_loader(
            train_loader
        )
        if self.spectral_enabled:
            (
                spectral_train_loader,
                gate_evaluation_loader,
            ) = self._spectral_protocol_loaders(
                train_loader,
                probe_loader,
            )
        else:
            spectral_train_loader = probe_loader
            gate_evaluation_loader = probe_loader
            self._spectral_eval_split = "disabled"
            self._spectral_train_graph_count = int(
                len(
                    self._source_dataset(
                        train_loader
                    )
                )
            )
            self._calibration_graph_count = 0
            self._calibration_split_digest = "disabled"

        self._probe_before = self._probe(
            probe_loader
        )

        # Stage A: exact base-GIN optimization.
        if self.spectral_enabled:
            self._set_training_scope(
                spectral_only=False
            )
            self.task.model.set_spectral_gate(
                0.0
            )

        self.task.train()

        self._probe_after = self._probe(
            probe_loader
        )

        self._trained_shared_state = (
            self._shared_state()
        )
        
        self._update_norm = relative_update_norm(
            self._trained_shared_state,
            self._received_shared_state,
        )
        self._signature = (
            spectral_update_fingerprint(
                self._probe_before,
                self._probe_after,
                eps=self.sp_eps,
                mode=self.sp_signature_mode,
            )
        )

        if int(
            self._signature.numel()
        ) != self.sp_k:
            raise RuntimeError(
                "Unexpected spectral fingerprint "
                "dimension"
            )

        # Evaluate personalization on the received global shared backbone plus
        # the locally trained private input/head parameters.
        self._load_shared_state(
            self._received_shared_state
        )

        self._run_spectral_stage(
            spectral_train_loader,
            gate_evaluation_loader,
        )

    def send_message(self) -> None:
        if (
            self._probe_before is None
            or self._probe_after is None
        ):
            raise RuntimeError(
                "execute() must run before "
                "send_message()"
            )

        shared_parameter_count = int(
            sum(
                value.numel()
                for value in (
                    self._trained_shared_state.values()
                )
            )
        )
        private_parameter_count = int(
            sum(
                parameter.numel()
                for name, parameter
                in self.task.model.named_parameters()
                if name
                not in self.shared_parameter_names
            )
        )
        spectral_parameter_count = (
            self._spectral_parameter_count()
        )
        spectral_parameter_norm = (
            self._spectral_parameter_norm()
        )
        spectral_response_norm = (
            self._spectral_response_norm()
        )
        order_response_norms = (
            self._spectral_order_norms()
        )

        message = {
            "num_samples": int(
                self.task.num_samples
            ),
            "global_state": clone_state(
                self._trained_shared_state
            ),
            "shared_state": clone_state(
                self._trained_shared_state
            ),
            "shared_base_state": clone_state(
                self._received_shared_state
            ),
            "shared_parameter_names": list(
                self.shared_parameter_names
            ),
            "hytg_signature": (
                self._signature
                .detach()
                .float()
                .cpu()
            ),
            "hytg_signature_dim": int(
                self._signature.numel()
            ),
            "hytg_update_norm": float(
                self._update_norm
            ),
            "sp_entropy_before": float(
                self._probe_before.entropy
            ),
            "sp_entropy_after": float(
                self._probe_after.entropy
            ),
            "sp_graph_count": int(
                self._probe_after.graph_count
            ),
            "sp_k": int(self.sp_k),
            "backbone": "gin",
            "probe": (
                "parameter_free_chebyshev"
            ),
            "shared_scope": (
                "graph_convs_only"
            ),
            "personalization_scope": (
                "decoupled_private_graph_multiscale_"
                "lowrank_spectral_readout_v21_calibration"
                if self.spectral_enabled
                else "none_probe_gin_identity"
            ),
            "spectral_enabled": int(
                self.spectral_enabled
            ),
            "spectral_gamma_cap": float(
                self._gamma_cap
            ),
            "spectral_selected_gamma": float(
                self._selected_gamma
            ),
            "spectral_accepted": int(
                self._spectral_accepted
            ),
            "spectral_accept_reason": str(
                self._spectral_accept_reason
            ),
            "spectral_train_loss_mean": float(
                self._spectral_train_loss_mean
            ),
            "spectral_train_batches": int(
                self._spectral_train_batches
            ),
            "spectral_val_base_loss": float(
                self._val_base_loss
            ),
            "spectral_val_best_loss": float(
                self._val_best_loss
            ),
            "spectral_val_loss_relative_gain": float(
                self._val_loss_relative_gain
            ),
            "spectral_val_base_macro_f1": float(
                self._val_base_macro_f1
            ),
            "spectral_val_best_macro_f1": float(
                self._val_best_macro_f1
            ),
            "spectral_val_macro_f1_gain": float(
                self._val_macro_f1_gain
            ),
            "spectral_f1_gain_ema": float(
                self._f1_gain_ema
            ),
            "spectral_loss_gain_ema": float(
                self._loss_gain_ema
            ),
            "spectral_f1_margin": float(
                self.f1_margin
            ),
            "spectral_loss_margin": float(
                self.loss_margin
            ),
            "spectral_f1_ema_margin": float(
                self.f1_ema_margin
            ),
            "spectral_loss_ema_margin": float(
                self.loss_ema_margin
            ),
            "spectral_gate_eval_source": str(
                self.gate_eval_source
            ),
            "spectral_eval_split": str(
                self._spectral_eval_split
            ),
            "spectral_calibration_ratio": float(
                self.calibration_ratio
            ),
            "spectral_calibration_seed": int(
                self._calibration_split_seed
            ),
            "spectral_calibration_split_digest": str(
                self._calibration_split_digest
            ),
            "spectral_train_graph_count": int(
                self._spectral_train_graph_count
            ),
            "spectral_calibration_graph_count": int(
                self._calibration_graph_count
            ),
            "spectral_train_label_hist": dict(
                self._spectral_train_label_hist
            ),
            "spectral_calibration_label_hist": dict(
                self._calibration_label_hist
            ),
            "spectral_calibration_base_loss": float(
                self._val_base_loss
            ),
            "spectral_calibration_best_loss": float(
                self._val_best_loss
            ),
            "spectral_calibration_loss_relative_gain": float(
                self._val_loss_relative_gain
            ),
            "spectral_calibration_base_macro_f1": float(
                self._val_base_macro_f1
            ),
            "spectral_calibration_best_macro_f1": float(
                self._val_best_macro_f1
            ),
            "spectral_calibration_macro_f1_gain": float(
                self._val_macro_f1_gain
            ),
            "spectral_candidate_metrics": list(
                self._spectral_candidates
            ),
            "spectral_distance": float(
                self._spectral_distance
            ),
            "spectral_normalized_drift": float(
                self._normalized_drift
            ),
            "spectral_gate_scale": float(
                self._gate_scale
            ),
            "spectral_gamma_max": float(
                self.gamma_max
            ),
            "spectral_readout_order": int(
                self.readout_order
            ),
            "spectral_readout_rank": int(
                self.readout_rank
            ),
            "spectral_parameter_count": int(
                spectral_parameter_count
            ),
            "spectral_parameter_norm": float(
                spectral_parameter_norm
            ),
            "spectral_response_norm": float(
                spectral_response_norm
            ),
            "spectral_order_response_norms": list(
                order_response_norms
            ),
            # Compatibility and trainer-statistics aliases.
            "adapter_enabled": int(
                self.spectral_enabled
            ),
            "adapter_gate": float(
                self._selected_gamma
            ),
            "adapter_candidate_gate": float(
                self._gamma_cap
            ),
            "adapter_accepted": int(
                self._spectral_accepted
            ),
            "adapter_val_relative_gain": float(
                self._val_loss_relative_gain
            ),
            "adapter_parameter_count": int(
                spectral_parameter_count
            ),
            "adapter_parameter_norm": float(
                spectral_parameter_norm
            ),
            "adapter_params": int(
                spectral_parameter_count
            ),
            "num_adapter_params": int(
                spectral_parameter_count
            ),
            "private_adapter_params": int(
                spectral_parameter_count
            ),
            "local_private_params": int(
                spectral_parameter_count
            ),
            "num_shared_params": int(
                shared_parameter_count
            ),
            "num_private_params": int(
                private_parameter_count
            ),
            "num_upload_params": int(
                shared_parameter_count
                + self._signature.numel()
                + 34
            ),
        }


        audit_record = {
            "round": int(
                self.message_pool.get(
                    "round",
                    -1,
                )
            ),
            "client_id": int(
                self.client_id
            ),
            "gate_eval_source": str(
                self.gate_eval_source
            ),
            "gamma_cap": float(
                self._gamma_cap
            ),
            "previous_gamma": float(
                self._soft_previous_gamma_input
            ),
            "target_gamma": float(
                self._soft_target_gamma
            ),
            "ema_gamma": float(
                self._soft_ema_gamma
            ),
            "selected_gamma": float(
                self._selected_gamma
            ),
            "soft_score": float(
                self._soft_score
            ),
            "soft_scale": float(
                self._soft_scale
            ),
            "f1_component": float(
                self._soft_f1_component
            ),
            "loss_component": float(
                self._soft_loss_component
            ),
            "step_clipped": int(
                self._soft_step_clipped
            ),
            "anchor_lambda": float(
                self.anchor_lambda
            ),
            "anchor_norm_lambda": float(
                self.anchor_norm_lambda
            ),
            "anchor_penalty_mean": float(
                self._anchor_penalty_mean
            ),
            "anchor_norm_penalty_mean": float(
                self._anchor_norm_penalty_mean
            ),
            "anchor_distance_before": float(
                self._anchor_distance_before
            ),
            "anchor_distance_after": float(
                self._anchor_distance_after
            ),
            "selected_val_macro_f1_gain": float(
                self._val_macro_f1_gain
            ),
            "selected_val_loss_gain": float(
                self._val_loss_relative_gain
            ),
            "accepted": int(
                self._spectral_accepted
            ),
            "accept_reason": str(
                self._spectral_accept_reason
            ),
            "spectral_parameter_count": int(
                spectral_parameter_count
            ),
        }

        result_root = Path(
            getattr(
                self.args,
                "result_root",
                "./results",
            )
        )
        experiment_name = str(
            getattr(
                self.args,
                "exp_name",
                "hytg_sp_gin_soft_v21",
            )
        )
        seed = getattr(
            self.args,
            "seed",
            None,
        )

        if seed is not None:
            suffix = f"_seed_{seed}"

            if not experiment_name.endswith(
                suffix
            ):
                experiment_name = (
                    experiment_name
                    + suffix
                )

        audit_dir = (
            result_root
            / experiment_name
        )
        audit_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        audit_path = (
            audit_dir
            / "soft_gate_audit.jsonl"
        )

        with audit_path.open(
            "a",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(
                    audit_record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

        self.message_pool[
            f"client_{self.client_id}"
        ] = message
