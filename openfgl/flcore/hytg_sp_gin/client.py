from __future__ import annotations

from typing import Dict, Optional

import torch
from torch.optim import Adam

from openfgl.flcore.base import BaseClient
from openfgl.flcore.hytg_sp_gin.model import (
    ProbeGIN,
)
from openfgl.flcore.hytg_sp_gin.probe import (
    ProbeResult,
    compute_spectral_energy,
    spectral_update_fingerprint,
)
from openfgl.flcore.hytg_sp_gin.utils import (
    clone_state,
    relative_update_norm,
)


TensorState = Dict[str, torch.Tensor]


class HyTGSPGINClient(BaseClient):
    """GIN classifier with a parameter-free spectral update probe."""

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

        self.local_epochs = int(
            getattr(
                args,
                "global_epochs",
                getattr(
                    args,
                    "num_epochs",
                    5,
                ),
            )
        )
        self.learning_rate = float(
            getattr(
                args,
                "local_lr",
                getattr(
                    args,
                    "lr",
                    1e-3,
                ),
            )
        )
        self.weight_decay = float(
            getattr(
                args,
                "weight_decay",
                5e-4,
            )
        )

        self.sp_k = int(
            getattr(
                args,
                "sp_k",
                7,
            )
        )
        self.sp_eps = float(
            getattr(
                args,
                "sp_eps",
                1e-8,
            )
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
        self.common_init = bool(
            getattr(
                args,
                "hytg_common_init",
                True,
            )
        )

        if self.local_epochs <= 0:
            raise ValueError(
                "global_epochs must be positive"
            )

        model = self._build_common_model()
        self.task.load_custom_model(model)
        self.task.optim = Adam(
            self.task.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        self._received_state = (
            self._model_state()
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

    def _build_common_model(
        self,
    ) -> ProbeGIN:
        seed = int(
            getattr(
                self.args,
                "seed",
                0,
            )
        ) + 73191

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
            if self.common_init:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(
                        seed
                    )

            model = ProbeGIN(
                input_dim=int(
                    self.task.num_feats
                ),
                hid_dim=int(
                    self.args.hid_dim
                ),
                output_dim=int(
                    self.task.num_global_classes
                ),
                num_layers=int(
                    self.args.num_layers
                ),
                dropout=float(
                    self.args.dropout
                ),
            )

        return model

    def _model_state(
        self,
    ) -> TensorState:
        return clone_state(
            self.task.model.state_dict()
        )

    @staticmethod
    def _state_for_client(
        mapping,
        client_id: int,
    ) -> Optional[TensorState]:
        if not isinstance(
            mapping,
            dict,
        ):
            return None

        state = mapping.get(client_id)
        if state is None:
            state = mapping.get(
                str(client_id)
            )

        return state

    def _load_server_state(
        self,
    ) -> None:
        server_message = (
            self.message_pool.get(
                "server",
                {},
            )
        )

        if int(
            server_message.get(
                "round",
                0,
            )
        ) <= 0:
            return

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

        if state:
            self.task.model.load_state_dict(
                state,
                strict=True,
            )

    def _train_loader(
        self,
    ):
        processed = getattr(
            self.task,
            "processed_data",
            {},
        )
        loader = (
            processed.get(
                "train_dataloader"
            )
            if isinstance(
                processed,
                dict,
            )
            else None
        )

        if loader is None:
            split = getattr(
                self.task,
                "splitted_data",
                {},
            )
            loader = split.get(
                "train_dataloader"
            )

        if loader is None:
            raise RuntimeError(
                "Missing training dataloader"
            )

        return loader

    def _prepare_batch(
        self,
        batch,
    ):
        prepare = getattr(
            self.task,
            "_prepare_batch",
            None,
        )
        if callable(prepare):
            return prepare(batch)

        if hasattr(batch, "to"):
            return batch.to(
                self.device,
                non_blocking=True,
            )

        return batch

    def _probe(
        self,
        loader,
    ) -> ProbeResult:
        return compute_spectral_energy(
            model=self.task.model,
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

    def _train_local(
        self,
        loader,
    ) -> None:
        self.task.model.train()

        for _ in range(
            self.local_epochs
        ):
            for raw_batch in loader:
                batch = self._prepare_batch(
                    raw_batch
                )
                self.task.optim.zero_grad(
                    set_to_none=True
                )

                embedding, logits = (
                    self.task.model(batch)
                )
                mask = torch.ones_like(
                    batch.y,
                    dtype=torch.bool,
                )
                loss = self.task.loss_fn(
                    embedding,
                    logits,
                    batch.y,
                    mask,
                )
                loss.backward()

                step_preprocess = getattr(
                    self.task,
                    "step_preprocess",
                    None,
                )
                if callable(
                    step_preprocess
                ):
                    step_preprocess()

                self.task.optim.step()

    def execute(
        self,
    ) -> None:
        self._load_server_state()
        self._received_state = (
            self._model_state()
        )

        loader = self._train_loader()

        self._probe_before = (
            self._probe(loader)
        )
        self._train_local(loader)
        self._probe_after = (
            self._probe(loader)
        )

        current_state = (
            self._model_state()
        )
        self._update_norm = (
            relative_update_norm(
                current_state,
                self._received_state,
            )
        )
        self._signature = (
            spectral_update_fingerprint(
                self._probe_before,
                self._probe_after,
                eps=self.sp_eps,
                mode=(
                    self.sp_signature_mode
                ),
            )
        )

        if int(
            self._signature.numel()
        ) != self.sp_k:
            raise RuntimeError(
                "Unexpected spectral "
                "fingerprint dimension"
            )

    def send_message(
        self,
    ) -> None:
        if (
            self._probe_before is None
            or self._probe_after is None
        ):
            raise RuntimeError(
                "execute() must run before "
                "send_message()"
            )

        state = self._model_state()
        parameter_count = int(
            sum(
                value.numel()
                for value
                in state.values()
            )
        )

        self.message_pool[
            f"client_{self.client_id}"
        ] = {
            "num_samples": int(
                self.task.num_samples
            ),
            "global_state": state,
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
            "num_upload_params": int(
                parameter_count
                + self._signature.numel()
                + 4
            ),
        }
