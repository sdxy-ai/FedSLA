from __future__ import annotations

from typing import Dict

import torch

from openfgl.flcore.fedsla.client import FedSLAClient
from openfgl.flcore.fedsla_hytg.utils import (
    clone_state,
    relative_update_norm,
    spectral_update_signature,
)


class FedSLAHyTGClient(FedSLAClient):
    """HyTG client with a cluster-shared Chebyshev state and private adapter."""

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
            getattr(args, "hytg_signature_layer", "conv2")
        ).strip().lower()
        self.hytg_common_init = bool(
            getattr(args, "hytg_common_init", True)
        )
        self.hytg_mode = str(
            getattr(args, "hytg_mode", "cluster_adapter")
        ).strip().lower()

        if self.hytg_common_init:
            self._reset_common_initialization()

        self._hytg_received_state: Dict[str, torch.Tensor] = {}
        self._hytg_signature = torch.empty(
            0,
            dtype=torch.float32,
        )
        self._hytg_update_norm = 0.0

    def _reset_common_initialization(self):
        seed = int(getattr(self.args, "seed", 0)) + 73191
        cuda_devices = []
        if self.device.type == "cuda":
            cuda_devices = [
                int(
                    self.device.index
                    if self.device.index is not None
                    else 0
                )
            ]

        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            for module in self.task.model.modules():
                if module is self.task.model:
                    continue
                reset = getattr(module, "reset_parameters", None)
                if callable(reset):
                    reset()

        self._set_adapter_scale(
            0.0 if self.safe_adapter else 1.0
        )

    def _shared_state(self) -> Dict[str, torch.Tensor]:
        if not hasattr(
            self.task.model,
            "global_state_dict",
        ):
            raise RuntimeError(
                "FedSLA-HyTG requires global_state_dict()"
            )
        return clone_state(
            self.task.model.global_state_dict()
        )

    def _execute_safe_adapter(self):
        """Preserve the local epoch budget during Adapter warmup.

        The parent FedSLA implementation skips the Adapter phase during
        warmup. HyTG-Full uses global_epochs=4 and adapter_epochs=1, so
        skipping that phase would train only four epochs while the
        cluster-only control trains five. During warmup, spend the full
        4+1 budget on the shared cluster backbone with Adapter scale 0.
        """
        current_round = int(
            self.message_pool.get("round", 0)
        )

        if current_round < self.adapter_warmup_rounds:
            train_loader = self.task.processed_data[
                "train_dataloader"
            ]
            warmup_total_epochs = (
                self.global_epochs + self.adapter_epochs
            )
            if warmup_total_epochs > 0:
                self._train_epochs(
                    train_loader=train_loader,
                    epochs=warmup_total_epochs,
                    train_local=False,
                    adapter_scale=0.0,
                    include_adapter_reg=False,
                )

            self.selected_adapter_score = None
            self._set_adapter_scale(0.0)
            return

        super()._execute_safe_adapter()

    def execute(self):
        # Load the client-specific cluster state before recording the
        # local update. The inherited execute() performs the same load
        # again, which is idempotent and leaves private A/B untouched.
        self._load_server_global_state_if_needed()
        self._hytg_received_state = self._shared_state()

        super().execute()

        current_state = self._shared_state()
        self._hytg_update_norm = relative_update_norm(
            current_state,
            self._hytg_received_state,
        )
        self._hytg_signature = spectral_update_signature(
            current_state,
            self._hytg_received_state,
            layer_token=self.hytg_signature_layer,
        )

    def send_message(self):
        super().send_message()
        message = self.message_pool[
            f"client_{self.client_id}"
        ]

        signature = self._hytg_signature.detach().float().cpu()
        current_round = int(
            self.message_pool.get("round", 0)
        )
        raw_adapter_scale = float(
            message.get("adapter_gate", 0.0)
        )
        effective_adapter_scale = (
            0.0
            if self.hytg_mode == "cluster_only"
            else raw_adapter_scale
        )
        adapter_eligible = float(
            self.hytg_mode == "cluster_adapter"
            and current_round >= self.adapter_warmup_rounds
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
            }
        )
        message["num_upload_params"] = int(
            message.get("num_upload_params", 0)
            + signature.numel()
            + 1
        )