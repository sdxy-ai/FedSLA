from __future__ import annotations

from typing import Dict, Optional

import torch

from openfgl.flcore.fedsla.client import FedSLAClient


TensorState = Dict[str, torch.Tensor]


def clone_state(state: TensorState) -> TensorState:
    return {
        key: value.detach().clone()
        for key, value in state.items()
        if torch.is_tensor(value)
    }


class GCFLPlusChebClient(FedSLAClient):
    """GCFL+ client using the exact FedSLA Chebyshev backbone.

    The local optimizer, epoch schedule, shared-state definition and common
    initialization are the same as HyTG-Cheb. Only GCFL+'s clustering and
    aggregation protocol differs.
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
        self.common_init = bool(
            getattr(args, "hytg_common_init", True)
        )

        if self.common_init:
            self._reset_common_initialization()

        if not hasattr(self.task.model, "global_state_dict"):
            raise RuntimeError(
                "GCFL+-Cheb requires model.global_state_dict()"
            )
        if not hasattr(self.task.model, "load_global_state_dict"):
            raise RuntimeError(
                "GCFL+-Cheb requires model.load_global_state_dict()"
            )

        shared_state = self._shared_state()
        named_parameters = dict(self.task.model.named_parameters())
        self.shared_parameter_names = [
            key for key in shared_state if key in named_parameters
        ]

        if set(self.shared_parameter_names) != set(shared_state):
            missing = sorted(
                set(shared_state) - set(self.shared_parameter_names)
            )
            raise RuntimeError(
                "GCFL+-Cheb shared state contains non-parameter keys: "
                f"{missing}"
            )

        self.shared_parameters = {
            key: named_parameters[key]
            for key in self.shared_parameter_names
        }
        self._received_state = clone_state(shared_state)
        self._delta_state = {
            key: torch.zeros_like(value)
            for key, value in shared_state.items()
        }
        self._gradient_norm = 0.0

    def _reset_common_initialization(self) -> None:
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

        self._set_adapter_scale(0.0)

    def _shared_state(self) -> TensorState:
        return clone_state(self.task.model.global_state_dict())

    @staticmethod
    def _state_for_client(
        mapping,
        client_id: int,
    ) -> Optional[TensorState]:
        if not isinstance(mapping, dict):
            return None

        state = mapping.get(client_id)
        if state is None:
            state = mapping.get(str(client_id))
        return state

    def _load_cluster_state(self) -> None:
        server_msg = self.message_pool.get("server", {})

        if int(server_msg.get("round", 0)) <= 0:
            return

        mapping = server_msg.get("global_state_by_client") or {}
        state = self._state_for_client(mapping, self.client_id)

        if state:
            self.task.model.load_global_state_dict(state)

    def _compute_gradient_norm(self) -> float:
        parts = []

        for key in self.shared_parameter_names:
            parameter = self.shared_parameters[key]
            gradient = parameter.grad
            if gradient is None:
                parts.append(torch.zeros_like(parameter).reshape(-1))
            else:
                parts.append(gradient.detach().reshape(-1))

        if not parts:
            return 0.0

        flat = torch.cat(parts)
        return float(torch.linalg.vector_norm(flat).item())

    def execute(self) -> None:
        self._load_cluster_state()
        self._received_state = self._shared_state()

        # Reuse the exact FedSLA/HyTG local optimizer and epoch schedule.
        super().execute()

        trained_state = self._shared_state()
        self._delta_state = {
            key: (
                trained_state[key] - self._received_state[key]
            ).detach().clone()
            for key in self.shared_parameter_names
        }
        self._gradient_norm = self._compute_gradient_norm()

        # Match GCFL+: transmit base state and update separately. Restoring
        # shared tensors avoids double applying the local update. conv1 stays
        # local because global_state_dict() intentionally excludes it.
        self.task.model.load_global_state_dict(self._received_state)

    def send_message(self) -> None:
        shared_count = int(
            sum(value.numel() for value in self._received_state.values())
        )

        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": int(self.task.num_samples),
            "W": clone_state(self._received_state),
            "dW": clone_state(self._delta_state),
            "convGradsNorm": float(self._gradient_norm),
            "num_upload_params": int(2 * shared_count + 1),
            "backbone": "fedsla_cheb",
            "shared_parameter_count": shared_count,
        }
