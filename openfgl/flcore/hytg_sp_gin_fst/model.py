from __future__ import annotations

from typing import Optional

import torch

from openfgl.flcore.hytg_sp_gin.model import (
    GraphSpectralReadoutGIN,
    PrivateLowRankGraphSpectralReadout,
    ProbeGIN,
)


class PrivateLowRankGraphSpectralReadoutFST(
    PrivateLowRankGraphSpectralReadout
):
    """Original private readout plus a non-trainable Chebyshev-order mixer.

    The mixer is initialized to identity and is selected only by the client's
    independent calibration set. It never transfers hidden-channel vectors.
    """

    def __init__(
        self,
        hidden_dim: int,
        order_count: int = 5,
        rank: int = 2,
        max_residual_ratio: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(
            hidden_dim=hidden_dim,
            order_count=order_count,
            rank=rank,
            max_residual_ratio=max_residual_ratio,
            eps=eps,
        )
        self.register_buffer(
            "order_mixing",
            torch.eye(order_count - 1, dtype=torch.float32),
            persistent=True,
        )
        # Preserve the exact v2.1 computation graph while shaping is inactive.
        # A literal identity matrix multiplication is mathematically neutral,
        # but it can still alter floating-point kernels and gradients.
        self._order_mixing_active = False

    def raw_response_matrix(self) -> torch.Tensor:
        return torch.tanh(self.order_factors @ self.channel_factors)

    def response_matrix(self) -> torch.Tensor:
        raw = self.raw_response_matrix()
        if not self._order_mixing_active:
            return raw
        mixing = self.order_mixing.to(device=raw.device, dtype=raw.dtype)
        return mixing @ raw

    @torch.no_grad()
    def set_order_mixing(self, value: torch.Tensor) -> None:
        resolved = torch.as_tensor(
            value,
            device=self.order_mixing.device,
            dtype=self.order_mixing.dtype,
        )
        if resolved.shape != self.order_mixing.shape:
            raise ValueError(
                "order_mixing shape mismatch: "
                f"expected={tuple(self.order_mixing.shape)}, "
                f"received={tuple(resolved.shape)}"
            )
        if not torch.isfinite(resolved).all():
            raise ValueError("order_mixing contains non-finite values")
        self.order_mixing.copy_(resolved)
        identity = torch.eye(
            resolved.shape[0],
            device=resolved.device,
            dtype=resolved.dtype,
        )
        self._order_mixing_active = not bool(
            torch.equal(resolved, identity)
        )

    @torch.no_grad()
    def reset_order_mixing(self) -> None:
        self.order_mixing.copy_(
            torch.eye(
                self.order_mixing.shape[0],
                device=self.order_mixing.device,
                dtype=self.order_mixing.dtype,
            )
        )
        self._order_mixing_active = False


class GraphSpectralReadoutGINFST(GraphSpectralReadoutGIN):
    """HyTG-SP-GIN v2.1 model with identity-safe frequency shaping."""

    def __init__(
        self,
        input_dim: int,
        hid_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        spectral_order: int = 5,
        spectral_rank: int = 2,
        spectral_max_residual_ratio: float = 1.0,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hid_dim=hid_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            spectral_order=spectral_order,
            spectral_rank=spectral_rank,
            spectral_max_residual_ratio=spectral_max_residual_ratio,
        )

        original = self.spectral_readout
        replacement = PrivateLowRankGraphSpectralReadoutFST(
            hidden_dim=hid_dim,
            order_count=spectral_order,
            rank=spectral_rank,
            max_residual_ratio=spectral_max_residual_ratio,
            eps=float(getattr(original, "eps", 1e-12)),
        )
        reference = next(original.parameters())
        replacement = replacement.to(
            device=reference.device,
            dtype=reference.dtype,
        )
        incompatible = replacement.load_state_dict(
            original.state_dict(),
            strict=False,
        )
        unexpected = list(incompatible.unexpected_keys)
        missing = [
            key
            for key in incompatible.missing_keys
            if key != "order_mixing"
        ]
        if unexpected or missing:
            raise RuntimeError(
                "Could not upgrade spectral readout to FST: "
                f"missing={missing}, unexpected={unexpected}"
            )
        self.spectral_readout = replacement

    @torch.no_grad()
    def set_spectral_order_mixing(self, value: torch.Tensor) -> None:
        self.spectral_readout.set_order_mixing(value)

    @torch.no_grad()
    def reset_spectral_order_mixing(self) -> None:
        self.spectral_readout.reset_order_mixing()

    def spectral_raw_response_matrix(self) -> torch.Tensor:
        return (
            self.spectral_readout.raw_response_matrix()
            .detach()
            .float()
            .clone()
        )

    def spectral_order_mixing(self) -> torch.Tensor:
        return self.spectral_readout.order_mixing.detach().float().clone()


def upgrade_model_to_fst(model: GraphSpectralReadoutGIN) -> GraphSpectralReadoutGINFST:
    """Create an FST model with exactly the existing model's learned state."""

    if not isinstance(model, GraphSpectralReadoutGIN):
        raise TypeError("upgrade_model_to_fst expects GraphSpectralReadoutGIN")

    readout = model.spectral_readout
    reference = next(model.parameters())
    cuda_devices = []
    if reference.device.type == "cuda":
        cuda_devices = [
            int(
                reference.device.index
                if reference.device.index is not None
                else 0
            )
        ]
    # Constructing a second GIN normally consumes random numbers even though
    # its state is overwritten below. fork_rng keeps FST_MODE=off bitwise
    # aligned with the parent v2.1 training trajectory.
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        upgraded = GraphSpectralReadoutGINFST(
            input_dim=int(model.pre[0].in_features),
            hid_dim=int(model.hid_dim),
            output_dim=int(model.readout[0].out_features),
            num_layers=int(model.num_layers),
            dropout=float(model.dropout),
            spectral_order=int(readout.order_count),
            spectral_rank=int(readout.rank),
            spectral_max_residual_ratio=float(readout.max_residual_ratio),
        )
    upgraded = upgraded.to(device=reference.device, dtype=reference.dtype)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [key for key in incompatible.missing_keys if not key.endswith("order_mixing")]
    if unexpected or missing:
        raise RuntimeError(
            "FST model upgrade state mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )
    upgraded.reset_spectral_order_mixing()
    return upgraded


__all__ = [
    "GraphSpectralReadoutGINFST",
    "PrivateLowRankGraphSpectralReadoutFST",
    "ProbeGIN",
    "upgrade_model_to_fst",
]
