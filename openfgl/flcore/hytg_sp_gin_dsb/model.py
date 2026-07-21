from __future__ import annotations

import torch

from openfgl.flcore.hytg_sp_gin.model import (
    GraphSpectralReadoutGIN,
    PrivateLowRankGraphSpectralReadout,
    ProbeGIN,
)


class PrivateLowRankGraphSpectralReadoutDSB(
    PrivateLowRankGraphSpectralReadout
):
    """Audited low-rank readout with safe factor inspection/replacement."""

    @torch.no_grad()
    def get_order_basis(self) -> torch.Tensor:
        return self.order_factors.detach().float().cpu().clone()

    @torch.no_grad()
    def get_channel_loading(self) -> torch.Tensor:
        return self.channel_factors.detach().float().cpu().clone()

    @torch.no_grad()
    def set_order_basis(self, value: torch.Tensor) -> None:
        resolved = torch.as_tensor(
            value,
            device=self.order_factors.device,
            dtype=self.order_factors.dtype,
        )
        if resolved.shape != self.order_factors.shape:
            raise ValueError(
                "order basis shape mismatch: "
                f"expected={tuple(self.order_factors.shape)}, "
                f"received={tuple(resolved.shape)}"
            )
        if not torch.isfinite(resolved).all():
            raise ValueError("order basis contains non-finite values")
        self.order_factors.copy_(resolved)

    @torch.no_grad()
    def set_channel_loading(self, value: torch.Tensor) -> None:
        resolved = torch.as_tensor(
            value,
            device=self.channel_factors.device,
            dtype=self.channel_factors.dtype,
        )
        if resolved.shape != self.channel_factors.shape:
            raise ValueError(
                "channel loading shape mismatch: "
                f"expected={tuple(self.channel_factors.shape)}, "
                f"received={tuple(resolved.shape)}"
            )
        if not torch.isfinite(resolved).all():
            raise ValueError("channel loading contains non-finite values")
        self.channel_factors.copy_(resolved)

    @torch.no_grad()
    def set_factor_pair(
        self,
        order_basis: torch.Tensor,
        channel_loading: torch.Tensor,
    ) -> None:
        self.set_order_basis(order_basis)
        self.set_channel_loading(channel_loading)


class GraphSpectralReadoutGINDSB(GraphSpectralReadoutGIN):
    """HyTG-SP-GIN with factor-level DSB accessors.

    The forward path is unchanged. DSB interventions are implemented by
    utility-calibrated factor replacement, so DSB_MODE=off remains an exact
    parent-method branch.
    """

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
        replacement = PrivateLowRankGraphSpectralReadoutDSB(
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
            strict=True,
        )
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Could not upgrade spectral readout: "
                f"missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        self.spectral_readout = replacement

    def spectral_order_basis(self) -> torch.Tensor:
        return self.spectral_readout.get_order_basis()

    def spectral_channel_loading(self) -> torch.Tensor:
        return self.spectral_readout.get_channel_loading()

    @torch.no_grad()
    def set_spectral_factor_pair(
        self,
        order_basis: torch.Tensor,
        channel_loading: torch.Tensor,
    ) -> None:
        self.spectral_readout.set_factor_pair(
            order_basis,
            channel_loading,
        )


def upgrade_model_to_dsb(
    model: GraphSpectralReadoutGIN,
) -> GraphSpectralReadoutGINDSB:
    if not isinstance(model, GraphSpectralReadoutGIN):
        raise TypeError(
            "upgrade_model_to_dsb expects GraphSpectralReadoutGIN"
        )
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
    # Constructing a second GIN consumes RNG. fork_rng prevents the upgrade
    # from changing the parent training trajectory.
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        upgraded = GraphSpectralReadoutGINDSB(
            input_dim=int(model.pre[0].in_features),
            hid_dim=int(model.hid_dim),
            output_dim=int(model.readout[0].out_features),
            num_layers=int(model.num_layers),
            dropout=float(model.dropout),
            spectral_order=int(readout.order_count),
            spectral_rank=int(readout.rank),
            spectral_max_residual_ratio=float(
                readout.max_residual_ratio
            ),
        )
    upgraded = upgraded.to(
        device=reference.device,
        dtype=reference.dtype,
    )
    incompatible = upgraded.load_state_dict(
        model.state_dict(),
        strict=True,
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "DSB model upgrade state mismatch: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return upgraded


__all__ = [
    "GraphSpectralReadoutGINDSB",
    "PrivateLowRankGraphSpectralReadoutDSB",
    "ProbeGIN",
    "upgrade_model_to_dsb",
]
