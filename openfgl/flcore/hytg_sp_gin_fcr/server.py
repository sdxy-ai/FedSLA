from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import torch

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer
from openfgl.flcore.hytg_sp_gin_fcr.utils import (
    map_agreement_to_share,
    pairwise_order_agreement,
)


class HyTGSPGINFCRServer(HyTGSPGINServer):
    """Order-wise agreement-controlled consensus aggregation."""

    def __init__(
        self,
        args,
        global_data,
        data_dir,
        message_pool,
        device,
    ) -> None:
        super().__init__(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )
        self.fcr_mode = os.environ.get(
            "FCR_MODE", "on"
        ).strip().lower()
        self.fcr_policy = os.environ.get(
            "FCR_POLICY", "adaptive"
        ).strip().lower()
        self.fcr_ema_mu = float(
            os.environ.get("FCR_EMA_MU", "0.8")
        )
        self.fcr_threshold = float(
            os.environ.get("FCR_AGREEMENT_THRESHOLD", "0.1")
        )
        self.fcr_temperature = float(
            os.environ.get("FCR_TEMPERATURE", "0.15")
        )
        self.fcr_share_floor = float(
            os.environ.get("FCR_SHARE_FLOOR", "0.05")
        )
        self.fcr_warmup_rounds = int(
            os.environ.get("FCR_WARMUP_ROUNDS", "3")
        )
        self.fcr_eps = float(
            os.environ.get("FCR_EPS", "1e-12")
        )
        self._validate_fcr()

        self.fcr_order_count = int(
            os.environ.get(
                "SPECTRAL_READOUT_K",
                getattr(args, "spectral_readout_k", 5),
            )
        ) - 1
        self.fcr_agreement_ema = torch.zeros(
            self.fcr_order_count,
            dtype=torch.float32,
        )
        self.fcr_share = torch.ones(
            self.fcr_order_count,
            dtype=torch.float32,
        )
        self.fcr_last_rows: List[Dict[str, object]] = []

        if self.fcr_mode == "on":
            self.global_state["spectral_consensus"] = torch.zeros(
                self.fcr_order_count,
                int(self.args.hid_dim),
                dtype=torch.float32,
                device=self.device,
            )
            self.shared_parameter_names = tuple(
                self.global_state.keys()
            )

    def _validate_fcr(self) -> None:
        if self.fcr_mode not in {"off", "on"}:
            raise ValueError("FCR_MODE must be off or on")
        if self.fcr_policy not in {
            "adaptive",
            "uniform",
            "blocked",
        }:
            raise ValueError(
                "FCR_POLICY must be adaptive, uniform, or blocked"
            )
        if not 0.0 <= self.fcr_ema_mu < 1.0:
            raise ValueError("FCR_EMA_MU must be in [0,1)")
        if self.fcr_temperature <= 0.0:
            raise ValueError("FCR_TEMPERATURE must be positive")
        if not 0.0 <= self.fcr_share_floor <= 1.0:
            raise ValueError("FCR_SHARE_FLOOR must be in [0,1]")
        if self.fcr_warmup_rounds < 0:
            raise ValueError(
                "FCR_WARMUP_ROUNDS must be non-negative"
            )
        if self.fcr_eps <= 0.0:
            raise ValueError("FCR_EPS must be positive")

    @staticmethod
    def _append_csv(
        path: Path,
        rows: Sequence[Mapping[str, object]],
    ) -> None:
        if not rows:
            return
        values = [dict(row) for row in rows]
        fieldnames = sorted(
            {key for row in values for key in row}
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.is_file() and path.stat().st_size > 0
        if exists:
            with path.open(
                "r", newline="", encoding="utf-8",
            ) as handle:
                existing = next(csv.reader(handle))
            if existing != fieldnames:
                raise RuntimeError(
                    f"FCR CSV schema changed for {path}"
                )
        with path.open(
            "a", newline="", encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames,
            )
            if not exists:
                writer.writeheader()
            writer.writerows(values)

    def _frequency_weights(
        self,
        sampled: Sequence[int],
        messages: Dict[int, dict],
    ) -> torch.Tensor:
        updates = [
            torch.as_tensor(
                messages[client_id]["fcr_consensus_update"]
            ).detach().cpu().float()
            for client_id in sampled
        ]
        agreement, negative_rate, pair_count = (
            pairwise_order_agreement(
                updates,
                eps=self.fcr_eps,
            )
        )
        self.fcr_agreement_ema = (
            self.fcr_ema_mu * self.fcr_agreement_ema
            + (1.0 - self.fcr_ema_mu) * agreement
        )

        if self.fcr_policy == "uniform":
            share = torch.ones_like(agreement)
        elif self.fcr_policy == "blocked":
            share = torch.zeros_like(agreement)
        elif int(self.round) < self.fcr_warmup_rounds:
            share = torch.ones_like(agreement)
        else:
            share = map_agreement_to_share(
                self.fcr_agreement_ema,
                threshold=self.fcr_threshold,
                temperature=self.fcr_temperature,
                floor=self.fcr_share_floor,
            )

        self.fcr_share = share
        self.fcr_last_rows = [
            {
                "round": int(self.round),
                "order": int(order + 1),
                "agreement": float(agreement[order].item()),
                "agreement_ema": float(
                    self.fcr_agreement_ema[order].item()
                ),
                "negative_pair_rate": float(
                    negative_rate[order].item()
                ),
                "active_pair_count": int(
                    pair_count[order].item()
                ),
                "share_weight": float(share[order].item()),
                "policy": self.fcr_policy,
            }
            for order in range(int(agreement.numel()))
        ]
        return share

    def execute(self) -> None:
        if self.fcr_mode == "off":
            return super().execute()

        sampled, messages = self._collect_messages()
        share = self._frequency_weights(sampled, messages)

        for client_id in sampled:
            message = messages[client_id]
            base = message["shared_base_state"][
                "spectral_consensus"
            ]
            local = message["global_state"][
                "spectral_consensus"
            ]
            scaled = (
                base
                + share.to(
                    device=base.device,
                    dtype=base.dtype,
                ).unsqueeze(1)
                * (local - base)
            )
            message["global_state"][
                "spectral_consensus"
            ] = scaled
            self.message_pool[
                f"client_{client_id}"
            ] = message

        super().execute()
        self._append_csv(
            self._result_dir / "fcr_frequency_consensus.csv",
            self.fcr_last_rows,
        )

    def send_message(self) -> None:
        super().send_message()
        if self.fcr_mode == "off":
            return
        self.message_pool["server"].update(
            {
                "fcr_mode": self.fcr_mode,
                "fcr_policy": self.fcr_policy,
                "fcr_frequency_share": [
                    float(value)
                    for value in self.fcr_share.tolist()
                ],
                "fcr_frequency_agreement_ema": [
                    float(value)
                    for value in self.fcr_agreement_ema.tolist()
                ],
                "shared_scope": (
                    "graph_convs_plus_frequency_consensus"
                ),
                "personalization_scope": (
                    "client_private_lowrank_frequency_residual"
                ),
                "aggregation_mode": (
                    "frequency_agreement_controlled_consensus"
                ),
            }
        )


__all__ = ["HyTGSPGINFCRServer"]
