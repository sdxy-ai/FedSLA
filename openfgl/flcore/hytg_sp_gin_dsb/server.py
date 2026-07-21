from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer
from openfgl.flcore.hytg_sp_gin_dsb.dsb_utils import (
    basis_cosine_similarity,
    canonicalize_basis,
    dct_order_basis,
    weighted_basis_barycenter,
)


class HyTGSPGINDSBServer(HyTGSPGINServer):
    """Server for a shared continuous spectral-basis barycenter.

    Only the small order basis U_i is part of the deployed protocol.
    Channel loading V_i is accepted only in probe mode for diagnostics.
    """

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

        self.dsb_mode = str(
            os.environ.get("DSB_MODE", "off")
        ).strip().lower()
        self.dsb_basis_ema = float(
            os.environ.get("DSB_BASIS_EMA", "0.9")
        )
        self.readout_order = int(
            os.environ.get(
                "SPECTRAL_READOUT_K",
                getattr(args, "spectral_readout_k", 5),
            )
        )
        self.readout_rank = int(
            os.environ.get(
                "SPECTRAL_READOUT_RANK",
                getattr(args, "spectral_readout_rank", 2),
            )
        )
        self.dsb_debug_send_factor_bank = self._env_bool(
            "DSB_DEBUG_SEND_FACTOR_BANK",
            default=(self.dsb_mode == "probe"),
        )
        self._validate_dsb_config()

        self.dsb_global_order_basis = dct_order_basis(
            self.readout_order,
            self.readout_rank,
        )
        self.dsb_basis_initialized = False
        self.dsb_order_basis_by_client: Dict[
            int, torch.Tensor
        ] = {}
        self.dsb_channel_loading_by_client: Dict[
            int, torch.Tensor
        ] = {}
        self.dsb_summary = self._empty_dsb_summary()
        self.send_message()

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
        if not 0.0 <= self.dsb_basis_ema < 1.0:
            raise ValueError("DSB_BASIS_EMA must be in [0,1)")
        if self.readout_order < 2:
            raise ValueError("SPECTRAL_READOUT_K must be >= 2")
        if (
            self.readout_rank < 1
            or self.readout_rank > self.readout_order - 1
        ):
            raise ValueError("invalid spectral readout rank")

    def _empty_dsb_summary(self) -> Dict[str, float]:
        return {
            "dsb_active": float(self.dsb_mode != "off"),
            "dsb_basis_initialized": 0.0,
            "dsb_basis_drift": 0.0,
            "dsb_basis_client_similarity_mean": 0.0,
            "dsb_acceptance_rate": 0.0,
            "dsb_fallback_rate": 1.0,
            "dsb_selected_alpha_mean": 0.0,
            "dsb_probe_row_count": 0.0,
        }

    def send_message(self) -> None:
        super().send_message()
        if not hasattr(self, "dsb_mode"):
            return

        server_message = self.message_pool.get("server", {})
        if self.dsb_mode == "off":
            self.message_pool["server"] = server_message
            return

        server_message.update(
            {
                "dsb_mode": self.dsb_mode,
                "dsb_global_order_basis": (
                    self.dsb_global_order_basis.tolist()
                ),
                "dsb_summary": dict(self.dsb_summary),
                "dsb_basis_ema": float(self.dsb_basis_ema),
            }
        )

        if (
            self.dsb_mode == "probe"
            and self.dsb_debug_send_factor_bank
        ):
            bank: Dict[int, Dict[str, object]] = {}
            for client_id, basis in (
                self.dsb_order_basis_by_client.items()
            ):
                loading = (
                    self.dsb_channel_loading_by_client.get(
                        client_id
                    )
                )
                bank[int(client_id)] = {
                    "order_basis": basis.tolist(),
                    "channel_loading": (
                        None
                        if loading is None
                        else loading.tolist()
                    ),
                }
            server_message["dsb_factor_bank"] = bank
            server_message["dsb_diagnostic_download_params"] = int(
                sum(
                    basis.numel()
                    + (
                        0
                        if self.dsb_channel_loading_by_client.get(
                            client_id
                        )
                        is None
                        else self.dsb_channel_loading_by_client[
                            client_id
                        ].numel()
                    )
                    for client_id, basis
                    in self.dsb_order_basis_by_client.items()
                )
            )
        else:
            server_message["dsb_factor_bank"] = {}
            server_message["dsb_diagnostic_download_params"] = 0

        sampled = [
            int(value)
            for value
            in self.message_pool.get("sampled_clients", [])
        ]
        # Deployed downlink is one small shared U_g per sampled client.
        server_message["num_download_params"] = int(
            server_message.get("num_download_params", 0)
            + len(sampled)
            * self.dsb_global_order_basis.numel()
        )
        self.message_pool["server"] = server_message

    def _collect_current_messages(
        self,
    ) -> Tuple[List[int], Dict[int, dict]]:
        sampled = [
            int(value)
            for value
            in self.message_pool.get("sampled_clients", [])
        ]
        messages = {
            client_id: dict(
                self.message_pool.get(
                    f"client_{client_id}",
                    {},
                )
            )
            for client_id in sampled
        }
        return sampled, messages

    def _update_factor_bank(
        self,
        sampled: Sequence[int],
        messages: Mapping[int, dict],
    ) -> None:
        expected_u = (
            self.readout_order - 1,
            self.readout_rank,
        )
        for client_id in sampled:
            message = messages.get(client_id, {})
            raw_u = message.get("dsb_order_basis")
            if raw_u is None:
                continue
            try:
                basis = torch.as_tensor(
                    raw_u,
                    dtype=torch.float32,
                )
            except (TypeError, ValueError, RuntimeError):
                continue
            if (
                tuple(basis.shape) != expected_u
                or not torch.isfinite(basis).all()
            ):
                continue
            self.dsb_order_basis_by_client[
                int(client_id)
            ] = canonicalize_basis(basis)

            raw_v = message.get(
                "dsb_channel_loading_probe"
            )
            if raw_v is None:
                continue
            try:
                loading = torch.as_tensor(
                    raw_v,
                    dtype=torch.float32,
                )
            except (TypeError, ValueError, RuntimeError):
                continue
            expected_v = (
                self.readout_rank,
                int(self.args.hid_dim),
            )
            if (
                tuple(loading.shape) == expected_v
                and torch.isfinite(loading).all()
            ):
                self.dsb_channel_loading_by_client[
                    int(client_id)
                ] = loading

    def _client_weights(
        self,
        sampled: Sequence[int],
        messages: Mapping[int, dict],
    ) -> List[float]:
        weights: List[float] = []
        for client_id in sampled:
            message = messages.get(client_id, {})
            value = message.get(
                "num_samples",
                message.get(
                    "train_size",
                    message.get("weight", 1.0),
                ),
            )
            try:
                resolved = float(value)
            except (TypeError, ValueError):
                resolved = 1.0
            if not np.isfinite(resolved) or resolved <= 0.0:
                resolved = 1.0
            weights.append(resolved)
        return weights

    def _update_global_basis(
        self,
        sampled: Sequence[int],
        messages: Mapping[int, dict],
    ) -> None:
        available = [
            int(client_id)
            for client_id in sampled
            if int(client_id)
            in self.dsb_order_basis_by_client
        ]
        if not available:
            return

        bases = [
            self.dsb_order_basis_by_client[client_id]
            for client_id in available
        ]
        all_weights = self._client_weights(
            sampled,
            messages,
        )
        weight_by_client = {
            int(client_id): float(weight)
            for client_id, weight
            in zip(sampled, all_weights)
        }
        weights = [
            weight_by_client.get(client_id, 1.0)
            for client_id in available
        ]

        previous = self.dsb_global_order_basis.clone()
        barycenter = weighted_basis_barycenter(
            bases,
            weights,
            reference_basis=previous,
        )
        if self.dsb_basis_initialized:
            blended = (
                self.dsb_basis_ema * previous
                + (1.0 - self.dsb_basis_ema)
                * barycenter
            )
            updated = canonicalize_basis(blended)
        else:
            updated = barycenter
            self.dsb_basis_initialized = True

        drift = float(
            torch.linalg.vector_norm(
                updated - previous
            ).item()
        )
        similarities = [
            basis_cosine_similarity(
                value,
                updated,
            )
            for value in bases
        ]
        self.dsb_global_order_basis = updated
        self.dsb_summary.update(
            {
                "dsb_basis_initialized": float(
                    self.dsb_basis_initialized
                ),
                "dsb_basis_drift": drift,
                "dsb_basis_client_similarity_mean": float(
                    np.mean(similarities)
                    if similarities
                    else 0.0
                ),
            }
        )

    @staticmethod
    def _append_csv(
        path: Path,
        rows: Sequence[Mapping[str, object]],
    ) -> None:
        if not rows:
            return
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        fields: List[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fields.append(str(key))
                    seen.add(key)
        exists = path.exists() and path.stat().st_size > 0
        with path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fields,
                extrasaction="ignore",
            )
            if not exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))

    def _write_dsb_logs(
        self,
        round_number: int,
        sampled: Sequence[int],
        messages: Mapping[int, dict],
    ) -> None:
        if self.dsb_mode == "off":
            return

        self._result_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        probe_rows: List[Dict[str, object]] = []
        decision_rows: List[Dict[str, object]] = []
        accepted_values: List[float] = []
        fallback_values: List[float] = []
        alpha_values: List[float] = []

        for client_id in sampled:
            message = messages.get(client_id, {})
            for raw in message.get(
                "dsb_probe_rows",
                [],
            ):
                row = dict(raw)
                row.setdefault("round", int(round_number))
                row.setdefault("target", int(client_id))
                probe_rows.append(row)
            for raw in message.get(
                "dsb_decision_rows",
                [],
            ):
                row = dict(raw)
                row.setdefault("round", int(round_number))
                row.setdefault("target", int(client_id))
                decision_rows.append(row)

            accepted_values.append(
                float(message.get("dsb_accepted", 0.0))
            )
            fallback_values.append(
                float(message.get("dsb_fallback", 1.0))
            )
            alpha_values.append(
                float(
                    message.get(
                        "dsb_selected_alpha",
                        0.0,
                    )
                )
            )

        self._append_csv(
            self._result_dir / "dsb_transfer_probe.csv",
            probe_rows,
        )
        self._append_csv(
            self._result_dir / "dsb_decisions.csv",
            decision_rows,
        )

        self.dsb_summary.update(
            {
                "dsb_acceptance_rate": float(
                    np.mean(accepted_values)
                    if accepted_values
                    else 0.0
                ),
                "dsb_fallback_rate": float(
                    np.mean(fallback_values)
                    if fallback_values
                    else 1.0
                ),
                "dsb_selected_alpha_mean": float(
                    np.mean(alpha_values)
                    if alpha_values
                    else 0.0
                ),
                "dsb_probe_row_count": float(
                    len(probe_rows)
                ),
            }
        )

        record = {
            "round": int(round_number),
            "mode": self.dsb_mode,
            "global_order_basis": (
                self.dsb_global_order_basis.tolist()
            ),
            "client_order_bases": {
                int(client_id): basis.tolist()
                for client_id, basis
                in self.dsb_order_basis_by_client.items()
            },
            "summary": dict(self.dsb_summary),
        }
        with (
            self._result_dir / "dsb_basis.jsonl"
        ).open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    def execute(self) -> None:
        if self.dsb_mode == "off":
            super().execute()
            return

        sampled, messages = (
            self._collect_current_messages()
        )
        super().execute()
        round_number = int(self.round)

        self._update_factor_bank(
            sampled,
            messages,
        )
        self._update_global_basis(
            sampled,
            messages,
        )
        self._write_dsb_logs(
            round_number,
            sampled,
            messages,
        )

        self.dsb_summary["dsb_active"] = float(
            self.dsb_mode != "off"
        )
        self.hytg_summary.update(
            self.dsb_summary
        )
        self.send_message()


__all__ = ["HyTGSPGINDSBServer"]
