from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer
from openfgl.flcore.hytg_sp_gin_fst.fst_utils import (
    Band,
    add_self_anchor,
    effective_neighbor_count,
    limit_l1_change,
    normalize_profile,
    parse_bands,
    profile_distance,
    route_entropy,
    topk_softmax_weights,
)


class HyTGSPGINFSTServer(HyTGSPGINServer):
    """Single global GIN server plus band-conditioned client collaboration."""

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

        self.fst_mode = str(os.environ.get("FST_MODE", "off")).strip().lower()
        self.fst_bands: Tuple[Band, ...] = parse_bands(
            os.environ.get(
                "FST_BANDS",
                "low:0:0.6666667|mid:0.6666667:1.3333333|high:1.3333333:2",
            )
        )
        self.fst_warmup_rounds = int(os.environ.get("FST_WARMUP_ROUNDS", "10"))
        self.fst_topk = int(os.environ.get("FST_TOPK", "3"))
        self.fst_temperature = float(os.environ.get("FST_TEMPERATURE", "0.5"))
        self.fst_route_ema = float(os.environ.get("FST_ROUTE_EMA", "0.9"))
        self.fst_self_anchor = float(os.environ.get("FST_SELF_ANCHOR", "0.2"))
        self.fst_max_route_l1_change = float(
            os.environ.get("FST_MAX_ROUTE_L1_CHANGE", "0.20")
        )
        self.fst_debug_send_all_profiles = self._env_bool(
            "FST_DEBUG_SEND_ALL_PROFILES",
            default=(self.fst_mode == "probe"),
        )
        self._validate_fst_config()

        band_count = len(self.fst_bands)
        uniform_profile = normalize_profile(torch.ones(band_count))
        self.fst_band_profile_by_client: Dict[int, torch.Tensor] = {
            client_id: uniform_profile.clone()
            for client_id in range(self.num_clients)
        }
        self.fst_peer_profile_by_client: Dict[int, torch.Tensor] = {
            client_id: uniform_profile.clone()
            for client_id in range(self.num_clients)
        }
        self.fst_route_by_band: Dict[str, torch.Tensor] = {
            band.name: torch.eye(self.num_clients, dtype=torch.float32)
            for band in self.fst_bands
        }
        self.fst_routes_initialized = False
        self.fst_route_records: List[Dict[str, object]] = []
        self.fst_summary = self._empty_fst_summary()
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

    def _validate_fst_config(self) -> None:
        if self.fst_mode not in {"off", "probe", "on"}:
            raise ValueError("FST_MODE must be one of: off, probe, on")
        if self.fst_warmup_rounds < 0:
            raise ValueError("FST_WARMUP_ROUNDS must be non-negative")
        if self.fst_topk < 1:
            raise ValueError("FST_TOPK must be positive")
        if self.fst_temperature <= 0.0:
            raise ValueError("FST_TEMPERATURE must be positive")
        if not 0.0 <= self.fst_route_ema < 1.0:
            raise ValueError("FST_ROUTE_EMA must be in [0,1)")
        if not 0.0 <= self.fst_self_anchor <= 1.0:
            raise ValueError("FST_SELF_ANCHOR must be in [0,1]")
        if self.fst_max_route_l1_change <= 0.0:
            raise ValueError("FST_MAX_ROUTE_L1_CHANGE must be positive")

    def _empty_fst_summary(self) -> Dict[str, float]:
        return {
            "fst_active": float(self.fst_mode != "off"),
            "fst_band_count": float(len(self.fst_bands)),
            "fst_route_entropy_mean": 0.0,
            "fst_effective_neighbors_mean": 1.0,
            "fst_route_l1_change_mean": 0.0,
            "fst_route_l1_change_p95": 0.0,
            "fst_route_max_weight_mean": 1.0,
            "fst_acceptance_rate": 0.0,
            "fst_fallback_rate": 1.0,
            "fst_accepted_band_count_mean": 0.0,
            "fst_pair_probe_count": 0.0,
        }

    def send_message(self) -> None:
        super().send_message()
        # Parent initialization may call send_message before FST fields exist.
        if not hasattr(self, "fst_mode"):
            return
        server_message = self.message_pool.get("server", {})
        if self.fst_mode == "off":
            # Preserve the parent v2.1 payload and communication accounting.
            self.message_pool["server"] = server_message
            return
        sampled = [
            int(value)
            for value in self.message_pool.get("sampled_clients", [])
        ]

        peer_profiles = {
            int(client_id): self.fst_peer_profile_by_client[client_id].tolist()
            for client_id in sampled
            if client_id in self.fst_peer_profile_by_client
        }
        route_by_target: Dict[int, Dict[str, List[float]]] = {}
        for target in sampled:
            route_by_target[target] = {
                band.name: self.fst_route_by_band[band.name][target].tolist()
                for band in self.fst_bands
            }

        server_message.update(
            {
                "fst_mode": self.fst_mode,
                "fst_band_names": [band.name for band in self.fst_bands],
                "fst_peer_profile_by_client": peer_profiles,
                "fst_route_by_band_by_client": route_by_target,
                "fst_summary": dict(self.fst_summary),
                "fst_warmup_rounds": int(self.fst_warmup_rounds),
                "fst_topk": int(self.fst_topk),
                "fst_temperature": float(self.fst_temperature),
                "fst_route_ema": float(self.fst_route_ema),
                "fst_self_anchor": float(self.fst_self_anchor),
            }
        )
        if self.fst_debug_send_all_profiles:
            server_message["fst_band_profiles_by_client"] = {
                int(client_id): profile.tolist()
                for client_id, profile in self.fst_band_profile_by_client.items()
            }
        else:
            server_message["fst_band_profiles_by_client"] = {}

        # Only one B-dimensional peer profile per sampled client is required by
        # the deployed protocol; route/profile dumps are diagnostic payloads.
        server_message["num_download_params"] = int(
            server_message.get("num_download_params", 0)
            + len(sampled) * len(self.fst_bands)
        )
        self.message_pool["server"] = server_message

    def _collect_current_messages(self) -> Tuple[List[int], Dict[int, dict]]:
        sampled = [
            int(value)
            for value in self.message_pool.get("sampled_clients", [])
        ]
        messages = {
            client_id: dict(self.message_pool.get(f"client_{client_id}", {}))
            for client_id in sampled
        }
        return sampled, messages

    def _update_profiles(self, sampled: Sequence[int], messages: Mapping[int, dict]) -> None:
        expected = len(self.fst_bands)
        for client_id in sampled:
            value = messages.get(client_id, {}).get("fst_band_profile")
            if value is None:
                continue
            try:
                profile = normalize_profile(torch.as_tensor(value))
            except (TypeError, ValueError, RuntimeError):
                continue
            if profile.numel() == expected and torch.isfinite(profile).all():
                self.fst_band_profile_by_client[int(client_id)] = profile

    def _proposed_route_for_band(self, band_index: int) -> torch.Tensor:
        profiles = torch.stack(
            [
                self.fst_band_profile_by_client[client_id]
                for client_id in range(self.num_clients)
            ],
            dim=0,
        )
        rows = []
        for target in range(self.num_clients):
            distances = []
            for source in range(self.num_clients):
                distance = profile_distance(
                    profiles[source],
                    profiles[target],
                )[band_index]
                distances.append(distance)
            peer = topk_softmax_weights(
                torch.stack(distances),
                topk=self.fst_topk,
                temperature=self.fst_temperature,
                exclude_index=target,
            )
            rows.append(
                add_self_anchor(
                    peer,
                    target_index=target,
                    self_anchor=self.fst_self_anchor,
                )
            )
        return torch.stack(rows, dim=0)

    def _update_routes(self, round_number: int) -> None:
        if self.fst_mode == "off" or round_number < self.fst_warmup_rounds:
            self._update_peer_profiles()
            return

        route_records: List[Dict[str, object]] = []
        l1_values: List[float] = []
        entropies: List[float] = []
        effective_values: List[float] = []
        max_weights: List[float] = []

        for band_index, band in enumerate(self.fst_bands):
            previous = self.fst_route_by_band[band.name]
            proposed = self._proposed_route_for_band(band_index)
            if self.fst_routes_initialized:
                smoothed = (
                    self.fst_route_ema * previous
                    + (1.0 - self.fst_route_ema) * proposed
                )
                resolved = limit_l1_change(
                    previous,
                    smoothed,
                    max_l1_change=self.fst_max_route_l1_change,
                )
            else:
                resolved = proposed
            self.fst_route_by_band[band.name] = resolved

            for target in range(self.num_clients):
                row = resolved[target]
                l1_change = float((row - previous[target]).abs().sum().item())
                entropy = route_entropy(row)
                effective = effective_neighbor_count(row)
                max_weight = float(row.max().item())
                l1_values.append(l1_change)
                entropies.append(entropy)
                effective_values.append(effective)
                max_weights.append(max_weight)
                route_records.append(
                    {
                        "round": int(round_number),
                        "target": int(target),
                        "band": band.name,
                        "weights": row.tolist(),
                        "entropy": entropy,
                        "effective_neighbors": effective,
                        "l1_change": l1_change,
                        "max_weight": max_weight,
                    }
                )

        self.fst_routes_initialized = True
        self.fst_route_records = route_records
        self._update_peer_profiles()
        self.fst_summary.update(
            {
                "fst_route_entropy_mean": float(np.mean(entropies)),
                "fst_effective_neighbors_mean": float(np.mean(effective_values)),
                "fst_route_l1_change_mean": float(np.mean(l1_values)),
                "fst_route_l1_change_p95": float(np.quantile(l1_values, 0.95)),
                "fst_route_max_weight_mean": float(np.mean(max_weights)),
            }
        )

    def _update_peer_profiles(self) -> None:
        profiles = torch.stack(
            [
                self.fst_band_profile_by_client[client_id]
                for client_id in range(self.num_clients)
            ],
            dim=0,
        )
        for target in range(self.num_clients):
            values = []
            for band_index, band in enumerate(self.fst_bands):
                row = self.fst_route_by_band[band.name][target]
                values.append(float((row * profiles[:, band_index]).sum().item()))
            self.fst_peer_profile_by_client[target] = normalize_profile(
                torch.tensor(values, dtype=torch.float32)
            )

    @staticmethod
    def _append_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    fields.append(str(key))
                    seen.add(key)
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))

    def _write_fst_logs(
        self,
        round_number: int,
        sampled: Sequence[int],
        messages: Mapping[int, dict],
    ) -> None:
        if self.fst_mode == "off":
            return
        self._result_dir.mkdir(parents=True, exist_ok=True)

        probe_rows: List[Dict[str, object]] = []
        decision_rows: List[Dict[str, object]] = []
        accepted_counts: List[float] = []
        fallback_values: List[float] = []

        for client_id in sampled:
            message = messages.get(client_id, {})
            for raw in message.get("fst_pair_band_probe", []):
                row = dict(raw)
                row.setdefault("round", int(round_number))
                row.setdefault("target", int(client_id))
                probe_rows.append(row)
            for raw in message.get("fst_band_decisions", []):
                row = dict(raw)
                row.setdefault("round", int(round_number))
                row.setdefault("target", int(client_id))
                decision_rows.append(row)
            accepted_counts.append(
                float(message.get("fst_accepted_band_count", 0.0))
            )
            fallback_values.append(float(message.get("fst_fallback", 1.0)))

        self._append_csv(
            self._result_dir / "fst_pair_band_probe.csv",
            probe_rows,
        )
        self._append_csv(
            self._result_dir / "fst_band_decisions.csv",
            decision_rows,
        )

        acceptance_values = [
            float(row.get("accepted", 0.0)) for row in decision_rows
        ]
        self.fst_summary.update(
            {
                "fst_acceptance_rate": float(
                    np.mean(acceptance_values) if acceptance_values else 0.0
                ),
                "fst_fallback_rate": float(
                    np.mean(fallback_values) if fallback_values else 1.0
                ),
                "fst_accepted_band_count_mean": float(
                    np.mean(accepted_counts) if accepted_counts else 0.0
                ),
                "fst_pair_probe_count": float(len(probe_rows)),
            }
        )

        route_record = {
            "round": int(round_number),
            "mode": self.fst_mode,
            "band_names": [band.name for band in self.fst_bands],
            "profiles": {
                int(client_id): profile.tolist()
                for client_id, profile in self.fst_band_profile_by_client.items()
            },
            "peer_profiles": {
                int(client_id): profile.tolist()
                for client_id, profile in self.fst_peer_profile_by_client.items()
            },
            "routes": list(self.fst_route_records),
            "summary": dict(self.fst_summary),
        }
        with (self._result_dir / "fst_routes.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(
                json.dumps(route_record, ensure_ascii=False, allow_nan=False)
                + "\n"
            )

    def execute(self) -> None:
        sampled, messages = self._collect_current_messages()
        super().execute()
        round_number = int(self.round)

        self._update_profiles(sampled, messages)
        self._update_routes(round_number)
        self._write_fst_logs(round_number, sampled, messages)

        self.fst_summary["fst_active"] = float(self.fst_mode != "off")
        self.fst_summary["fst_band_count"] = float(len(self.fst_bands))
        self.hytg_summary.update(self.fst_summary)
        self.send_message()


__all__ = ["HyTGSPGINFSTServer"]
