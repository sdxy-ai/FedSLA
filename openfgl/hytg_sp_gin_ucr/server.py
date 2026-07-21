from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from openfgl.flcore.hytg_sp_gin.server import HyTGSPGINServer


class HyTGSPGINUCRServer(HyTGSPGINServer):
    """Unchanged HyTG server plus centralized UCR diagnostic logging."""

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
        self.ucr_mode = str(
            os.environ.get("UCR_MODE", "off")
        ).strip().lower()
        if self.ucr_mode not in {"off", "on"}:
            raise ValueError("UCR_MODE must be off or on")
        result_root = Path(
            getattr(args, "result_root", "./results")
        )
        experiment = str(
            getattr(args, "exp_name", "hytg_sp_gin_ucr")
        )
        seed = getattr(args, "seed", None)
        if seed is not None:
            suffix = f"_seed_{seed}"
            if not experiment.endswith(suffix):
                experiment += suffix
        inherited = getattr(self, "_result_dir", None)
        self._ucr_result_dir = (
            Path(inherited)
            if inherited is not None
            else result_root / experiment
        )
        self.ucr_summary = self._empty_summary()
        self.send_message()

    @staticmethod
    def _empty_summary() -> Dict[str, float]:
        return {
            "ucr_activation_rate": 0.0,
            "ucr_fallback_rate": 1.0,
            "ucr_empirical_false_activation_rate": 0.0,
            "ucr_conservative_false_activation_rate": 0.0,
            "ucr_empirical_false_closure_rate": 0.0,
            "ucr_positive_opportunity_rate": 0.0,
            "ucr_opportunity_coverage": 0.0,
            "ucr_safety_loss_mean": 0.0,
            "ucr_utility_regret_mean": 0.0,
            "ucr_selected_gamma_mean": 0.0,
        }

    def send_message(self) -> None:
        super().send_message()
        if not hasattr(self, "ucr_mode") or self.ucr_mode == "off":
            return
        message = self.message_pool.get("server", {})
        message.update(
            {
                "ucr_mode": self.ucr_mode,
                "ucr_summary": dict(self.ucr_summary),
                "ucr_shared_scope": "none_local_gate_only",
            }
        )
        self.message_pool["server"] = message

    def _collect_messages(self) -> Tuple[List[int], Dict[int, dict]]:
        sampled = [
            int(value)
            for value in self.message_pool.get("sampled_clients", [])
        ]
        messages = {
            client_id: dict(
                self.message_pool.get(f"client_{client_id}", {})
            )
            for client_id in sampled
        }
        return sampled, messages

    @staticmethod
    def _append_csv(
        path: Path,
        rows: Sequence[Mapping[str, object]],
    ) -> None:
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fields: List[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(str(key))
        exists = path.exists() and path.stat().st_size > 0
        if exists:
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                existing_fields = next(reader, [])
            missing = [key for key in fields if key not in existing_fields]
            if missing:
                # Candidate schema is expected to be stable. Fail instead of
                # silently producing a malformed append-only CSV.
                raise RuntimeError(
                    f"UCR CSV schema changed for {path}: missing={missing}"
                )
            fields = existing_fields
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fields,
                extrasaction="ignore",
            )
            if not exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))

    @staticmethod
    def _safe_float(value, default: float = 0.0) -> float:
        try:
            resolved = float(value)
        except (TypeError, ValueError):
            return float(default)
        return resolved if math.isfinite(resolved) else float(default)

    def _write_logs(
        self,
        sampled: Sequence[int],
        messages: Mapping[int, dict],
    ) -> None:
        if self.ucr_mode == "off":
            return
        decision_rows: List[Dict[str, object]] = []
        candidate_rows: List[Dict[str, object]] = []
        for client_id in sampled:
            message = messages.get(client_id, {})
            round_number = int(
                message.get(
                    "ucr_round",
                    self.message_pool.get("round", -1),
                )
            )
            decision_rows.append(
                {
                    "round": round_number,
                    "client_id": int(client_id),
                    "mode": str(message.get("ucr_mode", "on")),
                    "decision_rule": str(
                        message.get("ucr_decision_rule", "unknown")
                    ),
                    "temporal_enabled": int(
                        message.get("ucr_temporal_enabled", 0)
                    ),
                    "alpha": self._safe_float(
                        message.get("ucr_alpha", 0.0)
                    ),
                    "bonferroni_z": self._safe_float(
                        message.get("ucr_bonferroni_z", 0.0)
                    ),
                    "gain_margin": self._safe_float(
                        message.get("ucr_gain_margin", 0.0)
                    ),
                    "selected_gamma": self._safe_float(
                        message.get("ucr_selected_gamma", 0.0)
                    ),
                    "selected_factor": self._safe_float(
                        message.get("ucr_selected_factor", 0.0)
                    ),
                    "accepted": int(message.get("ucr_accepted", 0)),
                    "fallback": int(message.get("ucr_fallback", 1)),
                    "accept_reason": str(
                        message.get("ucr_accept_reason", "missing")
                    ),
                    "selected_decision_mean_gain": self._safe_float(
                        message.get(
                            "ucr_selected_decision_mean_gain",
                            0.0,
                        )
                    ),
                    "selected_decision_lcb_gain": self._safe_float(
                        message.get(
                            "ucr_selected_decision_lcb_gain",
                            0.0,
                        )
                    ),
                    "selected_posterior_mean_gain": self._safe_float(
                        message.get(
                            "ucr_selected_posterior_mean_gain",
                            0.0,
                        )
                    ),
                    "selected_audit_mean_gain": self._safe_float(
                        message.get(
                            "ucr_selected_audit_mean_gain",
                            0.0,
                        )
                    ),
                    "selected_audit_lcb_gain": self._safe_float(
                        message.get(
                            "ucr_selected_audit_lcb_gain",
                            0.0,
                        ),
                        default=-1e30,
                    ),
                    "selected_audit_macro_f1_gain": self._safe_float(
                        message.get(
                            "ucr_selected_audit_macro_f1_gain",
                            0.0,
                        )
                    ),
                    "audit_oracle_gamma": self._safe_float(
                        message.get("ucr_audit_oracle_gamma", 0.0)
                    ),
                    "audit_oracle_mean_gain": self._safe_float(
                        message.get(
                            "ucr_audit_oracle_mean_gain",
                            0.0,
                        )
                    ),
                    "empirical_false_activation": int(
                        message.get(
                            "ucr_empirical_false_activation",
                            0,
                        )
                    ),
                    "conservative_false_activation": int(
                        message.get(
                            "ucr_conservative_false_activation",
                            0,
                        )
                    ),
                    "empirical_false_closure": int(
                        message.get("ucr_empirical_false_closure", 0)
                    ),
                    "positive_opportunity": int(
                        message.get("ucr_positive_opportunity", 0)
                    ),
                    "audit_available": int(
                        message.get("ucr_audit_available", 0)
                    ),
                    "safety_loss": self._safe_float(
                        message.get("ucr_safety_loss", 0.0)
                    ),
                    "utility_regret": self._safe_float(
                        message.get("ucr_utility_regret", 0.0)
                    ),
                    "split_seed": int(message.get("ucr_split_seed", -1)),
                    "split_digest": str(
                        message.get("ucr_split_digest", "missing")
                    ),
                    "decision_graph_count": int(
                        message.get("ucr_decision_graph_count", 0)
                    ),
                    "audit_graph_count": int(
                        message.get("ucr_audit_graph_count", 0)
                    ),
                    "decision_label_hist": json.dumps(
                        message.get("ucr_decision_label_hist", {}),
                        sort_keys=True,
                    ),
                    "audit_label_hist": json.dumps(
                        message.get("ucr_audit_label_hist", {}),
                        sort_keys=True,
                    ),
                }
            )
            for raw in message.get("ucr_candidate_rows", []):
                row = dict(raw)
                row.setdefault("round", round_number)
                row.setdefault("client_id", int(client_id))
                candidate_rows.append(row)

        self._append_csv(
            self._ucr_result_dir / "ucr_decisions.csv",
            decision_rows,
        )
        self._append_csv(
            self._ucr_result_dir / "ucr_candidates.csv",
            candidate_rows,
        )

        if decision_rows:
            activated = np.asarray(
                [row["accepted"] for row in decision_rows],
                dtype=float,
            )
            opportunities = np.asarray(
                [row["positive_opportunity"] for row in decision_rows],
                dtype=float,
            )
            covered = np.asarray(
                [
                    int(
                        row["positive_opportunity"]
                        and row["accepted"]
                    )
                    for row in decision_rows
                ],
                dtype=float,
            )
            activation_denominator = max(1.0, float(activated.sum()))
            opportunity_denominator = max(
                1.0,
                float(opportunities.sum()),
            )
            self.ucr_summary = {
                "ucr_activation_rate": float(activated.mean()),
                "ucr_fallback_rate": float(
                    np.mean([row["fallback"] for row in decision_rows])
                ),
                "ucr_empirical_false_activation_rate": float(
                    sum(
                        row["empirical_false_activation"]
                        for row in decision_rows
                    )
                    / activation_denominator
                ),
                "ucr_conservative_false_activation_rate": float(
                    sum(
                        row["conservative_false_activation"]
                        for row in decision_rows
                    )
                    / activation_denominator
                ),
                "ucr_empirical_false_closure_rate": float(
                    np.mean(
                        [
                            row["empirical_false_closure"]
                            for row in decision_rows
                        ]
                    )
                ),
                "ucr_positive_opportunity_rate": float(
                    opportunities.mean()
                ),
                "ucr_opportunity_coverage": float(
                    covered.sum() / opportunity_denominator
                ),
                "ucr_safety_loss_mean": float(
                    np.mean([row["safety_loss"] for row in decision_rows])
                ),
                "ucr_utility_regret_mean": float(
                    np.mean([row["utility_regret"] for row in decision_rows])
                ),
                "ucr_selected_gamma_mean": float(
                    np.mean(
                        [row["selected_gamma"] for row in decision_rows]
                    )
                ),
            }

    def execute(self) -> None:
        if self.ucr_mode == "off":
            return super().execute()
        sampled, messages = self._collect_messages()
        super().execute()
        self._write_logs(sampled, messages)
        # Refresh the just-created parent message with local UCR summaries.
        self.send_message()


__all__ = ["HyTGSPGINUCRServer"]
