from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.probe import spectral_update_fingerprint
from openfgl.flcore.hytg_sp_gin.utils import clone_state, relative_update_norm
from openfgl.flcore.hytg_sp_gin_ucr.ucr_utils import (
    bonferroni_one_sided_z,
    choose_candidate,
    paired_gain_statistics,
    variance_adaptive_update,
)


TensorState = Dict[str, torch.Tensor]


class HyTGSPGINUCRClient(HyTGSPGINClient):
    """Minimal Utility-Calibrated spectral Residual client.

    UCR changes only the private spectral gate decision. The spectral model,
    base training stage, shared ``graph_convs.*`` endpoint, server aggregation,
    and communication payload are inherited from ``hytg_sp_gin``.

    ``UCR_MODE=off`` calls the parent implementation without constructing any
    additional loader or consuming random numbers. It is the mandatory identity
    branch.
    """

    def __init__(
        self,
        args,
        client_id,
        data,
        data_dir,
        message_pool,
        device,
    ) -> None:
        super().__init__(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

        self.ucr_mode = str(
            os.environ.get("UCR_MODE", "off")
        ).strip().lower()
        self.ucr_decision_rule = str(
            os.environ.get("UCR_DECISION_RULE", "lcb")
        ).strip().lower()
        self.ucr_alpha = float(
            os.environ.get("UCR_ALPHA", "0.05")
        )
        self.ucr_gain_margin = float(
            os.environ.get("UCR_GAIN_MARGIN", "0.0001")
        )
        self.ucr_f1_tolerance = float(
            os.environ.get("UCR_F1_TOLERANCE", "1e-12")
        )
        self.ucr_audit_ratio = float(
            os.environ.get("UCR_AUDIT_RATIO", "0.5")
        )
        self.ucr_audit_seed_offset = int(
            os.environ.get("UCR_AUDIT_SEED_OFFSET", "510007")
        )
        self.ucr_min_decision_graphs = int(
            os.environ.get("UCR_MIN_DECISION_GRAPHS", "2")
        )
        self.ucr_min_audit_graphs = int(
            os.environ.get("UCR_MIN_AUDIT_GRAPHS", "2")
        )
        self.ucr_decision_max_batches = int(
            os.environ.get("UCR_DECISION_MAX_BATCHES", "0")
        )
        self.ucr_audit_max_batches = int(
            os.environ.get("UCR_AUDIT_MAX_BATCHES", "0")
        )
        self.ucr_temporal_enabled = self._env_bool(
            "UCR_TEMPORAL_ENABLED",
            default=True,
        )
        self.ucr_variance_floor = float(
            os.environ.get("UCR_VARIANCE_FLOOR", "1e-8")
        )
        self.ucr_process_noise = float(
            os.environ.get("UCR_PROCESS_NOISE", "1e-7")
        )
        self.ucr_strict_audit_required = self._env_bool(
            "UCR_STRICT_AUDIT_REQUIRED",
            default=False,
        )
        self._validate_ucr_config()

        self._ucr_history: Dict[str, Dict[str, float]] = {}
        self._ucr_decision_loader_cache = None
        self._ucr_audit_loader_cache = None
        self._ucr_decision_indices: List[int] = []
        self._ucr_audit_indices: List[int] = []
        self._ucr_split_digest = "off"
        self._ucr_split_seed = (
            int(getattr(self.args, "seed", 0))
            + self.ucr_audit_seed_offset
            + int(self.client_id) * 1009
        )
        self._ucr_decision_graph_count = 0
        self._ucr_audit_graph_count = 0
        self._ucr_decision_label_hist: Dict[str, int] = {}
        self._ucr_audit_label_hist: Dict[str, int] = {}
        self._reset_ucr_round_state()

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
        raise ValueError(f"{name} must be boolean")

    def _validate_ucr_config(self) -> None:
        if self.ucr_mode not in {"off", "on"}:
            raise ValueError("UCR_MODE must be off or on")
        if self.ucr_decision_rule not in {"naive", "lcb"}:
            raise ValueError("UCR_DECISION_RULE must be naive or lcb")
        if not 0.0 < self.ucr_alpha < 1.0:
            raise ValueError("UCR_ALPHA must be in (0,1)")
        if self.ucr_gain_margin < 0.0:
            raise ValueError("UCR_GAIN_MARGIN must be non-negative")
        if self.ucr_f1_tolerance < 0.0:
            raise ValueError("UCR_F1_TOLERANCE must be non-negative")
        if not 0.0 < self.ucr_audit_ratio < 1.0:
            raise ValueError("UCR_AUDIT_RATIO must be in (0,1)")
        if self.ucr_min_decision_graphs < 1:
            raise ValueError("UCR_MIN_DECISION_GRAPHS must be positive")
        if self.ucr_min_audit_graphs < 1:
            raise ValueError("UCR_MIN_AUDIT_GRAPHS must be positive")
        if self.ucr_decision_max_batches < 0:
            raise ValueError("UCR_DECISION_MAX_BATCHES must be non-negative")
        if self.ucr_audit_max_batches < 0:
            raise ValueError("UCR_AUDIT_MAX_BATCHES must be non-negative")
        if self.ucr_variance_floor <= 0.0:
            raise ValueError("UCR_VARIANCE_FLOOR must be positive")
        if self.ucr_process_noise < 0.0:
            raise ValueError("UCR_PROCESS_NOISE must be non-negative")
        if self.ucr_mode != "off" and self.gate_eval_source != "calibration":
            raise ValueError(
                "UCR requires SPECTRAL_GATE_EVAL_SOURCE=calibration"
            )

    def _reset_ucr_round_state(self) -> None:
        self._ucr_candidate_rows: List[Dict[str, object]] = []
        self._ucr_selected_gamma = 0.0
        self._ucr_selected_factor = 0.0
        self._ucr_selected_decision_mean = 0.0
        self._ucr_selected_decision_lcb = 0.0
        self._ucr_selected_posterior_mean = 0.0
        self._ucr_selected_audit_mean = 0.0
        self._ucr_selected_audit_lcb = 0.0
        self._ucr_selected_audit_macro_f1_gain = 0.0
        self._ucr_audit_oracle_gamma = 0.0
        self._ucr_audit_oracle_mean = 0.0
        self._ucr_empirical_false_activation = 0
        self._ucr_conservative_false_activation = 0
        self._ucr_empirical_false_closure = 0
        self._ucr_positive_opportunity = 0
        self._ucr_audit_available = 0
        self._ucr_safety_loss = 0.0
        self._ucr_utility_regret = 0.0
        self._ucr_fallback = 1
        self._ucr_accept_reason = "disabled"
        self._ucr_z_value = 0.0
        self._ucr_round = int(self.message_pool.get("round", -1))

    @staticmethod
    def _graph_label(item) -> int:
        label = getattr(item, "y", None)
        if label is None:
            raise ValueError("calibration graph has no y label")
        tensor = torch.as_tensor(label).reshape(-1)
        if tensor.numel() != 1:
            raise ValueError(
                "UCR expects one graph-level label per dataset item"
            )
        return int(tensor[0].item())

    @staticmethod
    def _histogram(labels: Sequence[int]) -> Dict[str, int]:
        output: Dict[str, int] = {}
        for label in labels:
            key = str(int(label))
            output[key] = output.get(key, 0) + 1
        return output

    def _split_gate_loader(self, gate_loader):
        if self._ucr_decision_loader_cache is not None:
            return (
                self._ucr_decision_loader_cache,
                self._ucr_audit_loader_cache,
            )

        dataset = getattr(gate_loader, "dataset", None)
        if dataset is None:
            raise RuntimeError("gate loader exposes no dataset")
        total = int(len(dataset))
        if total < 2:
            raise RuntimeError("UCR calibration subset has fewer than 2 graphs")

        labels = [
            self._graph_label(dataset[index])
            for index in range(total)
        ]
        grouped: Dict[int, List[int]] = {}
        for index, label in enumerate(labels):
            grouped.setdefault(int(label), []).append(int(index))

        rng = random.Random(self._ucr_split_seed)
        decision: List[int] = []
        audit: List[int] = []
        singleton: List[int] = []
        for label in sorted(grouped):
            indices = list(grouped[label])
            rng.shuffle(indices)
            if len(indices) < 2:
                singleton.extend(indices)
                continue
            audit_count = int(round(len(indices) * self.ucr_audit_ratio))
            audit_count = max(1, min(len(indices) - 1, audit_count))
            audit.extend(indices[:audit_count])
            decision.extend(indices[audit_count:])

        for index in singleton:
            if len(audit) < len(decision):
                audit.append(index)
            else:
                decision.append(index)

        minimum_total = (
            self.ucr_min_decision_graphs
            + self.ucr_min_audit_graphs
        )
        if total >= minimum_total and (
            len(decision) < self.ucr_min_decision_graphs
            or len(audit) < self.ucr_min_audit_graphs
        ):
            all_indices = list(range(total))
            rng.shuffle(all_indices)
            audit_count = int(round(total * self.ucr_audit_ratio))
            audit_count = max(
                self.ucr_min_audit_graphs,
                min(
                    total - self.ucr_min_decision_graphs,
                    audit_count,
                ),
            )
            audit = all_indices[:audit_count]
            decision = all_indices[audit_count:]

        decision = sorted(set(decision))
        audit = sorted(set(audit))
        if set(decision).intersection(audit):
            raise RuntimeError("UCR decision/audit split overlaps")
        if sorted(decision + audit) != list(range(total)):
            raise RuntimeError("UCR decision/audit split is not exhaustive")

        batch_size = int(getattr(self.args, "batch_size", 32))
        self._ucr_decision_loader_cache = DataLoader(
            Subset(dataset, decision),
            batch_size=batch_size,
            shuffle=False,
        )
        self._ucr_audit_loader_cache = DataLoader(
            Subset(dataset, audit),
            batch_size=batch_size,
            shuffle=False,
        )
        self._ucr_decision_indices = decision
        self._ucr_audit_indices = audit
        self._ucr_decision_graph_count = len(decision)
        self._ucr_audit_graph_count = len(audit)
        self._ucr_decision_label_hist = self._histogram(
            [labels[index] for index in decision]
        )
        self._ucr_audit_label_hist = self._histogram(
            [labels[index] for index in audit]
        )
        payload = {
            "seed": self._ucr_split_seed,
            "decision": decision,
            "audit": audit,
        }
        self._ucr_split_digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return (
            self._ucr_decision_loader_cache,
            self._ucr_audit_loader_cache,
        )

    @torch.no_grad()
    def _ucr_evaluate(
        self,
        loader,
        *,
        gamma: float,
        max_batches: int,
    ) -> Dict[str, object]:
        if loader is None:
            return {
                "losses": torch.empty(0),
                "labels": torch.empty(0, dtype=torch.long),
                "predictions": torch.empty(0, dtype=torch.long),
                "loss": 0.0,
                "macro_f1": 0.0,
                "accuracy": 0.0,
                "graph_count": 0,
            }
        model = self.task.model
        previous_training = bool(model.training)
        previous_gate = float(model.spectral_gate())
        losses_all: List[torch.Tensor] = []
        labels_all: List[torch.Tensor] = []
        predictions_all: List[torch.Tensor] = []
        model.eval()
        model.set_spectral_gate(float(gamma))
        try:
            for batch in self._limited_batches(loader, max_batches):
                batch = self._batch_to_device(batch)
                labels = batch.y.reshape(-1).long()
                _, logits = model(batch)
                losses = F.cross_entropy(
                    logits,
                    labels,
                    reduction="none",
                )
                predictions = torch.argmax(logits, dim=-1).reshape(-1)
                losses_all.append(losses.detach().cpu())
                labels_all.append(labels.detach().cpu())
                predictions_all.append(predictions.detach().cpu())
        finally:
            model.set_spectral_gate(previous_gate)
            model.train(previous_training)

        if not losses_all:
            return {
                "losses": torch.empty(0),
                "labels": torch.empty(0, dtype=torch.long),
                "predictions": torch.empty(0, dtype=torch.long),
                "loss": 0.0,
                "macro_f1": 0.0,
                "accuracy": 0.0,
                "graph_count": 0,
            }
        losses = torch.cat(losses_all)
        labels = torch.cat(labels_all)
        predictions = torch.cat(predictions_all)
        return {
            "losses": losses,
            "labels": labels,
            "predictions": predictions,
            "loss": float(losses.mean().item()),
            "macro_f1": float(self._macro_f1(labels, predictions)),
            "accuracy": float(
                (labels == predictions).float().mean().item()
            ),
            "graph_count": int(labels.numel()),
        }

    def _candidate_key(self, gamma: float) -> str:
        return f"{float(gamma):.15g}"

    def _build_candidate_record(
        self,
        *,
        factor: float,
        gamma: float,
        base: Mapping[str, object],
        candidate: Mapping[str, object],
        z_value: float,
    ) -> Dict[str, object]:
        stats = paired_gain_statistics(
            base["losses"],
            candidate["losses"],
            z_value=z_value,
        )
        temporal = variance_adaptive_update(
            stats.mean,
            stats.se,
            self._ucr_history.get(self._candidate_key(gamma)),
            variance_floor=self.ucr_variance_floor,
            process_noise=self.ucr_process_noise,
            enabled=self.ucr_temporal_enabled,
        )
        self._ucr_history[self._candidate_key(gamma)] = {
            "mean": float(temporal.posterior_mean),
            "variance": float(temporal.posterior_variance),
            "count": float(temporal.count),
        }
        record: Dict[str, object] = {
            "round": int(self._ucr_round),
            "client_id": int(self.client_id),
            "factor": float(factor),
            "gamma": float(gamma),
            "base_loss": float(base["loss"]),
            "candidate_loss": float(candidate["loss"]),
            "base_macro_f1": float(base["macro_f1"]),
            "candidate_macro_f1": float(candidate["macro_f1"]),
            "macro_f1_gain": float(
                candidate["macro_f1"] - base["macro_f1"]
            ),
            "accuracy": float(candidate["accuracy"]),
            **stats.as_dict(),
            **temporal.as_dict(),
        }
        return record

    def _audit_candidates(
        self,
        audit_loader,
        candidate_records: List[Dict[str, object]],
        *,
        positive_candidate_count: int,
    ) -> None:
        audit_available = bool(
            audit_loader is not None
            and self._ucr_audit_graph_count >= self.ucr_min_audit_graphs
        )
        self._ucr_audit_available = int(audit_available)
        if not audit_available:
            for record in candidate_records:
                record.update(
                    {
                        "audit_available": 0,
                        "audit_n": 0.0,
                        "audit_mean_gain": 0.0,
                        "audit_lcb_gain": -math.inf,
                        "audit_macro_f1": 0.0,
                        "audit_macro_f1_gain": 0.0,
                    }
                )
            return

        audit_z = bonferroni_one_sided_z(
            self.ucr_alpha,
            max(1, positive_candidate_count),
        )
        base = self._ucr_evaluate(
            audit_loader,
            gamma=0.0,
            max_batches=self.ucr_audit_max_batches,
        )
        for record in candidate_records:
            gamma = float(record["gamma"])
            candidate = self._ucr_evaluate(
                audit_loader,
                gamma=gamma,
                max_batches=self.ucr_audit_max_batches,
            )
            stats = paired_gain_statistics(
                base["losses"],
                candidate["losses"],
                z_value=audit_z,
            )
            record.update(
                {
                    "audit_available": 1,
                    "audit_base_loss": float(base["loss"]),
                    "audit_candidate_loss": float(candidate["loss"]),
                    "audit_base_macro_f1": float(base["macro_f1"]),
                    "audit_macro_f1": float(candidate["macro_f1"]),
                    "audit_macro_f1_gain": float(
                        candidate["macro_f1"] - base["macro_f1"]
                    ),
                    **{
                        f"audit_{key}": value
                        for key, value in stats.as_dict().items()
                    },
                }
            )

    def _finalize_audit(
        self,
        candidate_records: List[Dict[str, object]],
        selected: Optional[Mapping[str, object]],
    ) -> None:
        selected_gamma = 0.0 if selected is None else float(selected["gamma"])
        selected_record = next(
            (
                row
                for row in candidate_records
                if abs(float(row["gamma"]) - selected_gamma) < 1e-12
            ),
            None,
        )
        audit_available = bool(
            selected_record is not None
            and int(selected_record.get("audit_available", 0)) == 1
        )
        if not audit_available:
            return

        positive_audit = [
            row
            for row in candidate_records
            if float(row["gamma"]) > 0.0
            and int(row.get("audit_available", 0)) == 1
            and float(row.get("audit_macro_f1", 0.0))
            + self.ucr_f1_tolerance
            >= float(row.get("audit_base_macro_f1", 0.0))
        ]
        oracle = max(
            positive_audit,
            key=lambda row: (
                float(row.get("audit_mean_gain", -math.inf)),
                -float(row["gamma"]),
            ),
            default=None,
        )
        oracle_mean = max(
            0.0,
            0.0 if oracle is None else float(oracle["audit_mean_gain"]),
        )
        oracle_gamma = (
            0.0
            if oracle is None or oracle_mean <= 0.0
            else float(oracle["gamma"])
        )
        selected_mean = float(selected_record.get("audit_mean_gain", 0.0))
        selected_lcb = float(selected_record.get("audit_lcb_gain", -math.inf))
        selected_f1_gain = float(
            selected_record.get("audit_macro_f1_gain", 0.0)
        )
        activated = selected_gamma > 0.0
        opportunity = oracle_mean > self.ucr_gain_margin

        self._ucr_selected_audit_mean = selected_mean
        self._ucr_selected_audit_lcb = selected_lcb
        self._ucr_selected_audit_macro_f1_gain = selected_f1_gain
        self._ucr_audit_oracle_gamma = oracle_gamma
        self._ucr_audit_oracle_mean = oracle_mean
        self._ucr_empirical_false_activation = int(
            activated and selected_mean <= 0.0
        )
        self._ucr_conservative_false_activation = int(
            activated and selected_lcb <= 0.0
        )
        self._ucr_empirical_false_closure = int(
            (not activated) and opportunity
        )
        self._ucr_positive_opportunity = int(opportunity)
        self._ucr_safety_loss = float(max(0.0, -selected_mean))
        self._ucr_utility_regret = float(
            max(0.0, oracle_mean - selected_mean)
        )

    def _run_ucr_spectral_stage(
        self,
        spectral_train_loader,
        decision_loader,
        audit_loader,
    ) -> None:
        self._reset_ucr_round_state()
        self._selected_gamma = 0.0
        self._spectral_accepted = False
        self._spectral_accept_reason = "ucr_disabled"
        self._spectral_train_loss_mean = 0.0
        self._spectral_train_batches = 0
        self._val_base_loss = 0.0
        self._val_best_loss = 0.0
        self._val_loss_relative_gain = 0.0
        self._val_base_macro_f1 = 0.0
        self._val_best_macro_f1 = 0.0
        self._val_macro_f1_gain = 0.0
        self._spectral_candidates = []

        if not self.spectral_enabled:
            self._ucr_accept_reason = "spectral_disabled"
            return

        model = self.task.model
        gamma_cap = float(
            min(self.gamma_max, max(0.0, self._gamma_cap))
        )
        model.set_spectral_gate(0.0)
        if gamma_cap <= 0.0:
            self._ucr_accept_reason = "zero_gamma_cap"
            self._spectral_accept_reason = "zero_gamma_cap"
            return

        if self._ucr_decision_graph_count < self.ucr_min_decision_graphs:
            self._ucr_accept_reason = "insufficient_decision_split"
            self._spectral_accept_reason = self._ucr_accept_reason
            return
        if (
            self.ucr_strict_audit_required
            and self._ucr_audit_graph_count < self.ucr_min_audit_graphs
        ):
            self._ucr_accept_reason = "insufficient_audit_split"
            self._spectral_accept_reason = self._ucr_accept_reason
            return

        parameter_snapshot = self._spectral_parameter_state()
        optimizer_snapshot = copy.deepcopy(
            self._spectral_optimizer.state_dict()
        )
        (
            self._spectral_train_loss_mean,
            self._spectral_train_batches,
        ) = self._train_spectral_readout(
            spectral_train_loader,
            gamma_cap,
        )

        factors: List[Tuple[float, float]] = []
        seen = set()
        for factor in self.gamma_factors:
            gamma = float(gamma_cap * factor)
            key = round(gamma, 15)
            if key in seen:
                continue
            seen.add(key)
            factors.append((float(factor), gamma))
        if not any(gamma <= 0.0 for _, gamma in factors):
            factors.insert(0, (0.0, 0.0))
        positive_count = sum(1 for _, gamma in factors if gamma > 0.0)
        self._ucr_z_value = bonferroni_one_sided_z(
            self.ucr_alpha,
            max(1, positive_count),
        )

        base = self._ucr_evaluate(
            decision_loader,
            gamma=0.0,
            max_batches=self.ucr_decision_max_batches,
        )
        records: List[Dict[str, object]] = []
        for factor, gamma in factors:
            candidate = (
                base
                if gamma <= 0.0
                else self._ucr_evaluate(
                    decision_loader,
                    gamma=gamma,
                    max_batches=self.ucr_decision_max_batches,
                )
            )
            record = self._build_candidate_record(
                factor=factor,
                gamma=gamma,
                base=base,
                candidate=candidate,
                z_value=self._ucr_z_value,
            )
            records.append(record)

        selected = choose_candidate(
            records,
            rule=self.ucr_decision_rule,
            gain_margin=self.ucr_gain_margin,
            f1_tolerance=self.ucr_f1_tolerance,
            min_graphs=self.ucr_min_decision_graphs,
        )
        self._audit_candidates(
            audit_loader,
            records,
            positive_candidate_count=positive_count,
        )

        selected_gamma = 0.0 if selected is None else float(selected["gamma"])
        for record in records:
            record["selected"] = int(
                abs(float(record["gamma"]) - selected_gamma) < 1e-12
            )
            record["decision_rule"] = self.ucr_decision_rule
            record["temporal_enabled"] = int(self.ucr_temporal_enabled)
        self._ucr_candidate_rows = records
        self._spectral_candidates = [
            {
                "factor": float(row["factor"]),
                "gamma": float(row["gamma"]),
                "loss": float(row["candidate_loss"]),
                "macro_f1": float(row["candidate_macro_f1"]),
                "accuracy": float(row["accuracy"]),
                "graph_count": float(row["n"]),
                "mean_gain": float(row["mean_gain"]),
                "lcb_gain": float(row["lcb_gain"]),
                "posterior_mean_gain": float(row["posterior_mean_gain"]),
                "selected": int(row["selected"]),
            }
            for row in records
        ]

        self._val_base_loss = float(base["loss"])
        self._val_base_macro_f1 = float(base["macro_f1"])
        if selected is None:
            self._load_spectral_parameter_state(parameter_snapshot)
            self._spectral_optimizer.load_state_dict(optimizer_snapshot)
            self._selected_gamma = 0.0
            self._spectral_accepted = False
            self._spectral_accept_reason = "ucr_safe_set_empty"
            self._ucr_accept_reason = "safe_set_empty"
            self._val_best_loss = self._val_base_loss
            self._val_best_macro_f1 = self._val_base_macro_f1
            model.set_spectral_gate(0.0)
        else:
            self._selected_gamma = float(selected["gamma"])
            self._spectral_accepted = True
            self._spectral_accept_reason = (
                "ucr_lcb_safe" if self.ucr_decision_rule == "lcb"
                else "ucr_naive_positive"
            )
            self._ucr_accept_reason = self._spectral_accept_reason
            self._ucr_fallback = 0
            self._ucr_selected_gamma = self._selected_gamma
            self._ucr_selected_factor = float(selected["factor"])
            self._ucr_selected_decision_mean = float(selected["mean_gain"])
            self._ucr_selected_decision_lcb = float(selected["lcb_gain"])
            self._ucr_selected_posterior_mean = float(
                selected["posterior_mean_gain"]
            )
            self._val_best_loss = float(selected["candidate_loss"])
            self._val_best_macro_f1 = float(
                selected["candidate_macro_f1"]
            )
            model.set_spectral_gate(self._selected_gamma)

        self._val_loss_relative_gain = float(
            (self._val_base_loss - self._val_best_loss)
            / (abs(self._val_base_loss) + self.sp_eps)
        )
        self._val_macro_f1_gain = float(
            self._val_best_macro_f1 - self._val_base_macro_f1
        )
        self._f1_gain_ema = float(
            self.gain_ema_mu * self._f1_gain_ema
            + (1.0 - self.gain_ema_mu) * self._val_macro_f1_gain
        )
        self._loss_gain_ema = float(
            self.gain_ema_mu * self._loss_gain_ema
            + (1.0 - self.gain_ema_mu) * self._val_loss_relative_gain
        )
        self._finalize_audit(records, selected)

    def execute(self) -> None:
        if self.ucr_mode == "off":
            return super().execute()

        self._load_server_state_and_cap()
        self._received_shared_state = self._shared_state()

        train_loader = self._train_loader()
        probe_loader = self._probe_loader(train_loader)
        if self.spectral_enabled:
            (
                spectral_train_loader,
                gate_evaluation_loader,
            ) = self._spectral_protocol_loaders(
                train_loader,
                probe_loader,
            )
            decision_loader, audit_loader = self._split_gate_loader(
                gate_evaluation_loader
            )
        else:
            spectral_train_loader = probe_loader
            decision_loader = probe_loader
            audit_loader = None
            self._spectral_eval_split = "disabled"
            self._spectral_train_graph_count = int(
                len(self._source_dataset(train_loader))
            )
            self._calibration_graph_count = 0
            self._calibration_split_digest = "disabled"

        self._probe_before = self._probe(probe_loader)
        if self.spectral_enabled:
            self._set_training_scope(spectral_only=False)
            self.task.model.set_spectral_gate(0.0)
        self.task.train()
        self._probe_after = self._probe(probe_loader)

        self._trained_shared_state = self._shared_state()
        self._update_norm = relative_update_norm(
            self._trained_shared_state,
            self._received_shared_state,
        )
        self._signature = spectral_update_fingerprint(
            self._probe_before,
            self._probe_after,
            eps=self.sp_eps,
            mode=self.sp_signature_mode,
        )
        if int(self._signature.numel()) != self.sp_k:
            raise RuntimeError("Unexpected spectral fingerprint dimension")

        self._load_shared_state(self._received_shared_state)
        self._run_ucr_spectral_stage(
            spectral_train_loader,
            decision_loader,
            audit_loader,
        )

    def send_message(self) -> None:
        super().send_message()
        if self.ucr_mode == "off":
            return
        message = self.message_pool[f"client_{self.client_id}"]
        message.update(
            {
                "ucr_mode": self.ucr_mode,
                "ucr_decision_rule": self.ucr_decision_rule,
                "ucr_temporal_enabled": int(self.ucr_temporal_enabled),
                "ucr_round": int(self._ucr_round),
                "ucr_alpha": float(self.ucr_alpha),
                "ucr_bonferroni_z": float(self._ucr_z_value),
                "ucr_gain_margin": float(self.ucr_gain_margin),
                "ucr_selected_gamma": float(self._selected_gamma),
                "ucr_selected_factor": float(self._ucr_selected_factor),
                "ucr_accepted": int(self._spectral_accepted),
                "ucr_fallback": int(self._ucr_fallback),
                "ucr_accept_reason": str(self._ucr_accept_reason),
                "ucr_selected_decision_mean_gain": float(
                    self._ucr_selected_decision_mean
                ),
                "ucr_selected_decision_lcb_gain": float(
                    self._ucr_selected_decision_lcb
                ),
                "ucr_selected_posterior_mean_gain": float(
                    self._ucr_selected_posterior_mean
                ),
                "ucr_selected_audit_mean_gain": float(
                    self._ucr_selected_audit_mean
                ),
                "ucr_selected_audit_lcb_gain": float(
                    self._ucr_selected_audit_lcb
                ),
                "ucr_selected_audit_macro_f1_gain": float(
                    self._ucr_selected_audit_macro_f1_gain
                ),
                "ucr_audit_oracle_gamma": float(
                    self._ucr_audit_oracle_gamma
                ),
                "ucr_audit_oracle_mean_gain": float(
                    self._ucr_audit_oracle_mean
                ),
                "ucr_empirical_false_activation": int(
                    self._ucr_empirical_false_activation
                ),
                "ucr_conservative_false_activation": int(
                    self._ucr_conservative_false_activation
                ),
                "ucr_empirical_false_closure": int(
                    self._ucr_empirical_false_closure
                ),
                "ucr_positive_opportunity": int(
                    self._ucr_positive_opportunity
                ),
                "ucr_audit_available": int(self._ucr_audit_available),
                "ucr_safety_loss": float(self._ucr_safety_loss),
                "ucr_utility_regret": float(self._ucr_utility_regret),
                "ucr_split_seed": int(self._ucr_split_seed),
                "ucr_split_digest": str(self._ucr_split_digest),
                "ucr_decision_graph_count": int(
                    self._ucr_decision_graph_count
                ),
                "ucr_audit_graph_count": int(
                    self._ucr_audit_graph_count
                ),
                "ucr_decision_label_hist": dict(
                    self._ucr_decision_label_hist
                ),
                "ucr_audit_label_hist": dict(
                    self._ucr_audit_label_hist
                ),
                "ucr_candidate_rows": list(self._ucr_candidate_rows),
            }
        )
        # UCR is a local decision protocol. Diagnostics are not deployed
        # communication and are deliberately excluded from num_upload_params.


__all__ = ["HyTGSPGINUCRClient"]
