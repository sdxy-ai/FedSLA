from __future__ import annotations

import copy
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.utils import clone_state
from openfgl.flcore.hytg_sp_gin_sos.model import (
    GraphSparseOrderSpectralGIN,
    upgrade_model_to_sos,
)
from openfgl.flcore.hytg_sp_gin_sos.utils import (
    active_count,
    all_binary_masks,
    candidate_objective,
    id_to_mask,
    mask_bits,
    mask_to_id,
)


class HyTGSPGINSOSClient(HyTGSPGINClient):
    """Sparse Order-Selective client.

    Stage A is inherited unchanged. Stage B trains the complete private
    low-rank spectral response. Stage C jointly selects a binary order mask
    and gamma on the disjoint calibration subset. In audit mode the deployed
    model remains the full parent readout while all 16 masks are cross-fitted.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)
        self.sos_mode = str(os.environ.get("SOS_MODE", "off")).strip().lower()
        self.sos_policy = str(
            os.environ.get("SOS_POLICY", "client_sparse")
        ).strip().lower()
        self.sos_mask_penalty = float(
            os.environ.get("SOS_MASK_PENALTY", "0.0001")
        )
        self.sos_practical_epsilon = float(
            os.environ.get("SOS_PRACTICAL_EPSILON", "0.0001")
        )
        self.sos_max_active_orders = int(
            os.environ.get("SOS_MAX_ACTIVE_ORDERS", "-1")
        )
        self.sos_allow_empty = bool(int(os.environ.get("SOS_ALLOW_EMPTY", "1")))
        self.sos_crossfit = bool(int(os.environ.get("SOS_CROSSFIT", "1")))
        self.sos_crossfit_min_graphs = int(
            os.environ.get("SOS_CROSSFIT_MIN_GRAPHS", "4")
        )
        self.sos_audit_start_round = int(
            os.environ.get("SOS_AUDIT_START_ROUND", "5")
        )
        self.sos_audit_every = int(os.environ.get("SOS_AUDIT_EVERY", "5"))
        self.sos_global_mask_id = int(os.environ.get("SOS_GLOBAL_MASK_ID", "-1"))
        self._validate_sos_config()

        self._sos_round = 0
        self._sos_candidate_rows: List[Dict[str, object]] = []
        self._sos_crossfit_rows: List[Dict[str, object]] = []
        self._sos_selection_rows: List[Dict[str, object]] = []

        if self.spectral_enabled:
            upgraded = upgrade_model_to_sos(self.task.model)
            self.task.load_custom_model(upgraded)
            spectral_parameters = [
                parameter
                for name, parameter in upgraded.named_parameters()
                if name.startswith(self.SPECTRAL_PREFIX)
            ]
            self._spectral_optimizer = torch.optim.Adam(
                spectral_parameters,
                lr=self.spectral_lr,
                weight_decay=self.spectral_weight_decay,
            )
            self.shared_parameter_names = tuple(
                name
                for name, _ in upgraded.named_parameters()
                if name.startswith(self.SHARED_PREFIX)
            )
            self.private_parameter_names = tuple(
                name
                for name, _ in upgraded.named_parameters()
                if name not in self.shared_parameter_names
            )
            self._received_shared_state = self._shared_state()
            self._trained_shared_state = clone_state(self._received_shared_state)

    def _validate_sos_config(self) -> None:
        if self.sos_mode not in {"off", "audit", "select"}:
            raise ValueError("SOS_MODE must be off, audit, or select")
        if self.sos_policy not in {
            "off",
            "full",
            "client_gate",
            "global_sparse",
            "client_sparse",
        }:
            raise ValueError(
                "SOS_POLICY must be off, full, client_gate, global_sparse, "
                "or client_sparse"
            )
        if self.sos_mask_penalty < 0.0:
            raise ValueError("SOS_MASK_PENALTY must be non-negative")
        if self.sos_practical_epsilon < 0.0:
            raise ValueError("SOS_PRACTICAL_EPSILON must be non-negative")
        if self.sos_crossfit_min_graphs < 4:
            raise ValueError("SOS_CROSSFIT_MIN_GRAPHS must be at least 4")
        if self.sos_audit_start_round < 0 or self.sos_audit_every < 1:
            raise ValueError("Invalid SOS audit schedule")

    @property
    def _sos_model(self) -> GraphSparseOrderSpectralGIN:
        model = self.task.model
        if not isinstance(model, GraphSparseOrderSpectralGIN):
            raise TypeError("SOS client does not own GraphSparseOrderSpectralGIN")
        return model

    def _should_log_audit(self) -> bool:
        return (
            self.sos_mode in {"audit", "select"}
            and self._sos_round >= self.sos_audit_start_round
            and self._sos_round % self.sos_audit_every == 0
        )

    def _policy_masks(self) -> List[Tuple[int, ...]]:
        order_count = self._sos_model.order_count
        empty = tuple(0 for _ in range(order_count))
        full = tuple(1 for _ in range(order_count))
        if self.sos_policy == "off":
            return [empty]
        if self.sos_policy == "full":
            return [empty, full]
        if self.sos_policy == "client_gate":
            return [empty, full]
        if self.sos_policy == "global_sparse":
            if not 0 <= self.sos_global_mask_id < (1 << order_count):
                raise ValueError(
                    "SOS_GLOBAL_MASK_ID must be provided for global_sparse"
                )
            fixed = id_to_mask(self.sos_global_mask_id, order_count)
            return list(dict.fromkeys([empty, fixed]))

        masks = all_binary_masks(order_count)
        if not self.sos_allow_empty:
            masks = [mask for mask in masks if active_count(mask) > 0]
        if self.sos_max_active_orders >= 0:
            masks = [
                mask
                for mask in masks
                if active_count(mask) <= self.sos_max_active_orders
                or active_count(mask) == order_count
            ]
        return masks

    def _audit_masks(self) -> List[Tuple[int, ...]]:
        return all_binary_masks(self._sos_model.order_count)

    def _gamma_candidates(self, gamma_cap: float) -> List[Tuple[float, float]]:
        values: List[Tuple[float, float]] = []
        seen = set()
        for factor in self.gamma_factors:
            gamma = float(gamma_cap * factor)
            key = round(gamma, 15)
            if key in seen:
                continue
            seen.add(key)
            values.append((float(factor), gamma))
        return values

    def _evaluate_candidate(
        self,
        loader,
        mask: Sequence[int],
        gamma: float,
        max_batches: int,
    ) -> Dict[str, float]:
        model = self._sos_model
        previous_mask = model.order_mask().tolist()
        try:
            model.set_order_mask(mask)
            return self._evaluate_metrics(loader, gamma=gamma, max_batches=max_batches)
        finally:
            model.set_order_mask(previous_mask)

    def _candidate_table(
        self,
        loader,
        masks: Sequence[Sequence[int]],
        gamma_cap: float,
        split_name: str,
        max_batches: int,
        log_rows: bool,
    ) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        order_count = self._sos_model.order_count
        for mask in masks:
            mask = tuple(int(value) for value in mask)
            count = active_count(mask)
            for factor, gamma in self._gamma_candidates(gamma_cap):
                if count == 0 and gamma > 0.0:
                    continue
                if count > 0 and gamma <= 0.0:
                    continue
                metrics = self._evaluate_candidate(
                    loader, mask, gamma, max_batches=max_batches
                )
                row: Dict[str, object] = {
                    "round": int(self._sos_round),
                    "client_id": int(self.client_id),
                    "split": str(split_name),
                    "mask_id": int(mask_to_id(mask)),
                    "mask_bits": mask_bits(mask),
                    "active_orders": int(count),
                    "factor": float(factor),
                    "gamma": float(gamma),
                    "loss": float(metrics["loss"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "accuracy": float(metrics["accuracy"]),
                    "graph_count": float(metrics["graph_count"]),
                    "objective": candidate_objective(
                        float(metrics["loss"]),
                        count,
                        order_count,
                        self.sos_mask_penalty,
                    ),
                }
                rows.append(row)
                if log_rows:
                    self._sos_candidate_rows.append(dict(row))
        return rows

    @staticmethod
    def _select_best(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        valid = [row for row in rows if float(row.get("graph_count", 0.0)) > 0]
        if not valid:
            raise RuntimeError("SOS candidate table contains no valid candidate")
        return dict(
            min(
                valid,
                key=lambda row: (
                    float(row["objective"]),
                    -float(row["macro_f1"]),
                    int(row["active_orders"]),
                    float(row["gamma"]),
                    int(row["mask_id"]),
                ),
            )
        )

    @staticmethod
    def _find_candidate(
        rows: Sequence[Mapping[str, object]],
        mask_id: int,
        gamma: float,
    ) -> Dict[str, object]:
        candidates = [
            row
            for row in rows
            if int(row["mask_id"]) == int(mask_id)
            and abs(float(row["gamma"]) - float(gamma)) <= 1e-12
        ]
        if not candidates:
            raise RuntimeError(
                f"Missing candidate mask={mask_id}, gamma={gamma}"
            )
        return dict(candidates[0])

    def _full_best(self, rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        full_id = (1 << self._sos_model.order_count) - 1
        return self._select_best(
            [row for row in rows if int(row["mask_id"]) == full_id]
        )

    def _off_candidate(self, rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        return self._select_best(
            [row for row in rows if int(row["mask_id"]) == 0]
        )

    def _crossfit_loaders(self, loader):
        if not self.sos_crossfit:
            return None
        dataset = getattr(loader, "dataset", None)
        if dataset is None or len(dataset) < self.sos_crossfit_min_graphs:
            return None

        labels = [self._dataset_label(dataset, index) for index in range(len(dataset))]
        groups: Dict[int, List[int]] = {}
        for index, label in enumerate(labels):
            groups.setdefault(int(label), []).append(int(index))
        fold_a: List[int] = []
        fold_b: List[int] = []
        generator = torch.Generator()
        generator.manual_seed(
            int(self._calibration_split_seed) + 700001 + int(self._sos_round)
        )
        for label in sorted(groups):
            indices = groups[label]
            permutation = torch.randperm(len(indices), generator=generator).tolist()
            shuffled = [indices[position] for position in permutation]
            for offset, index in enumerate(shuffled):
                (fold_a if offset % 2 == 0 else fold_b).append(index)
        if not fold_a or not fold_b:
            return None

        def build(indices: Sequence[int], seed_offset: int):
            local_generator = torch.Generator()
            local_generator.manual_seed(
                int(self._calibration_split_seed) + seed_offset + self._sos_round
            )
            return DataLoader(
                Subset(dataset, sorted(int(index) for index in indices)),
                batch_size=int(self.args.batch_size),
                shuffle=False,
                num_workers=0,
                drop_last=False,
                generator=local_generator,
            )

        return build(fold_a, 710001), build(fold_b, 720001)

    def _run_crossfit_audit(
        self,
        loader,
        gamma_cap: float,
        max_batches: int,
    ) -> None:
        loaders = self._crossfit_loaders(loader)
        if loaders is None:
            return
        fold_a, fold_b = loaders
        masks = self._audit_masks()
        tables = {
            "fold_a": self._candidate_table(
                fold_a, masks, gamma_cap, "fold_a", max_batches, True
            ),
            "fold_b": self._candidate_table(
                fold_b, masks, gamma_cap, "fold_b", max_batches, True
            ),
        }
        for select_name, eval_name in (("fold_a", "fold_b"), ("fold_b", "fold_a")):
            selected = self._select_best(tables[select_name])
            evaluated = self._find_candidate(
                tables[eval_name], int(selected["mask_id"]), float(selected["gamma"])
            )
            full = self._full_best(tables[eval_name])
            off = self._off_candidate(tables[eval_name])
            self._sos_crossfit_rows.append(
                {
                    "round": int(self._sos_round),
                    "client_id": int(self.client_id),
                    "selection_fold": select_name,
                    "evaluation_fold": eval_name,
                    "selected_mask_id": int(selected["mask_id"]),
                    "selected_mask_bits": str(selected["mask_bits"]),
                    "selected_active_orders": int(selected["active_orders"]),
                    "selected_gamma": float(selected["gamma"]),
                    "selection_objective": float(selected["objective"]),
                    "eval_selected_loss": float(evaluated["loss"]),
                    "eval_selected_macro_f1": float(evaluated["macro_f1"]),
                    "eval_full_loss": float(full["loss"]),
                    "eval_full_macro_f1": float(full["macro_f1"]),
                    "eval_off_loss": float(off["loss"]),
                    "eval_off_macro_f1": float(off["macro_f1"]),
                    "loss_gain_vs_full": float(full["loss"]) - float(evaluated["loss"]),
                    "macro_f1_gain_vs_full": float(evaluated["macro_f1"])
                    - float(full["macro_f1"]),
                    "loss_gain_vs_off": float(off["loss"]) - float(evaluated["loss"]),
                    "graph_count": float(evaluated["graph_count"]),
                }
            )

    def _run_spectral_stage(self, spectral_train_loader, gate_evaluation_loader) -> None:
        if self.sos_mode == "off":
            return super()._run_spectral_stage(
                spectral_train_loader, gate_evaluation_loader
            )

        self._selected_gamma = 0.0
        self._spectral_accepted = False
        self._spectral_accept_reason = "sos_disabled"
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
            return

        model = self._sos_model
        gamma_cap = float(min(self.gamma_max, max(0.0, self._gamma_cap)))
        model.set_order_mask([1] * model.order_count)
        model.set_spectral_gate(0.0)
        if gamma_cap <= 0.0:
            self._spectral_accept_reason = "zero_gamma_cap"
            self._f1_gain_ema *= self.gain_ema_mu
            self._loss_gain_ema *= self.gain_ema_mu
            return

        parameter_snapshot = self._spectral_parameter_state()
        optimizer_snapshot = copy.deepcopy(self._spectral_optimizer.state_dict())
        (
            self._spectral_train_loss_mean,
            self._spectral_train_batches,
        ) = self._train_spectral_readout(spectral_train_loader, gamma_cap)

        max_batches = (
            self.calibration_max_batches
            if self.gate_eval_source == "calibration"
            else self.spectral_val_max_batches
        )

        if self._should_log_audit():
            self._run_crossfit_audit(
                gate_evaluation_loader,
                gamma_cap=gamma_cap,
                max_batches=max_batches,
            )

        deploy_policy = "full" if self.sos_mode == "audit" else self.sos_policy
        original_policy = self.sos_policy
        try:
            self.sos_policy = deploy_policy
            deploy_masks = self._policy_masks()
        finally:
            self.sos_policy = original_policy

        deploy_rows = self._candidate_table(
            gate_evaluation_loader,
            deploy_masks,
            gamma_cap,
            "full_calibration",
            max_batches,
            self._should_log_audit(),
        )
        selected = self._select_best(deploy_rows)
        off = self._off_candidate(deploy_rows)
        full_rows = self._candidate_table(
            gate_evaluation_loader,
            [tuple(1 for _ in range(model.order_count))],
            gamma_cap,
            "full_reference",
            max_batches,
            False,
        )
        full = self._full_best(full_rows)

        self._val_base_loss = float(off["loss"])
        self._val_base_macro_f1 = float(off["macro_f1"])
        self._val_best_loss = float(selected["loss"])
        self._val_best_macro_f1 = float(selected["macro_f1"])
        self._val_loss_relative_gain = (
            (self._val_base_loss - self._val_best_loss)
            / max(abs(self._val_base_loss), 1e-12)
        )
        self._val_macro_f1_gain = (
            self._val_best_macro_f1 - self._val_base_macro_f1
        )
        absolute_loss_gain = self._val_base_loss - self._val_best_loss
        self._f1_gain_ema = (
            self.gain_ema_mu * self._f1_gain_ema
            + (1.0 - self.gain_ema_mu) * self._val_macro_f1_gain
        )
        self._loss_gain_ema = (
            self.gain_ema_mu * self._loss_gain_ema
            + (1.0 - self.gain_ema_mu) * absolute_loss_gain
        )

        active = int(selected["active_orders"])
        gamma = float(selected["gamma"])
        accept_f1 = self._val_macro_f1_gain >= self.f1_margin
        accept_loss = (
            self._val_macro_f1_gain >= -self.f1_tolerance
            and absolute_loss_gain >= self.loss_margin
        )
        accepted = bool(active > 0 and gamma > 0.0 and (accept_f1 or accept_loss))

        if accepted:
            model.set_order_mask_id(int(selected["mask_id"]))
            model.set_spectral_gate(gamma)
            self._selected_gamma = gamma
            self._spectral_accepted = True
            self._spectral_accept_reason = (
                "sos_f1" if accept_f1 else "sos_loss"
            )
        else:
            self._load_spectral_parameter_state(parameter_snapshot)
            self._spectral_optimizer.load_state_dict(optimizer_snapshot)
            model.set_order_mask_id(0)
            model.set_spectral_gate(0.0)
            self._selected_gamma = 0.0
            self._spectral_accepted = False
            self._spectral_accept_reason = "sos_rejected"

        self._spectral_candidates = [
            {
                "factor": float(row["factor"]),
                "gamma": float(row["gamma"]),
                "loss": float(row["loss"]),
                "macro_f1": float(row["macro_f1"]),
                "accuracy": float(row["accuracy"]),
                "graph_count": float(row["graph_count"]),
                "mask_id": float(row["mask_id"]),
                "active_orders": float(row["active_orders"]),
            }
            for row in deploy_rows
        ]

        self._sos_selection_rows.append(
            {
                "round": int(self._sos_round),
                "client_id": int(self.client_id),
                "mode": self.sos_mode,
                "policy": deploy_policy,
                "selected_mask_id": int(selected["mask_id"]),
                "selected_mask_bits": str(selected["mask_bits"]),
                "selected_active_orders": int(selected["active_orders"]),
                "selected_gamma_before_acceptance": float(selected["gamma"]),
                "deployed_mask_id": int(model.order_mask_id()),
                "deployed_mask_bits": model.order_mask_bits(),
                "deployed_active_orders": int(model.active_order_count()),
                "deployed_gamma": float(self._selected_gamma),
                "accepted": int(self._spectral_accepted),
                "accept_reason": self._spectral_accept_reason,
                "base_loss": float(off["loss"]),
                "full_loss": float(full["loss"]),
                "selected_loss": float(selected["loss"]),
                "selected_loss_gain_vs_full": float(full["loss"])
                - float(selected["loss"]),
                "selected_loss_gain_vs_off": float(off["loss"])
                - float(selected["loss"]),
                "base_macro_f1": float(off["macro_f1"]),
                "full_macro_f1": float(full["macro_f1"]),
                "selected_macro_f1": float(selected["macro_f1"]),
                "selected_macro_f1_gain_vs_full": float(selected["macro_f1"])
                - float(full["macro_f1"]),
                "mask_penalty": float(self.sos_mask_penalty),
                "practical_epsilon": float(self.sos_practical_epsilon),
                "graph_count": float(selected["graph_count"]),
            }
        )

    def execute(self) -> None:
        self._sos_round = int(
            self.message_pool.get("server", {}).get("round", 0)
        ) + 1
        self._sos_candidate_rows = []
        self._sos_crossfit_rows = []
        self._sos_selection_rows = []
        super().execute()

    def send_message(self) -> None:
        super().send_message()
        if self.sos_mode == "off":
            return
        message = self.message_pool[f"client_{self.client_id}"]
        model = self._sos_model
        message.update(
            {
                "sos_mode": self.sos_mode,
                "sos_policy": self.sos_policy,
                "sos_mask_id": int(model.order_mask_id()),
                "sos_mask_bits": model.order_mask_bits(),
                "sos_active_orders": int(model.active_order_count()),
                "sos_candidate_rows": list(self._sos_candidate_rows),
                "sos_crossfit_rows": list(self._sos_crossfit_rows),
                "sos_selection_rows": list(self._sos_selection_rows),
                "sos_deployed_extra_upload_params": 0,
            }
        )


__all__ = ["HyTGSPGINSOSClient"]
