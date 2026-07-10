import math

import torch
import torch.nn.functional as F

from openfgl.flcore.base import BaseClient
from openfgl.utils.metrics import compute_supervised_metrics


class FedSLAClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)

        self.adapter_epochs = int(getattr(args, "adapter_epochs", 1))
        self.global_epochs = int(getattr(args, "global_epochs", 5))
        self.lr = float(getattr(args, "local_lr", 0.001))
        self.adapter_reg = float(getattr(args, "adapter_reg", 1e-4))
        self.upload_adapter = bool(getattr(args, "upload_adapter", False))
        self.local_head = bool(getattr(args, "local_head", False))

        # Safe-FedSLA / FedSLA-Gate
        self.safe_adapter = bool(getattr(args, "safe_adapter", False))
        self.adapter_scale_candidates = self._parse_candidates(
            getattr(args, "adapter_scale_candidates", "0,0.1,0.25,0.5,1.0")
        )
        self.adapter_warmup_rounds = int(getattr(args, "adapter_warmup_rounds", 0))
        self.adapter_gate_metric = str(
            getattr(args, "adapter_gate_metric", "accuracy")
        ).lower()

        # Fixed FedSLA uses gamma=1. Safe FedSLA starts from gamma=0.
        self.selected_adapter_scale = 0.0 if self.safe_adapter else 1.0
        self.selected_adapter_score = None

        self._separate_params()
        self._set_adapter_scale(self.selected_adapter_scale)

    @staticmethod
    def _parse_candidates(value):
        if isinstance(value, str):
            candidates = [
                float(x.strip())
                for x in value.split(",")
                if x.strip() != ""
            ]
        elif isinstance(value, (list, tuple)):
            candidates = [float(x) for x in value]
        else:
            raise ValueError(f"Unsupported adapter_scale_candidates: {value}")

        if len(candidates) == 0:
            candidates = [0.0, 0.1, 0.25, 0.5, 1.0]

        candidates = sorted(set(candidates))

        for gamma in candidates:
            if gamma < 0.0 or gamma > 1.0:
                raise ValueError(
                    f"adapter_scale candidate must be in [0, 1], got {gamma}"
                )

        # Important: ensure 0 exists so the method can safely degenerate.
        if 0.0 not in candidates:
            candidates = [0.0] + candidates

        return candidates

    def _separate_params(self):
        self.global_params = []
        self.local_params = []

        for name, param in self.task.model.named_parameters():
            is_adapter = name.endswith(".A") or name.endswith(".B")
            is_local_head = self.local_head and name.startswith("fc.")

            if is_adapter or is_local_head:
                self.local_params.append(param)
            else:
                self.global_params.append(param)

    def _set_adapter_scale(self, scale: float):
        self.selected_adapter_scale = float(scale)

        if hasattr(self.task.model, "set_adapter_scale"):
            self.task.model.set_adapter_scale(float(scale))

    def _loss(self, logits, y, include_adapter_reg=True):
        loss = F.cross_entropy(logits, y)

        if (
            include_adapter_reg
            and self.adapter_reg > 0
            and hasattr(self.task.model, "adapter_regularization")
        ):
            loss = loss + self.adapter_reg * self.task.model.adapter_regularization()

        return loss

    def _set_trainable(self, train_local: bool):
        for p in self.global_params:
            p.requires_grad = not train_local

        for p in self.local_params:
            p.requires_grad = train_local

    def _restore_trainable(self):
        for p in self.task.model.parameters():
            p.requires_grad = True

    def _build_optimizer(self):
        params = list(filter(lambda p: p.requires_grad, self.task.model.parameters()))
        if len(params) == 0:
            return None
        return torch.optim.Adam(params, lr=self.lr)

    def _train_epochs(
        self,
        train_loader,
        epochs: int,
        train_local: bool,
        adapter_scale: float,
        include_adapter_reg: bool,
    ):
        if epochs <= 0:
            return

        self._set_adapter_scale(adapter_scale)
        self._set_trainable(train_local=train_local)

        optimizer = self._build_optimizer()
        if optimizer is None:
            return

        self.task.model.train()

        for _ in range(epochs):
            for batch in train_loader:
                batch = batch.to(self.device)

                optimizer.zero_grad()
                _, logits = self.task.model(batch)
                loss = self._loss(
                    logits,
                    batch.y,
                    include_adapter_reg=include_adapter_reg,
                )
                loss.backward()
                optimizer.step()

    @torch.no_grad()
    def _evaluate_loader_metric(self, loader, metric: str):
        self.task.model.eval()

        logits_list = []
        label_list = []

        for batch in loader:
            batch = batch.to(self.device)
            _, logits = self.task.model(batch)
            logits_list.append(logits.detach())
            label_list.append(batch.y.detach())

        if len(logits_list) == 0:
            return -math.inf

        logits_all = torch.cat(logits_list, dim=0)
        labels_all = torch.cat(label_list, dim=0)

        metric = metric.lower()
        result = compute_supervised_metrics(
            metrics=[metric],
            logits=logits_all,
            labels=labels_all,
            suffix="val",
        )

        key = f"{metric}_val"
        if key not in result:
            raise ValueError(
                f"Unsupported adapter_gate_metric={metric}. "
                f"Available metrics should be supported by openfgl.utils.metrics."
            )

        return float(result[key])

    def _select_best_adapter_scale(self):
        """
        Validation-guided client-specific gate selection.

        Tie-breaking rule:
            candidates are sorted increasingly, and we only update when score is
            strictly better. Therefore smaller gamma wins under equal validation score.
        """
        val_loader = self.task.processed_data.get(
            "val_dataloader",
            self.task.splitted_data["val_dataloader"],
        )

        best_gamma = 0.0
        best_score = -math.inf

        for gamma in self.adapter_scale_candidates:
            self._set_adapter_scale(gamma)
            score = self._evaluate_loader_metric(
                loader=val_loader,
                metric=self.adapter_gate_metric,
            )

            if score > best_score + 1e-12:
                best_score = score
                best_gamma = gamma

        self.selected_adapter_score = best_score
        self._set_adapter_scale(best_gamma)

        return best_gamma, best_score

    def _load_server_global_state_if_needed(self):
        server_msg = self.message_pool.get("server", {})

        if server_msg.get("round", 0) > 0:
            global_state = self._get_server_global_state(server_msg)
            if global_state and len(global_state) > 0:
                self.task.model.load_global_state_dict(global_state)

    def _execute_fixed_adapter(self):
        """
        Original FedSLA behavior:
            1. train Adapter/local params with gamma=1
            2. train global params with gamma=1
        """
        train_loader = self.task.processed_data["train_dataloader"]

        self._set_adapter_scale(1.0)

        # Stage 1: train local Adapter / local head.
        if self.adapter_epochs > 0 and len(self.local_params) > 0:
            self._train_epochs(
                train_loader=train_loader,
                epochs=self.adapter_epochs,
                train_local=True,
                adapter_scale=1.0,
                include_adapter_reg=True,
            )

        # Stage 2: train global parameters.
        if self.global_epochs > 0:
            self._train_epochs(
                train_loader=train_loader,
                epochs=self.global_epochs,
                train_local=False,
                adapter_scale=1.0,
                include_adapter_reg=False,
            )

        self._set_adapter_scale(1.0)

    def _execute_safe_adapter(self):
        """
        Safe-FedSLA / FedSLA-Gate.

        Stage 1:
            adapter_scale=0
            freeze A/B
            train shared spectral trunk and shared classification part

        Stage 2:
            freeze global parameters
            train local A/B Adapter
            select client-specific gamma on validation set
        """
        current_round = int(self.message_pool.get("round", 0))
        train_loader = self.task.processed_data["train_dataloader"]

        # Stage 1: global training with Adapter disabled.
        if self.global_epochs > 0:
            self._train_epochs(
                train_loader=train_loader,
                epochs=self.global_epochs,
                train_local=False,
                adapter_scale=0.0,
                include_adapter_reg=False,
            )

        # Warmup: only train global branch, force gamma=0.
        if current_round < self.adapter_warmup_rounds:
            self.selected_adapter_score = None
            self._set_adapter_scale(0.0)
            return

        # Stage 2: local safe personalization.
        if self.adapter_epochs > 0 and len(self.local_params) > 0:
            self._train_epochs(
                train_loader=train_loader,
                epochs=self.adapter_epochs,
                train_local=True,
                adapter_scale=1.0,
                include_adapter_reg=True,
            )

            self._select_best_adapter_scale()
        else:
            self.selected_adapter_score = None
            self._set_adapter_scale(0.0)

    def execute(self):
        self._load_server_global_state_if_needed()

        if self.safe_adapter:
            self._execute_safe_adapter()
        else:
            self._execute_fixed_adapter()

        self._restore_trainable()

    def send_message(self):
        if self.upload_adapter:
            global_state = self.task.model.state_dict()
        else:
            global_state = self.task.model.global_state_dict()

        upload_keys = list(global_state.keys())
        has_adapter = any(k.endswith((".A", ".B")) for k in upload_keys)

        if (not self.upload_adapter) and has_adapter:
            raise RuntimeError(f"Adapter leaked! Keys: {upload_keys}")

        num_upload_params = sum(v.numel() for v in global_state.values())

        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "global_state": global_state,
            "num_upload_params": num_upload_params,
            "adapter_gate": float(self.selected_adapter_scale),
            "adapter_gate_score": (
                None
                if self.selected_adapter_score is None
                else float(self.selected_adapter_score)
            ),
            "safe_adapter": bool(self.safe_adapter),
        }

    def _get_server_global_state(self, server_msg):
        """
        Load client-specific global state if SUPA is enabled.
        Fallback to ordinary global_state.
        """
        state_by_client = (
            server_msg.get("global_state_by_client", None)
            or server_msg.get("global_state_dict_by_client", None)
            or {}
        )

        state = None

        if isinstance(state_by_client, dict):
            # message_pool may use int keys or string keys.
            state = state_by_client.get(self.client_id, None)
            if state is None:
                state = state_by_client.get(str(self.client_id), None)

        if state is None:
            state = server_msg.get("global_state", {})

        return state