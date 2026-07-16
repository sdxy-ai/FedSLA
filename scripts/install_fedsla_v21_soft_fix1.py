#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import py_compile
import shutil
from pathlib import Path


ALLOWED_CLIENT_SHA256 = {
    # Audited v2.0/v2.1-compatibility source.
    "2d38bfad9bb556a1d8eeaabc31da01e5ca42c550cf7aff911261d018034a219c",
    # Same Python semantics; one additional blank line.
    "b4f0ab842ba56126663fce17eef9d6e2a84764d16f8af8e6ed2dc8c49ef9ea2a",
}
EXPECTED_SERVER_SHA256 = (
    "6aa7fe78d8228a5376a067545f418a1b0f75faced167ec5051e180010f18e901"
)

SOURCE_PACKAGE = Path("openfgl/flcore/hytg_sp_gin")
TARGET_PACKAGE = Path(
    "openfgl/flcore/hytg_sp_gin_soft_v21"
)
BASIC_UTILS = Path("openfgl/utils/basic_utils.py")

SOURCE_NAMESPACE = "openfgl.flcore.hytg_sp_gin"
TARGET_NAMESPACE = (
    "openfgl.flcore.hytg_sp_gin_soft_v21"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def parse(source: str) -> ast.Module:
    return ast.parse(source)


def find_class(
    source: str,
    class_name: str,
) -> ast.ClassDef:
    tree = parse(source)

    matches = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.ClassDef)
            and node.name == class_name
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one class {class_name}, "
            f"found {len(matches)}"
        )

    return matches[0]


def find_method(
    source: str,
    class_name: str,
    method_name: str,
) -> ast.FunctionDef:
    class_node = find_class(
        source,
        class_name,
    )

    matches = [
        node
        for node in class_node.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == method_name
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {class_name}.{method_name}, "
            f"found {len(matches)}"
        )

    return matches[0]


def replace_method(
    source: str,
    class_name: str,
    method_name: str,
    replacement: str,
) -> str:
    node = find_method(
        source,
        class_name,
        method_name,
    )
    lines = source.splitlines(
        keepends=True,
    )
    lines[
        node.lineno - 1 :
        node.end_lineno
    ] = [
        replacement.rstrip()
        + "\n"
    ]
    output = "".join(lines)
    parse(output)
    return output


def insert_before_method_statement(
    source: str,
    class_name: str,
    method_name: str,
    predicate,
    insertion: str,
) -> str:
    method = find_method(
        source,
        class_name,
        method_name,
    )

    matches = [
        node
        for node in ast.walk(method)
        if predicate(node)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one insertion anchor in "
            f"{class_name}.{method_name}; "
            f"found {len(matches)}"
        )

    anchor = matches[0]
    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        anchor.lineno - 1,
        insertion,
    )
    output = "".join(lines)
    parse(output)
    return output


def insert_before_method_end(
    source: str,
    class_name: str,
    method_name: str,
    insertion: str,
) -> str:
    method = find_method(
        source,
        class_name,
        method_name,
    )
    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        method.end_lineno,
        insertion,
    )
    output = "".join(lines)
    parse(output)
    return output


def insert_before_message_pool_assignment(
    source: str,
    insertion: str,
) -> str:
    method = find_method(
        source,
        "HyTGSPGINClient",
        "send_message",
    )

    matches = []

    for node in ast.walk(method):
        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:
            if not isinstance(
                target,
                ast.Subscript,
            ):
                continue

            value = target.value

            if (
                isinstance(
                    value,
                    ast.Attribute,
                )
                and isinstance(
                    value.value,
                    ast.Name,
                )
                and value.value.id == "self"
                and value.attr
                == "message_pool"
            ):
                matches.append(node)

    if len(matches) != 1:
        raise RuntimeError(
            "Expected one message_pool assignment "
            f"in send_message, found {len(matches)}"
        )

    anchor = matches[0]
    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        anchor.lineno - 1,
        insertion,
    )
    output = "".join(lines)
    parse(output)
    return output


def insert_imports(
    source: str,
) -> str:
    additions = []

    if "\nimport json\n" not in (
        "\n" + source
    ):
        additions.append(
            "import json\n"
        )

    if (
        "from pathlib import Path"
        not in source
    ):
        additions.append(
            "from pathlib import Path\n"
        )

    if not additions:
        return source

    lines = source.splitlines(
        keepends=True,
    )
    position = 0

    for index, line in enumerate(lines):
        if line.startswith(
            "from __future__ import"
        ):
            position = index + 1

    lines.insert(
        position,
        "".join(additions),
    )
    output = "".join(lines)
    parse(output)
    return output


def insert_after_docstring(
    source: str,
    function_name: str,
    insertion: str,
) -> str:
    tree = parse(source)

    functions = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == function_name
        )
    ]

    if len(functions) != 1:
        raise RuntimeError(
            f"Expected one top-level function "
            f"{function_name}"
        )

    function = functions[0]
    line_number = (
        function.body[0].lineno
    )
    first = function.body[0]

    if (
        isinstance(first, ast.Expr)
        and isinstance(
            first.value,
            ast.Constant,
        )
        and isinstance(
            first.value.value,
            str,
        )
    ):
        line_number = (
            first.end_lineno + 1
        )

    lines = source.splitlines(
        keepends=True,
    )
    lines.insert(
        line_number - 1,
        insertion,
    )
    output = "".join(lines)
    parse(output)
    return output


CONFIG_AND_STATE = r'''
        # FedSLA v2.1 soft-gate controls.
        self.soft_tau_f1 = float(
            os.environ.get(
                "SPECTRAL_SOFT_TAU_F1",
                "0.005",
            )
        )
        self.soft_tau_loss = float(
            os.environ.get(
                "SPECTRAL_SOFT_TAU_LOSS",
                "0.01",
            )
        )
        self.soft_loss_weight = float(
            os.environ.get(
                "SPECTRAL_SOFT_LOSS_WEIGHT",
                "0.5",
            )
        )
        self.soft_ema_mu = float(
            os.environ.get(
                "SPECTRAL_SOFT_EMA_MU",
                "0.8",
            )
        )
        self.soft_max_step = float(
            os.environ.get(
                "SPECTRAL_SOFT_MAX_STEP",
                "0.03",
            )
        )
        self.soft_min_gamma = float(
            os.environ.get(
                "SPECTRAL_SOFT_MIN_GAMMA",
                "1e-8",
            )
        )
        self.anchor_lambda = float(
            os.environ.get(
                "SPECTRAL_ANCHOR_LAMBDA",
                "0.001",
            )
        )
        self.anchor_norm_lambda = float(
            os.environ.get(
                "SPECTRAL_ANCHOR_NORM_LAMBDA",
                "0.00001",
            )
        )

        self._soft_previous_gamma = 0.0
        self._soft_previous_gamma_input = 0.0
        self._soft_target_gamma = 0.0
        self._soft_ema_gamma = 0.0
        self._soft_score = 0.0
        self._soft_scale = 0.0
        self._soft_f1_component = 0.0
        self._soft_loss_component = 0.0
        self._soft_step_clipped = False
        self._anchor_penalty_mean = 0.0
        self._anchor_norm_penalty_mean = 0.0
        self._anchor_distance_before = 0.0
        self._anchor_distance_after = 0.0
'''

VALIDATION = r'''
        if self.soft_tau_f1 <= 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_TAU_F1 "
                "must be positive"
            )
        if self.soft_tau_loss <= 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_TAU_LOSS "
                "must be positive"
            )
        if self.soft_loss_weight < 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_LOSS_WEIGHT "
                "must be non-negative"
            )
        if not 0.0 <= self.soft_ema_mu < 1.0:
            raise ValueError(
                "SPECTRAL_SOFT_EMA_MU "
                "must be in [0,1)"
            )
        if self.soft_max_step <= 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_MAX_STEP "
                "must be positive"
            )
        if self.soft_min_gamma < 0.0:
            raise ValueError(
                "SPECTRAL_SOFT_MIN_GAMMA "
                "must be non-negative"
            )
        if self.anchor_lambda < 0.0:
            raise ValueError(
                "SPECTRAL_ANCHOR_LAMBDA "
                "must be non-negative"
            )
        if self.anchor_norm_lambda < 0.0:
            raise ValueError(
                "SPECTRAL_ANCHOR_NORM_LAMBDA "
                "must be non-negative"
            )
'''

HELPER_METHODS = r'''
    @staticmethod
    def _soft_scale_from_score(
        score: float,
    ) -> float:
        value = torch.tensor(
            float(score),
            dtype=torch.float64,
        )
        scale = (
            2.0
            * torch.sigmoid(value)
            - 1.0
        )
        return float(
            torch.clamp(
                scale,
                min=0.0,
                max=1.0,
            ).item()
        )

    @staticmethod
    def _state_distance(
        current: TensorState,
        reference: TensorState,
        eps: float = 1e-12,
    ) -> float:
        numerator = 0.0
        denominator = 0.0

        for name, value in current.items():
            if name not in reference:
                continue

            current_value = (
                value.detach().float()
            )
            reference_value = (
                reference[name]
                .detach()
                .to(
                    device=current_value.device,
                    dtype=current_value.dtype,
                )
            )
            numerator += float(
                torch.sum(
                    (
                        current_value
                        - reference_value
                    ).pow(2)
                ).item()
            )
            denominator += float(
                torch.sum(
                    reference_value.pow(2)
                ).item()
            )

        return float(
            numerator ** 0.5
            / (
                denominator ** 0.5
                + float(eps)
            )
        )
'''

TRAIN_METHOD = r'''
    def _train_spectral_readout(
        self,
        train_loader,
        gamma_cap: float,
        anchor_state: Optional[
            TensorState
        ] = None,
    ) -> Tuple[float, int]:
        if (
            not self.spectral_enabled
            or gamma_cap <= 0.0
            or self.spectral_epochs <= 0
            or self._spectral_optimizer
            is None
        ):
            self._anchor_penalty_mean = 0.0
            self._anchor_norm_penalty_mean = 0.0
            return 0.0, 0

        model = self.task.model
        previous_training = bool(
            model.training
        )
        previous_gate = float(
            model.spectral_gate()
        )

        spectral_named = [
            (
                name,
                parameter,
            )
            for name, parameter
            in model.named_parameters()
            if name.startswith(
                self.SPECTRAL_PREFIX
            )
        ]

        if not spectral_named:
            raise RuntimeError(
                "No spectral parameters "
                "were found"
            )

        total_numel = float(
            sum(
                parameter.numel()
                for _, parameter
                in spectral_named
            )
        )

        self._set_training_scope(
            spectral_only=True
        )
        model.eval()
        model.set_spectral_gate(
            gamma_cap
        )

        loss_sum = 0.0
        anchor_sum = 0.0
        norm_sum = 0.0
        step_count = 0

        try:
            with torch.random.fork_rng(
                devices=list(
                    self._rng_devices()
                ),
                enabled=True,
            ):
                for _ in range(
                    self.spectral_epochs
                ):
                    for batch in self._limited_batches(
                        train_loader,
                        self.spectral_train_max_batches,
                    ):
                        batch = self._batch_to_device(
                            batch
                        )
                        labels = batch.y.reshape(
                            -1
                        )
                        self._spectral_optimizer.zero_grad(
                            set_to_none=True
                        )
                        embedding, logits = model(
                            batch
                        )
                        mask = torch.ones_like(
                            labels,
                            dtype=torch.bool,
                        )
                        task_loss = self.task.loss_fn(
                            embedding,
                            logits,
                            labels,
                            mask,
                        )

                        anchor_penalty = (
                            task_loss.new_zeros(())
                        )
                        norm_penalty = (
                            task_loss.new_zeros(())
                        )

                        for name, parameter in (
                            spectral_named
                        ):
                            norm_penalty = (
                                norm_penalty
                                + torch.sum(
                                    parameter.pow(2)
                                )
                            )

                            if (
                                anchor_state
                                is not None
                                and name
                                in anchor_state
                            ):
                                reference = (
                                    anchor_state[
                                        name
                                    ]
                                    .to(
                                        device=(
                                            parameter.device
                                        ),
                                        dtype=(
                                            parameter.dtype
                                        ),
                                    )
                                )
                                anchor_penalty = (
                                    anchor_penalty
                                    + torch.sum(
                                        (
                                            parameter
                                            - reference
                                        ).pow(2)
                                    )
                                )

                        anchor_penalty = (
                            anchor_penalty
                            / total_numel
                        )
                        norm_penalty = (
                            norm_penalty
                            / total_numel
                        )

                        objective = (
                            task_loss
                            + self.anchor_lambda
                            * anchor_penalty
                            + self.anchor_norm_lambda
                            * norm_penalty
                        )

                        if not torch.isfinite(
                            objective
                        ):
                            raise FloatingPointError(
                                "Non-finite spectral "
                                "objective"
                            )

                        objective.backward()
                        self._spectral_optimizer.step()

                        loss_sum += float(
                            task_loss.item()
                        )
                        anchor_sum += float(
                            anchor_penalty.item()
                        )
                        norm_sum += float(
                            norm_penalty.item()
                        )
                        step_count += 1
        finally:
            self._restore_all_trainable()
            model.set_spectral_gate(
                previous_gate
            )
            model.train(
                previous_training
            )

        self._anchor_penalty_mean = float(
            anchor_sum / step_count
            if step_count > 0
            else 0.0
        )
        self._anchor_norm_penalty_mean = float(
            norm_sum / step_count
            if step_count > 0
            else 0.0
        )

        return (
            loss_sum / step_count
            if step_count > 0
            else 0.0,
            step_count,
        )
'''

RUN_METHOD = r'''
    def _run_spectral_stage(
        self,
        spectral_train_loader,
        gate_evaluation_loader,
    ) -> None:
        self._selected_gamma = 0.0
        self._spectral_accepted = False
        self._spectral_accept_reason = (
            "disabled"
        )
        self._spectral_train_loss_mean = 0.0
        self._spectral_train_batches = 0
        self._val_base_loss = 0.0
        self._val_best_loss = 0.0
        self._val_loss_relative_gain = 0.0
        self._val_base_macro_f1 = 0.0
        self._val_best_macro_f1 = 0.0
        self._val_macro_f1_gain = 0.0
        self._spectral_candidates = []

        self._soft_target_gamma = 0.0
        self._soft_ema_gamma = 0.0
        self._soft_score = 0.0
        self._soft_scale = 0.0
        self._soft_f1_component = 0.0
        self._soft_loss_component = 0.0
        self._soft_step_clipped = False
        self._anchor_penalty_mean = 0.0
        self._anchor_norm_penalty_mean = 0.0
        self._anchor_distance_before = 0.0
        self._anchor_distance_after = 0.0

        if not self.spectral_enabled:
            self._soft_previous_gamma = 0.0
            return

        model = self.task.model
        gamma_cap = float(
            min(
                self.gamma_max,
                max(
                    0.0,
                    self._gamma_cap,
                ),
            )
        )
        model.set_spectral_gate(0.0)

        previous_gamma = float(
            min(
                gamma_cap,
                max(
                    0.0,
                    self._soft_previous_gamma,
                ),
            )
        )
        self._soft_previous_gamma_input = float(
            previous_gamma
        )

        if gamma_cap <= 0.0:
            self._spectral_accept_reason = (
                "zero_gamma_cap"
            )
            self._soft_previous_gamma = 0.0
            self._f1_gain_ema *= (
                self.gain_ema_mu
            )
            self._loss_gain_ema *= (
                self.gain_ema_mu
            )
            return

        parameter_snapshot = (
            self._spectral_parameter_state()
        )
        optimizer_snapshot = (
            copy.deepcopy(
                self._spectral_optimizer
                .state_dict()
            )
        )

        self._anchor_distance_before = (
            self._state_distance(
                parameter_snapshot,
                parameter_snapshot,
                eps=self.sp_eps,
            )
        )

        try:
            (
                self._spectral_train_loss_mean,
                self._spectral_train_batches,
            ) = self._train_spectral_readout(
                spectral_train_loader,
                gamma_cap,
                anchor_state=(
                    parameter_snapshot
                ),
            )

            trained_state = (
                self._spectral_parameter_state()
            )
            self._anchor_distance_after = (
                self._state_distance(
                    trained_state,
                    parameter_snapshot,
                    eps=self.sp_eps,
                )
            )

            gate_eval_max_batches = (
                self.calibration_max_batches
                if self.gate_eval_source
                == "calibration"
                else self.spectral_val_max_batches
            )

            base_metrics = (
                self._evaluate_metrics(
                    gate_evaluation_loader,
                    gamma=0.0,
                    max_batches=(
                        gate_eval_max_batches
                    ),
                )
            )
            full_metrics = (
                self._evaluate_metrics(
                    gate_evaluation_loader,
                    gamma=gamma_cap,
                    max_batches=(
                        gate_eval_max_batches
                    ),
                )
            )

            self._val_base_loss = float(
                base_metrics["loss"]
            )
            self._val_base_macro_f1 = float(
                base_metrics["macro_f1"]
            )

            full_loss_gain = float(
                (
                    self._val_base_loss
                    - float(
                        full_metrics["loss"]
                    )
                )
                / (
                    abs(
                        self._val_base_loss
                    )
                    + self.sp_eps
                )
            )
            full_f1_gain = float(
                float(
                    full_metrics[
                        "macro_f1"
                    ]
                )
                - self._val_base_macro_f1
            )

            self._soft_f1_component = float(
                full_f1_gain
                / self.soft_tau_f1
            )
            self._soft_loss_component = float(
                self.soft_loss_weight
                * full_loss_gain
                / self.soft_tau_loss
            )
            self._soft_score = float(
                self._soft_f1_component
                + self._soft_loss_component
            )
            self._soft_scale = (
                self._soft_scale_from_score(
                    self._soft_score
                )
            )
            self._soft_target_gamma = float(
                gamma_cap
                * self._soft_scale
            )
            self._soft_ema_gamma = float(
                self.soft_ema_mu
                * previous_gamma
                + (
                    1.0
                    - self.soft_ema_mu
                )
                * self._soft_target_gamma
            )

            lower = float(
                max(
                    0.0,
                    previous_gamma
                    - self.soft_max_step,
                )
            )
            upper = float(
                min(
                    gamma_cap,
                    previous_gamma
                    + self.soft_max_step,
                )
            )
            selected_gamma = float(
                min(
                    upper,
                    max(
                        lower,
                        self._soft_ema_gamma,
                    ),
                )
            )
            self._soft_step_clipped = bool(
                abs(
                    selected_gamma
                    - self._soft_ema_gamma
                )
                > 1e-15
            )

            if (
                selected_gamma
                < self.soft_min_gamma
            ):
                selected_gamma = 0.0

            selected_metrics = (
                base_metrics
                if selected_gamma <= 0.0
                else self._evaluate_metrics(
                    gate_evaluation_loader,
                    gamma=selected_gamma,
                    max_batches=(
                        gate_eval_max_batches
                    ),
                )
            )

            values_to_check = [
                self._soft_score,
                self._soft_scale,
                self._soft_target_gamma,
                self._soft_ema_gamma,
                selected_gamma,
                float(
                    selected_metrics[
                        "loss"
                    ]
                ),
                float(
                    selected_metrics[
                        "macro_f1"
                    ]
                ),
            ]

            if not all(
                torch.isfinite(
                    torch.tensor(
                        value,
                        dtype=torch.float64,
                    )
                ).item()
                for value in values_to_check
            ):
                raise FloatingPointError(
                    "Non-finite soft-gate "
                    "diagnostic"
                )

            self._selected_gamma = float(
                selected_gamma
            )
            self._soft_previous_gamma = float(
                selected_gamma
            )
            self._spectral_accepted = bool(
                selected_gamma
                > self.soft_min_gamma
            )

            if self._spectral_accepted:
                self._spectral_accept_reason = (
                    "soft_positive_score"
                    if self._soft_target_gamma
                    > 0.0
                    else "ema_memory"
                )
            else:
                self._spectral_accept_reason = (
                    "soft_zero"
                )

            self._val_best_loss = float(
                selected_metrics["loss"]
            )
            self._val_best_macro_f1 = float(
                selected_metrics[
                    "macro_f1"
                ]
            )
            self._val_loss_relative_gain = float(
                (
                    self._val_base_loss
                    - self._val_best_loss
                )
                / (
                    abs(
                        self._val_base_loss
                    )
                    + self.sp_eps
                )
            )
            self._val_macro_f1_gain = float(
                self._val_best_macro_f1
                - self._val_base_macro_f1
            )

            self._f1_gain_ema = float(
                self.gain_ema_mu
                * self._f1_gain_ema
                + (
                    1.0
                    - self.gain_ema_mu
                )
                * self._val_macro_f1_gain
            )
            self._loss_gain_ema = float(
                self.gain_ema_mu
                * self._loss_gain_ema
                + (
                    1.0
                    - self.gain_ema_mu
                )
                * self._val_loss_relative_gain
            )

            self._spectral_candidates = [
                {
                    "kind": "base",
                    "factor": 0.0,
                    "gamma": 0.0,
                    "loss": float(
                        base_metrics["loss"]
                    ),
                    "macro_f1": float(
                        base_metrics[
                            "macro_f1"
                        ]
                    ),
                    "accuracy": float(
                        base_metrics[
                            "accuracy"
                        ]
                    ),
                    "graph_count": float(
                        base_metrics[
                            "graph_count"
                        ]
                    ),
                },
                {
                    "kind": "full_cap_probe",
                    "factor": 1.0,
                    "gamma": float(
                        gamma_cap
                    ),
                    "loss": float(
                        full_metrics["loss"]
                    ),
                    "macro_f1": float(
                        full_metrics[
                            "macro_f1"
                        ]
                    ),
                    "accuracy": float(
                        full_metrics[
                            "accuracy"
                        ]
                    ),
                    "graph_count": float(
                        full_metrics[
                            "graph_count"
                        ]
                    ),
                },
                {
                    "kind": "soft_selected",
                    "factor": float(
                        selected_gamma
                        / (
                            gamma_cap
                            + self.sp_eps
                        )
                    ),
                    "gamma": float(
                        selected_gamma
                    ),
                    "loss": float(
                        selected_metrics[
                            "loss"
                        ]
                    ),
                    "macro_f1": float(
                        selected_metrics[
                            "macro_f1"
                        ]
                    ),
                    "accuracy": float(
                        selected_metrics[
                            "accuracy"
                        ]
                    ),
                    "graph_count": float(
                        selected_metrics[
                            "graph_count"
                        ]
                    ),
                },
            ]

            model.set_spectral_gate(
                self._selected_gamma
            )
        except Exception:
            self._load_spectral_parameter_state(
                parameter_snapshot
            )
            self._spectral_optimizer.load_state_dict(
                optimizer_snapshot
            )
            self._soft_previous_gamma = 0.0
            self._selected_gamma = 0.0
            self._spectral_accepted = False
            self._spectral_accept_reason = (
                "soft_nonfinite_rollback"
            )
            model.set_spectral_gate(0.0)
            raise
'''

SEND_AUDIT = r'''
        audit_record = {
            "round": int(
                self.message_pool.get(
                    "round",
                    -1,
                )
            ),
            "client_id": int(
                self.client_id
            ),
            "gate_eval_source": str(
                self.gate_eval_source
            ),
            "gamma_cap": float(
                self._gamma_cap
            ),
            "previous_gamma": float(
                self._soft_previous_gamma_input
            ),
            "target_gamma": float(
                self._soft_target_gamma
            ),
            "ema_gamma": float(
                self._soft_ema_gamma
            ),
            "selected_gamma": float(
                self._selected_gamma
            ),
            "soft_score": float(
                self._soft_score
            ),
            "soft_scale": float(
                self._soft_scale
            ),
            "f1_component": float(
                self._soft_f1_component
            ),
            "loss_component": float(
                self._soft_loss_component
            ),
            "step_clipped": int(
                self._soft_step_clipped
            ),
            "anchor_lambda": float(
                self.anchor_lambda
            ),
            "anchor_norm_lambda": float(
                self.anchor_norm_lambda
            ),
            "anchor_penalty_mean": float(
                self._anchor_penalty_mean
            ),
            "anchor_norm_penalty_mean": float(
                self._anchor_norm_penalty_mean
            ),
            "anchor_distance_before": float(
                self._anchor_distance_before
            ),
            "anchor_distance_after": float(
                self._anchor_distance_after
            ),
            "selected_val_macro_f1_gain": float(
                self._val_macro_f1_gain
            ),
            "selected_val_loss_gain": float(
                self._val_loss_relative_gain
            ),
            "accepted": int(
                self._spectral_accepted
            ),
            "accept_reason": str(
                self._spectral_accept_reason
            ),
            "spectral_parameter_count": int(
                spectral_parameter_count
            ),
        }

        result_root = Path(
            getattr(
                self.args,
                "result_root",
                "./results",
            )
        )
        experiment_name = str(
            getattr(
                self.args,
                "exp_name",
                "hytg_sp_gin_soft_v21",
            )
        )
        seed = getattr(
            self.args,
            "seed",
            None,
        )

        if seed is not None:
            suffix = f"_seed_{seed}"

            if not experiment_name.endswith(
                suffix
            ):
                experiment_name = (
                    experiment_name
                    + suffix
                )

        audit_dir = (
            result_root
            / experiment_name
        )
        audit_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        audit_path = (
            audit_dir
            / "soft_gate_audit.jsonl"
        )

        with audit_path.open(
            "a",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(
                    audit_record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

'''

CLIENT_DISPATCH = r'''
    if args.fl_algorithm == "hytg_sp_gin_soft_v21":
        from openfgl.flcore.hytg_sp_gin_soft_v21.client import (
            HyTGSPGINClient,
        )
        return HyTGSPGINClient(
            args,
            client_id,
            data,
            data_dir,
            message_pool,
            device,
        )

'''

SERVER_DISPATCH = r'''
    if args.fl_algorithm == "hytg_sp_gin_soft_v21":
        from openfgl.flcore.hytg_sp_gin_soft_v21.server import (
            HyTGSPGINServer,
        )
        return HyTGSPGINServer(
            args,
            global_data,
            data_dir,
            message_pool,
            device,
        )

'''


def is_validate_call(
    node: ast.AST,
) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(
            node.value,
            ast.Call,
        )
        and isinstance(
            node.value.func,
            ast.Attribute,
        )
        and isinstance(
            node.value.func.value,
            ast.Name,
        )
        and node.value.func.value.id
        == "self"
        and node.value.func.attr
        == "_validate_config"
    )


def patch_client(
    path: Path,
) -> None:
    source = path.read_text(
        encoding="utf-8"
    )
    source = insert_imports(source)

    source = insert_before_method_statement(
        source,
        "HyTGSPGINClient",
        "__init__",
        is_validate_call,
        CONFIG_AND_STATE,
    )

    source = insert_before_method_end(
        source,
        "HyTGSPGINClient",
        "_validate_config",
        VALIDATION,
    )

    parse_gamma = find_method(
        source,
        "HyTGSPGINClient",
        "_parse_gamma_factors",
    )
    lines = source.splitlines(
        keepends=True,
    )
    insertion_line = min(
        [
            decorator.lineno
            for decorator
            in parse_gamma.decorator_list
        ]
        + [
            parse_gamma.lineno,
        ]
    )
    lines.insert(
        insertion_line - 1,
        HELPER_METHODS.rstrip()
        + "\n\n",
    )
    source = "".join(lines)
    parse(source)

    source = replace_method(
        source,
        "HyTGSPGINClient",
        "_train_spectral_readout",
        TRAIN_METHOD,
    )
    source = replace_method(
        source,
        "HyTGSPGINClient",
        "_run_spectral_stage",
        RUN_METHOD,
    )
    source = insert_before_message_pool_assignment(
        source,
        SEND_AUDIT,
    )

    path.write_text(
        source,
        encoding="utf-8",
    )


def patch_basic_utils(
    path: Path,
) -> None:
    source = path.read_text(
        encoding="utf-8"
    )
    token = (
        'args.fl_algorithm == '
        '"hytg_sp_gin_soft_v21"'
    )

    if token in source:
        print(
            "[ALREADY REGISTERED]",
            path,
        )
        return

    source = insert_after_docstring(
        source,
        "load_client",
        CLIENT_DISPATCH,
    )
    source = insert_after_docstring(
        source,
        "load_server",
        SERVER_DISPATCH,
    )
    path.write_text(
        source,
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    source_package = (
        repo / SOURCE_PACKAGE
    )
    target_package = (
        repo / TARGET_PACKAGE
    )
    basic_utils = (
        repo / BASIC_UTILS
    )

    required = [
        source_package / "client.py",
        source_package / "server.py",
        source_package / "model.py",
        source_package / "probe.py",
        source_package / "utils.py",
        basic_utils,
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                path
            )

    client_hash = sha256(
        source_package / "client.py"
    )
    server_hash = sha256(
        source_package / "server.py"
    )

    if (
        client_hash
        not in ALLOWED_CLIENT_SHA256
    ):
        raise RuntimeError(
            "Unsupported HyTG client source.\n"
            f"actual={client_hash}\n"
            "Expected the audited v2.0/"
            "v2.1-compatibility client."
        )

    if (
        server_hash
        != EXPECTED_SERVER_SHA256
    ):
        raise RuntimeError(
            "Unsupported HyTG server source.\n"
            f"actual={server_hash}\n"
            f"expected={EXPECTED_SERVER_SHA256}"
        )

    if target_package.exists():
        if not args.force:
            raise RuntimeError(
                f"{target_package} exists. "
                "Use --force to rebuild."
            )

        backup = (
            target_package.with_name(
                target_package.name
                + ".before_rebuild"
            )
        )

        if backup.exists():
            shutil.rmtree(
                backup
            )

        shutil.move(
            target_package,
            backup,
        )
        print(
            "[BACKUP PACKAGE]",
            backup,
        )

    shutil.copytree(
        source_package,
        target_package,
    )

    for path in target_package.rglob(
        "*.py"
    ):
        source = path.read_text(
            encoding="utf-8"
        )
        source = source.replace(
            SOURCE_NAMESPACE,
            TARGET_NAMESPACE,
        )
        path.write_text(
            source,
            encoding="utf-8",
        )

    patch_client(
        target_package / "client.py"
    )

    init_path = (
        target_package / "__init__.py"
    )
    init_path.write_text(
        "from openfgl.flcore."
        "hytg_sp_gin_soft_v21.client "
        "import HyTGSPGINClient\n"
        "from openfgl.flcore."
        "hytg_sp_gin_soft_v21.server "
        "import HyTGSPGINServer\n\n"
        "__all__ = ["
        "'HyTGSPGINClient', "
        "'HyTGSPGINServer'"
        "]\n",
        encoding="utf-8",
    )

    backup_basic = basic_utils.with_name(
        basic_utils.name
        + ".before_hytg_soft_v21"
    )

    if not backup_basic.exists():
        shutil.copy2(
            basic_utils,
            backup_basic,
        )
        print(
            "[BACKUP]",
            backup_basic,
        )

    patch_basic_utils(
        basic_utils
    )

    compile_paths = list(
        target_package.rglob(
            "*.py"
        )
    ) + [
        basic_utils,
    ]

    for path in compile_paths:
        py_compile.compile(
            str(path),
            doraise=True,
        )
        print(
            "[COMPILE PASS]",
            path,
        )

    provenance = (
        target_package
        / "soft_v21_provenance.txt"
    )
    provenance.write_text(
        f"source_client_sha256={client_hash}\n"
        f"source_server_sha256={server_hash}\n"
        "algorithm=hytg_sp_gin_soft_v21\n"
        "aggregation=endpoint_sample_weighted\n"
        "private_spectral_parameters=unchanged\n",
        encoding="utf-8",
    )

    print(
        "[SOURCE CLIENT SHA256]",
        client_hash,
    )
    print(
        "[SOURCE SERVER SHA256]",
        server_hash,
    )
    print(
        "[OK] Registered "
        "--algorithm "
        "hytg_sp_gin_soft_v21"
    )


if __name__ == "__main__":
    main()