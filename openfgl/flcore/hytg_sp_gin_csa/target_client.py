from __future__ import annotations

import copy
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch_geometric.loader import DataLoader

from openfgl.flcore.hytg_sp_gin.client import HyTGSPGINClient
from openfgl.flcore.hytg_sp_gin.utils import clone_state
from openfgl.flcore.hytg_sp_gin_csa.descriptor import (
    DatasetSpectralDescriptor,
    compute_dataset_descriptor,
)
from openfgl.flcore.hytg_sp_gin_csa.utils import (
    average_response,
    load_response_matrix,
    metric_value,
    parse_csv_floats,
    random_response_matrix,
    standardized_distances,
    zero_response_matrix,
)


class HyTGSPGINCSATargetClient(HyTGSPGINClient):
    """One-round unseen-domain target adaptation audit."""

    VALID_ARMS = {
        "global_head",
        "oracle_adapter",
        "zero_adapter",
        "random_adapter",
        "average_adapter",
        "nearest_adapter",
        "oracle_source",
    }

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
        self.csa_arm = str(
            os.environ.get("CSA_ARM", "global_head")
        ).strip().lower()
        if self.csa_arm not in self.VALID_ARMS:
            raise ValueError(
                f"CSA_ARM must be one of {sorted(self.VALID_ARMS)}"
            )
        self.csa_holdout = str(
            os.environ.get("CSA_HOLDOUT", "")
        ).strip()
        self.csa_shots_raw = str(
            os.environ.get("CSA_SHOTS", "all")
        ).strip().lower()
        self.csa_base_epochs = int(
            os.environ.get("CSA_BASE_EPOCHS", "30")
        )
        self.csa_adapter_epochs = int(
            os.environ.get("CSA_ADAPTER_EPOCHS", "5")
        )
        self.csa_base_lr = float(
            os.environ.get("CSA_BASE_LR", "0.001")
        )
        self.csa_adapter_lr = float(
            os.environ.get("CSA_ADAPTER_LR", "0.005")
        )
        self.csa_fixed_gamma = float(
            os.environ.get("CSA_FIXED_GAMMA", "0.2")
        )
        self.csa_use_val_gamma = bool(
            int(os.environ.get("CSA_USE_VAL_GAMMA", "0"))
        )
        self.csa_gamma_candidates = parse_csv_floats(
            os.environ.get(
                "CSA_GAMMA_CANDIDATES",
                "0,0.05,0.1,0.2",
            )
        )
        self.csa_response_key = str(
            os.environ.get(
                "CSA_RESPONSE_KEY",
                "trained_response",
            )
        ).strip()
        self.csa_descriptor_k = int(
            os.environ.get("CSA_DESCRIPTOR_K", "7")
        )
        self.csa_descriptor_max_graphs = int(
            os.environ.get("CSA_DESCRIPTOR_MAX_GRAPHS", "0")
        )
        self.csa_support_seed_offset = int(
            os.environ.get(
                "CSA_SUPPORT_SEED_OFFSET",
                "730001",
            )
        )
        self.csa_train_head_during_adapter = bool(
            int(
                os.environ.get(
                    "CSA_TRAIN_HEAD_DURING_ADAPTER",
                    "0",
                )
            )
        )
        self.csa_freeze_transfer = bool(
            int(os.environ.get("CSA_FREEZE_TRANSFER", "0"))
        )
        self.csa_random_response_std = float(
            os.environ.get(
                "CSA_RANDOM_RESPONSE_STD",
                "0.02",
            )
        )
        self.csa_max_batches = int(
            os.environ.get("CSA_MAX_BATCHES", "0")
        )
        self._validate_csa_config()

        self._csa_row: Dict[str, object] = {}
        self._csa_support_graph_count = 0
        self._csa_support_label_hist: Dict[str, int] = {}
        self._csa_selected_source = ""
        self._csa_selected_source_id = -1
        self._csa_nearest_source = ""
        self._csa_nearest_source_id = -1
        self._csa_nearest_distance = float("nan")

    def _validate_csa_config(self) -> None:
        if self.csa_shots_raw != "all":
            shots = int(self.csa_shots_raw)
            if shots < 1:
                raise ValueError("CSA_SHOTS must be all or positive")
        if self.csa_base_epochs < 0:
            raise ValueError("CSA_BASE_EPOCHS must be non-negative")
        if self.csa_adapter_epochs < 0:
            raise ValueError("CSA_ADAPTER_EPOCHS must be non-negative")
        if self.csa_base_lr <= 0.0 or self.csa_adapter_lr <= 0.0:
            raise ValueError("CSA learning rates must be positive")
        if not 0.0 <= self.csa_fixed_gamma <= 1.0:
            raise ValueError("CSA_FIXED_GAMMA must be in [0,1]")
        if any(not 0.0 <= value <= 1.0 for value in self.csa_gamma_candidates):
            raise ValueError("CSA gamma candidates must be in [0,1]")
        if self.csa_descriptor_k < 2:
            raise ValueError("CSA_DESCRIPTOR_K must be at least two")
        if self.csa_max_batches < 0:
            raise ValueError("CSA_MAX_BATCHES must be non-negative")

    def _target_dataset_name(self) -> str:
        datasets = getattr(self.args, "dataset", [])
        if isinstance(datasets, (list, tuple)) and datasets:
            return str(datasets[0])
        return str(datasets)

    def _support_loader(self, train_loader):
        dataset = self._source_dataset(train_loader)
        graph_count = int(len(dataset))
        labels = [
            self._dataset_label(dataset, index)
            for index in range(graph_count)
        ]
        by_class: Dict[int, List[int]] = {}
        for index, label in enumerate(labels):
            by_class.setdefault(int(label), []).append(int(index))

        if self.csa_shots_raw == "all":
            selected = list(range(graph_count))
        else:
            shots = int(self.csa_shots_raw)
            generator = torch.Generator()
            generator.manual_seed(
                int(getattr(self.args, "seed", 0))
                + self.csa_support_seed_offset
            )
            selected = []
            for label in sorted(by_class):
                values = by_class[label]
                permutation = torch.randperm(
                    len(values),
                    generator=generator,
                ).tolist()
                take = min(shots, len(values))
                selected.extend(
                    values[position]
                    for position in permutation[:take]
                )
            selected = sorted(int(value) for value in selected)

        if not selected:
            raise RuntimeError("Cold-start support set is empty")

        histogram: Dict[str, int] = {}
        for index in selected:
            key = str(labels[index])
            histogram[key] = histogram.get(key, 0) + 1
        self._csa_support_graph_count = int(len(selected))
        self._csa_support_label_hist = histogram

        generator = torch.Generator()
        generator.manual_seed(
            int(getattr(self.args, "seed", 0))
            + self.csa_support_seed_offset
            + 1
        )
        subset = torch.utils.data.Subset(dataset, selected)
        return DataLoader(
            subset,
            batch_size=int(self.args.batch_size),
            shuffle=True,
            num_workers=0,
            drop_last=False,
            generator=generator,
        )

    def _set_scope(
        self,
        *,
        train_base_private: bool = False,
        train_spectral: bool = False,
    ) -> List[torch.nn.Parameter]:
        parameters: List[torch.nn.Parameter] = []
        for name, parameter in self.task.model.named_parameters():
            is_shared = name.startswith(self.SHARED_PREFIX)
            is_spectral = name.startswith(self.SPECTRAL_PREFIX)
            if train_spectral:
                enabled = is_spectral or (
                    self.csa_train_head_during_adapter
                    and not is_shared
                    and not is_spectral
                )
            elif train_base_private:
                enabled = not is_shared and not is_spectral
            else:
                enabled = False
            parameter.requires_grad_(enabled)
            if enabled:
                parameters.append(parameter)
        return parameters

    def _train_loader_epochs(
        self,
        loader,
        epochs: int,
        optimizer: torch.optim.Optimizer,
        gamma: float,
    ) -> Tuple[float, int]:
        if epochs <= 0:
            return 0.0, 0
        model = self.task.model
        model.train()
        model.set_spectral_gate(float(gamma))
        loss_sum = 0.0
        steps = 0
        for _ in range(int(epochs)):
            for batch_index, batch in enumerate(loader):
                if (
                    self.csa_max_batches > 0
                    and batch_index >= self.csa_max_batches
                ):
                    break
                batch = self._batch_to_device(batch)
                labels = batch.y.reshape(-1)
                optimizer.zero_grad(set_to_none=True)
                embedding, logits = model(batch)
                mask = torch.ones_like(
                    labels,
                    dtype=torch.bool,
                )
                loss = self.task.loss_fn(
                    embedding,
                    logits,
                    labels,
                    mask,
                )
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item())
                steps += 1
        return (
            loss_sum / steps if steps else 0.0,
            int(steps),
        )

    def _task_metrics(self, gamma: float) -> Dict[str, float]:
        self.task.model.set_spectral_gate(float(gamma))
        result = self.task.evaluate(mute=True)
        output: Dict[str, float] = {}
        for split in ("train", "val", "test"):
            for metric in ("accuracy", "macro_f1"):
                output[f"{split}_{metric}"] = metric_value(
                    result,
                    metric,
                    split,
                )
        for split in ("train", "val", "test"):
            key = f"loss_{split}"
            value = result.get(key, float("nan"))
            if torch.is_tensor(value):
                value = float(value.detach().cpu().item())
            output[key] = float(value)
        return output

    def _select_gamma(self) -> float:
        if self.csa_arm == "global_head":
            return 0.0
        if not self.csa_use_val_gamma:
            return float(self.csa_fixed_gamma)

        loader = self._val_loader()
        if loader is None:
            return float(self.csa_fixed_gamma)

        candidates = []
        for gamma in sorted(set(self.csa_gamma_candidates)):
            metrics = self._evaluate_metrics(
                loader,
                gamma=float(gamma),
                max_batches=0,
            )
            candidates.append(
                (
                    float(metrics["macro_f1"]),
                    -float(metrics["loss"]),
                    -float(gamma),
                    float(gamma),
                )
            )
        return max(candidates)[-1]

    def _bundle_sources(self, bundle) -> List[Mapping[str, object]]:
        sources = list(bundle.get("sources", []))
        if not sources:
            raise RuntimeError("Source bundle contains no source clients")
        return sources

    def _nearest_source(
        self,
        descriptor: DatasetSpectralDescriptor,
        sources: Sequence[Mapping[str, object]],
    ) -> Tuple[int, float]:
        distances = standardized_distances(
            descriptor.vector,
            [
                torch.as_tensor(
                    source["descriptor"],
                    dtype=torch.float32,
                )
                for source in sources
            ],
        )
        index = int(torch.argmin(distances).item())
        return index, float(distances[index].item())

    def _response_for_arm(
        self,
        descriptor: DatasetSpectralDescriptor,
        sources: Sequence[Mapping[str, object]],
        support_loader,
    ) -> Optional[torch.Tensor]:
        nearest_index, nearest_distance = self._nearest_source(
            descriptor,
            sources,
        )
        nearest = sources[nearest_index]
        self._csa_nearest_source = str(nearest["dataset"])
        self._csa_nearest_source_id = int(
            nearest.get("client_id", nearest_index)
        )
        self._csa_nearest_distance = float(nearest_distance)

        if self.csa_arm in {"global_head", "oracle_adapter", "zero_adapter"}:
            self._csa_selected_source = ""
            self._csa_selected_source_id = -1
            return None

        if self.csa_arm == "random_adapter":
            random_response_matrix(
                self.task.model,
                seed=(
                    int(getattr(self.args, "seed", 0))
                    + self.csa_support_seed_offset
                    + 99
                ),
                std=self.csa_random_response_std,
            )
            self._csa_selected_source = "random"
            self._csa_selected_source_id = -1
            return (
                self.task.model
                .spectral_response_matrix()
                .detach().cpu().clone()
            )

        if self.csa_arm == "average_adapter":
            self._csa_selected_source = "average"
            self._csa_selected_source_id = -1
            return average_response(
                sources,
                key=self.csa_response_key,
            )

        if self.csa_arm == "nearest_adapter":
            self._csa_selected_source = str(
                nearest["dataset"]
            )
            self._csa_selected_source_id = int(
                nearest.get("client_id", nearest_index)
            )
            return torch.as_tensor(
                nearest[self.csa_response_key],
                dtype=torch.float32,
            )

        if self.csa_arm == "oracle_source":
            best = None
            for source_index, source in enumerate(sources):
                response = torch.as_tensor(
                    source[self.csa_response_key],
                    dtype=torch.float32,
                )
                load_response_matrix(
                    self.task.model,
                    response,
                )
                metrics = self._evaluate_metrics(
                    support_loader,
                    gamma=self.csa_fixed_gamma,
                    max_batches=0,
                )
                candidate = (
                    -float(metrics["loss"]),
                    float(metrics["macro_f1"]),
                    -source_index,
                    source_index,
                )
                if best is None or candidate > best:
                    best = candidate
            if best is None:
                raise RuntimeError("Oracle source search failed")
            selected_index = int(best[-1])
            selected = sources[selected_index]
            self._csa_selected_source = str(
                selected["dataset"]
            )
            self._csa_selected_source_id = int(
                selected.get(
                    "client_id",
                    selected_index,
                )
            )
            return torch.as_tensor(
                selected[self.csa_response_key],
                dtype=torch.float32,
            )
        raise AssertionError("Unhandled CSA arm")

    def execute(self) -> None:
        server_message = self.message_pool.get("server", {})
        global_state = server_message.get("global_state", {})
        bundle = server_message.get("csa_source_bundle")
        if not global_state or bundle is None:
            raise RuntimeError(
                "Cold-start target server did not provide bundle"
            )

        self._load_shared_state(global_state)
        self._received_shared_state = clone_state(global_state)
        self._trained_shared_state = clone_state(global_state)
        train_loader = self._train_loader()
        support_loader = self._support_loader(train_loader)

        descriptor = compute_dataset_descriptor(
            train_loader,
            order_count=self.csa_descriptor_k,
            max_graphs=self.csa_descriptor_max_graphs,
            eps=self.sp_eps,
        )
        sources = self._bundle_sources(bundle)

        # Common target-private input/head adaptation.
        self.task.model.set_spectral_gate(0.0)
        zero_response_matrix(self.task.model)
        base_parameters = self._set_scope(
            train_base_private=True,
        )
        if not base_parameters:
            raise RuntimeError("No private base parameters to train")
        base_optimizer = torch.optim.Adam(
            base_parameters,
            lr=self.csa_base_lr,
            weight_decay=float(
                getattr(self.args, "weight_decay", 0.0)
            ),
        )
        base_train_loss, base_steps = self._train_loader_epochs(
            support_loader,
            epochs=self.csa_base_epochs,
            optimizer=base_optimizer,
            gamma=0.0,
        )
        base_metrics = self._task_metrics(gamma=0.0)

        selected_response = self._response_for_arm(
            descriptor,
            sources,
            support_loader,
        )
        if selected_response is None:
            zero_response_matrix(self.task.model)
        elif self.csa_arm != "random_adapter":
            load_response_matrix(
                self.task.model,
                selected_response,
            )

        init_gamma = (
            0.0
            if self.csa_arm == "global_head"
            else self.csa_fixed_gamma
        )
        initial_metrics = self._task_metrics(
            gamma=init_gamma
        )

        adapter_train_loss = 0.0
        adapter_steps = 0
        if (
            self.csa_arm != "global_head"
            and not self.csa_freeze_transfer
            and self.csa_adapter_epochs > 0
        ):
            adapter_parameters = self._set_scope(
                train_spectral=True,
            )
            if not adapter_parameters:
                raise RuntimeError(
                    "No target spectral parameters to train"
                )
            adapter_optimizer = torch.optim.Adam(
                adapter_parameters,
                lr=self.csa_adapter_lr,
                weight_decay=self.spectral_weight_decay,
            )
            (
                adapter_train_loss,
                adapter_steps,
            ) = self._train_loader_epochs(
                support_loader,
                epochs=self.csa_adapter_epochs,
                optimizer=adapter_optimizer,
                gamma=self.csa_fixed_gamma,
            )

        self._restore_all_trainable()
        selected_gamma = self._select_gamma()
        final_metrics = self._task_metrics(
            gamma=selected_gamma
        )
        response_norm = float(
            self.task.model.spectral_response_norm()
        )
        response_matrix = (
            self.task.model
            .spectral_response_matrix()
            .detach().cpu().clone()
        )

        self._csa_row = {
            "holdout": self.csa_holdout
            or self._target_dataset_name(),
            "target_dataset": self._target_dataset_name(),
            "seed": int(getattr(self.args, "seed", 0)),
            "arm": self.csa_arm,
            "shots": self.csa_shots_raw,
            "support_graph_count": int(
                self._csa_support_graph_count
            ),
            "support_label_hist": str(
                self._csa_support_label_hist
            ),
            "source_count": int(len(sources)),
            "response_key": self.csa_response_key,
            "nearest_source": self._csa_nearest_source,
            "nearest_source_id": int(
                self._csa_nearest_source_id
            ),
            "nearest_descriptor_distance": float(
                self._csa_nearest_distance
            ),
            "selected_source": self._csa_selected_source,
            "selected_source_id": int(
                self._csa_selected_source_id
            ),
            "selected_gamma": float(selected_gamma),
            "base_epochs": int(self.csa_base_epochs),
            "adapter_epochs": int(
                self.csa_adapter_epochs
            ),
            "base_steps": int(base_steps),
            "adapter_steps": int(adapter_steps),
            "base_train_loss": float(base_train_loss),
            "adapter_train_loss": float(
                adapter_train_loss
            ),
            "response_norm": response_norm,
            "descriptor_graph_count": int(
                descriptor.graph_count
            ),
            "descriptor_entropy": float(
                descriptor.entropy
            ),
            "descriptor_mean_nodes": float(
                descriptor.mean_nodes
            ),
            "descriptor_mean_degree": float(
                descriptor.mean_degree
            ),
        }
        for prefix, values in (
            ("base", base_metrics),
            ("initial", initial_metrics),
            ("final", final_metrics),
        ):
            for key, value in values.items():
                self._csa_row[
                    f"{prefix}_{key}"
                ] = float(value)

        self.task.model.set_spectral_gate(
            selected_gamma
        )
        self._csa_response_matrix = response_matrix

    def send_message(self) -> None:
        if not self._csa_row:
            raise RuntimeError(
                "Cold-start execute() must run first"
            )
        self.message_pool[
            f"client_{self.client_id}"
        ] = {
            "num_samples": int(self.task.num_samples),
            "global_state": clone_state(
                self._trained_shared_state
            ),
            "shared_state": clone_state(
                self._trained_shared_state
            ),
            "num_upload_params": 0,
            "num_shared_params": int(
                sum(
                    value.numel()
                    for value in self._trained_shared_state.values()
                )
            ),
            "adapter_params": int(
                self._spectral_parameter_count()
            ),
            "csa_target_row": dict(self._csa_row),
            "csa_final_response": (
                self._csa_response_matrix
                .detach().cpu().clone()
            ),
        }


__all__ = ["HyTGSPGINCSATargetClient"]
