import json
import os
import pickle
from os import path as osp
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from openfgl.data.processing import processing
from openfgl.task.base import BaseTask
from openfgl.utils.basic_utils import (
    extract_floats,
    idx_to_mask_tensor,
    mask_tensor_to_idx,
)
from openfgl.utils.metrics import compute_supervised_metrics
from openfgl.utils.task_utils import load_graph_cls_default_model


# A split file is shared by all clients in one Python process. Parsing it once
# is sufficient. This is not the main speed fix, but avoids redundant JSON I/O.
_FIXED_SPLIT_CACHE: Dict[str, dict] = {}


class GraphClsTask(BaseTask):
    """
    Graph-classification task with fixed-split support and fast reusable batches.

    Performance design
    ------------------
    1. The underlying PyG dataset stays on CPU.
    2. Train/validation/test graph lists are constructed exactly once.
    3. When cache_graph_batches=True, DataLoader collation is executed once and
       the resulting Batch objects are moved to the target device once.
    4. Every local epoch and every communication-round evaluation reuses those
       immutable Batch objects.

    This preserves graph membership, batch size, graph order and evaluation
    semantics. It only removes repeated PyG collation/device-transfer overhead.
    """

    def __init__(self, args, client_id, data, data_dir, device):
        self._cached_loader_ids = set()
        super().__init__(args, client_id, data, data_dir, device)

    # ------------------------------------------------------------------
    # Training and evaluation
    # ------------------------------------------------------------------
    def _prepare_batch(self, batch):
        """
        Return a batch on the task device.

        Cached batches are already on the device, so this is effectively free.
        It also supports uncached loaders and non-CUDA execution.
        """
        if hasattr(batch, "x") and batch.x is not None:
            if batch.x.device == self.device:
                return batch
        return batch.to(self.device, non_blocking=True)

    def train(self, splitted_data=None):
        if splitted_data is None:
            splitted_data = self.processed_data
        else:
            self._validate_split_dict(splitted_data)

        self.model.train()

        for _ in range(self.args.num_epochs):
            for batch in splitted_data["train_dataloader"]:
                batch = self._prepare_batch(batch)

                self.optim.zero_grad(set_to_none=True)
                embedding, logits = self.model.forward(batch)
                full_mask = torch.ones_like(batch.y, dtype=torch.bool)
                loss_train = self.loss_fn(
                    embedding,
                    logits,
                    batch.y,
                    full_mask,
                )
                loss_train.backward()

                if self.step_preprocess is not None:
                    self.step_preprocess()

                self.optim.step()

    def evaluate(self, splitted_data=None, mute=False):
        if splitted_data is None:
            splitted_data = self.splitted_data
        else:
            self._validate_split_dict(splitted_data)

        self.model.eval()

        num_samples = len(splitted_data["data"])
        num_global_classes = splitted_data["data"].num_global_classes

        embedding_all = torch.zeros(
            (num_samples, self.args.hid_dim),
            device=self.device,
        )
        logits_all = torch.zeros(
            (num_samples, num_global_classes),
            device=self.device,
        )
        label_all = torch.zeros(
            num_samples,
            device=self.device,
            dtype=torch.long,
        )

        train_mask_cpu = splitted_data["train_mask"].detach().cpu().bool()
        val_mask_cpu = splitted_data["val_mask"].detach().cpu().bool()
        test_mask_cpu = splitted_data["test_mask"].detach().cpu().bool()

        train_idx = torch.nonzero(
            train_mask_cpu, as_tuple=False
        ).view(-1).to(self.device)
        val_idx = torch.nonzero(
            val_mask_cpu, as_tuple=False
        ).view(-1).to(self.device)
        test_idx = torch.nonzero(
            test_mask_cpu, as_tuple=False
        ).view(-1).to(self.device)

        train_mask = train_mask_cpu.to(self.device, non_blocking=True)
        val_mask = val_mask_cpu.to(self.device, non_blocking=True)
        test_mask = test_mask_cpu.to(self.device, non_blocking=True)

        train_cnt = 0
        val_cnt = 0
        test_cnt = 0

        # inference_mode is slightly lighter than no_grad and is valid because
        # evaluation never mutates tensors participating in autograd.
        with torch.inference_mode():
            for batch in splitted_data["train_dataloader"]:
                batch = self._prepare_batch(batch)
                embedding, logits = self.model.forward(batch)
                n = int(batch.num_graphs)
                dst = train_idx[train_cnt : train_cnt + n]
                embedding_all[dst] = embedding
                logits_all[dst] = logits
                label_all[dst] = batch.y
                train_cnt += n

            for batch in splitted_data["val_dataloader"]:
                batch = self._prepare_batch(batch)
                embedding, logits = self.model.forward(batch)
                n = int(batch.num_graphs)
                dst = val_idx[val_cnt : val_cnt + n]
                embedding_all[dst] = embedding
                logits_all[dst] = logits
                label_all[dst] = batch.y
                val_cnt += n

            for batch in splitted_data["test_dataloader"]:
                batch = self._prepare_batch(batch)
                embedding, logits = self.model.forward(batch)
                n = int(batch.num_graphs)
                dst = test_idx[test_cnt : test_cnt + n]
                embedding_all[dst] = embedding
                logits_all[dst] = logits
                label_all[dst] = batch.y
                test_cnt += n

            loss_train = self.loss_fn(
                embedding_all, logits_all, label_all, train_mask
            )
            loss_val = self.loss_fn(
                embedding_all, logits_all, label_all, val_mask
            )
            loss_test = self.loss_fn(
                embedding_all, logits_all, label_all, test_mask
            )

        eval_output = {
            "embedding": embedding_all,
            "logits": logits_all,
            "loss_train": loss_train,
            "loss_val": loss_val,
            "loss_test": loss_test,
        }

        metric_train = compute_supervised_metrics(
            metrics=self.args.metrics,
            logits=logits_all[train_mask],
            labels=label_all[train_mask],
            suffix="train",
        )
        metric_val = compute_supervised_metrics(
            metrics=self.args.metrics,
            logits=logits_all[val_mask],
            labels=label_all[val_mask],
            suffix="val",
        )
        metric_test = compute_supervised_metrics(
            metrics=self.args.metrics,
            logits=logits_all[test_mask],
            labels=label_all[test_mask],
            suffix="test",
        )
        eval_output = {
            **eval_output,
            **metric_train,
            **metric_val,
            **metric_test,
        }

        info = ""
        for key, val in eval_output.items():
            try:
                info += f"\t{key}: {val:.4f}"
            except (TypeError, ValueError):
                continue

        prefix = (
            f"[client {self.client_id}]"
            if self.client_id is not None
            else "[server]"
        )
        if not mute:
            print(prefix + info)

        return eval_output

    @staticmethod
    def _validate_split_dict(splitted_data):
        required = (
            "data",
            "train_dataloader",
            "val_dataloader",
            "test_dataloader",
            "train_mask",
            "val_mask",
            "test_mask",
        )
        missing = [name for name in required if name not in splitted_data]
        if missing:
            raise KeyError(
                f"splitted_data is missing required keys: {missing}"
            )

    def loss_fn(self, embedding, logits, label, mask):
        del embedding
        return self.default_loss_fn(logits[mask], label[mask])

    # ------------------------------------------------------------------
    # Model/task properties
    # ------------------------------------------------------------------
    @property
    def default_model(self):
        return load_graph_cls_default_model(
            self.args,
            input_dim=self.num_feats,
            output_dim=self.num_global_classes,
            client_id=self.client_id,
        )

    @property
    def default_optim(self):
        if self.args.optim == "adam":
            from torch.optim import Adam

            return Adam
        raise ValueError(
            f"Unsupported optimizer for GraphClsTask: {self.args.optim}"
        )

    @property
    def num_samples(self):
        return len(self.data)

    @property
    def num_feats(self):
        return self.data[0].x.shape[1]

    @property
    def num_global_classes(self):
        return self.data.num_global_classes

    @property
    def default_loss_fn(self):
        return nn.CrossEntropyLoss()

    @property
    def default_train_val_test_split(self):
        return 0.8, 0.1, 0.1

    @property
    def train_val_test_path(self):
        if self.args.train_val_test == "default_split":
            return osp.join(
                self.data_dir,
                "graph_cls",
                "default_split",
            )

        split_dir = f"split_{self.args.train_val_test}"
        return osp.join(self.data_dir, "graph_cls", split_dir)

    # ------------------------------------------------------------------
    # Fixed canonical split
    # ------------------------------------------------------------------
    def _get_fixed_split_dataset_name(self):
        if self.client_id is None:
            return None

        datasets = self.args.dataset
        if isinstance(datasets, (list, tuple)):
            if (
                self.args.simulation_mode == "graph_fl_cross_domain"
                and len(datasets) == self.args.num_clients
            ):
                return datasets[self.client_id]

            if len(datasets) == 1:
                return datasets[0]

            if self.client_id < len(datasets):
                return datasets[self.client_id]

        return None

    def _load_fixed_graph_split_indices(self):
        split_file = getattr(self.args, "split_file", None)
        if split_file is None or str(split_file).strip().lower() in {
            "",
            "none",
        }:
            return None

        if self.client_id is None:
            return None

        split_file = osp.abspath(osp.expanduser(str(split_file)))
        dataset_name = self._get_fixed_split_dataset_name()

        if split_file not in _FIXED_SPLIT_CACHE:
            with open(split_file, "r", encoding="utf-8") as file:
                _FIXED_SPLIT_CACHE[split_file] = json.load(file)

        split_obj = _FIXED_SPLIT_CACHE[split_file]

        matched = None
        for client_split in split_obj.get("clients", []):
            cid_ok = (
                int(client_split.get("client_id", -1))
                == int(self.client_id)
            )
            ds_ok = True
            if dataset_name is not None and "dataset" in client_split:
                ds_ok = (
                    str(client_split["dataset"])
                    == str(dataset_name)
                )

            if cid_ok and ds_ok:
                matched = client_split
                break

        if matched is None:
            raise ValueError(
                "Cannot find fixed split for "
                f"client_id={self.client_id}, "
                f"dataset={dataset_name}, "
                f"split_file={split_file}"
            )

        expected_n = int(
            matched.get("num_graphs", self.num_samples)
        )
        if expected_n != self.num_samples:
            raise ValueError(
                "Fixed split num_graphs mismatch for "
                f"client_id={self.client_id}, "
                f"dataset={dataset_name}: "
                f"split_file num_graphs={expected_n}, "
                f"loaded num_samples={self.num_samples}"
            )

        train_idx = [int(x) for x in matched["train_idx"]]
        val_idx = [int(x) for x in matched["val_idx"]]
        test_idx = [int(x) for x in matched["test_idx"]]

        all_idx = train_idx + val_idx + test_idx
        if not all_idx:
            raise ValueError(
                f"Empty fixed split in {split_file} "
                f"for client_id={self.client_id}"
            )

        if len(all_idx) != len(set(all_idx)):
            raise ValueError(
                "Duplicate indices found in "
                f"split_file={split_file}, "
                f"client_id={self.client_id}, "
                f"dataset={dataset_name}"
            )

        if min(all_idx) < 0 or max(all_idx) >= self.num_samples:
            raise ValueError(
                "Split index out of range in "
                f"split_file={split_file}, "
                f"client_id={self.client_id}, "
                f"dataset={dataset_name}, "
                f"num_samples={self.num_samples}"
            )

        if len(all_idx) != self.num_samples:
            raise ValueError(
                "Fixed split does not cover every graph exactly once: "
                f"covered={len(all_idx)}, "
                f"num_samples={self.num_samples}, "
                f"client_id={self.client_id}, "
                f"dataset={dataset_name}"
            )

        return train_idx, val_idx, test_idx

    def _fixed_indices_to_masks(
        self,
        train_idx,
        val_idx,
        test_idx,
    ):
        train_mask = idx_to_mask_tensor(
            train_idx, self.num_samples
        ).bool()
        val_mask = idx_to_mask_tensor(
            val_idx, self.num_samples
        ).bool()
        test_mask = idx_to_mask_tensor(
            test_idx, self.num_samples
        ).bool()
        return train_mask, val_mask, test_mask

    # ------------------------------------------------------------------
    # DataLoader and batch caching
    # ------------------------------------------------------------------
    def _loader_seed(self, split_offset: int) -> int:
        """
        Build a deterministic private seed for one DataLoader.

        PyTorch DataLoader creates a base seed whenever an iterator is created,
        even when shuffle=False and num_workers=0. If no private generator is
        supplied, that seed is drawn from PyTorch's global CPU RNG.

        Cache-on materializes each loader before model construction, whereas
        cache-off does not. Using a private generator prevents those iterator
        creations from changing model initialization or any other global RNG
        sequence.
        """
        base_seed = int(getattr(self.args, "seed", 0))
        client_component = (
            0 if self.client_id is None else int(self.client_id) + 1
        )
        modulus = (1 << 63) - 1
        return int(
            (
                base_seed * 1_000_003
                + client_component * 10_007
                + int(split_offset) * 101
            )
            % modulus
        )

    def _make_loader(
        self,
        indices: Sequence[int],
        split_offset: int,
    ):
        graph_list = [self.data[int(index)] for index in indices]

        # A dedicated generator is essential for cache equivalence. DataLoader
        # iterator creation must not consume the global RNG used by model
        # initialization and training.
        loader_generator = torch.Generator()
        loader_generator.manual_seed(
            self._loader_seed(split_offset)
        )

        # num_workers=0 avoids worker startup/serialization overhead for the
        # small graph datasets used here. Collation is cached below.
        return DataLoader(
            graph_list,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            generator=loader_generator,
        )

    def _cache_loader_on_device(self, loader: Iterable):
        """
        Materialize all PyG batches once and keep them on the target device.

        The cache must contain ordinary tensors so that GNN layers can save
        inputs for backward. Global RNG states are restored after caching as a
        second safeguard: enabling the performance cache must not alter model
        initialization, dropout, client sampling, or any stochastic processing.
        """
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_states = None
        if (
            self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            cuda_rng_states = torch.cuda.get_rng_state_all()

        cached = []
        try:
            with torch.inference_mode(False):
                for batch in loader:
                    cached.append(
                        batch.to(
                            self.device,
                            non_blocking=True,
                        )
                    )
        finally:
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)

        return tuple(cached)

    def _cache_split_loaders_inplace(self, split_dict):
        if not bool(
            getattr(self.args, "cache_graph_batches", True)
        ):
            return split_dict

        for key in (
            "train_dataloader",
            "val_dataloader",
            "test_dataloader",
        ):
            loader = split_dict[key]
            if isinstance(loader, tuple):
                continue
            split_dict[key] = self._cache_loader_on_device(loader)

        return split_dict


    def rebuild_loaders_from_current_data(
        self,
        rerun_processing: bool = False,
        ):
        """
        Rebuild train/validation/test loaders after self.data has been
        modified in place, for example after adding FedStar structural
        encodings.

        The existing canonical masks are preserved.
        """

        train_idx = mask_tensor_to_idx(self.train_mask)
        val_idx = mask_tensor_to_idx(self.val_mask)
        test_idx = mask_tensor_to_idx(self.test_mask)

        train_loader = self._make_loader(
            train_idx,
            split_offset=1,
        )
        val_loader = self._make_loader(
            val_idx,
            split_offset=2,
        )
        test_loader = self._make_loader(
            test_idx,
            split_offset=3,
        )

        rebuilt_split = {
            "data": self.data,
            "train_dataloader": train_loader,
            "val_dataloader": val_loader,
            "test_dataloader": test_loader,
            "train_mask": self.train_mask,
            "val_mask": self.val_mask,
            "test_mask": self.test_mask,
        }

        self.splitted_data = rebuilt_split

        if rerun_processing:
            self.processed_data = processing(
                args=self.args,
                splitted_data=self.splitted_data,
                processed_dir=self.data_dir,
                client_id=self.client_id,
            )
        else:
            # For FedStar, topology simulation and canonical splitting
            # have already been completed. Only the batches need to be
            # reconstructed so that stc_enc is collated into each Batch.
            self.processed_data = self.splitted_data

        self._cache_split_loaders_inplace(self.splitted_data)

        if self.processed_data is not self.splitted_data:
            self._cache_split_loaders_inplace(
                self.processed_data
            )

        self.train_dataloader = self.splitted_data[
            "train_dataloader"
        ]
        self.val_dataloader = self.splitted_data[
            "val_dataloader"
        ]
        self.test_dataloader = self.splitted_data[
            "test_dataloader"
        ]

    # ------------------------------------------------------------------
    # Split loading
    # ------------------------------------------------------------------
    def load_train_val_test_split(self):
        """
        Load train/validation/test split.

        Priority:
        1. fixed JSON split from args.split_file;
        2. existing OpenFGL split cache;
        3. newly generated OpenFGL stratified split.
        """
        if self.client_id is None and len(self.args.dataset) == 1:
            glb_train = []
            glb_val = []
            glb_test = []

            for client_id in range(self.args.num_clients):
                glb_train_path = osp.join(
                    self.train_val_test_path,
                    f"glb_train_{client_id}.pkl",
                )
                glb_val_path = osp.join(
                    self.train_val_test_path,
                    f"glb_val_{client_id}.pkl",
                )
                glb_test_path = osp.join(
                    self.train_val_test_path,
                    f"glb_test_{client_id}.pkl",
                )

                with open(glb_train_path, "rb") as file:
                    glb_train.extend(pickle.load(file))
                with open(glb_val_path, "rb") as file:
                    glb_val.extend(pickle.load(file))
                with open(glb_test_path, "rb") as file:
                    glb_test.extend(pickle.load(file))

            train_idx = [int(x) for x in glb_train]
            val_idx = [int(x) for x in glb_val]
            test_idx = [int(x) for x in glb_test]

            train_mask = idx_to_mask_tensor(
                train_idx, self.num_samples
            ).bool()
            val_mask = idx_to_mask_tensor(
                val_idx, self.num_samples
            ).bool()
            test_mask = idx_to_mask_tensor(
                test_idx, self.num_samples
            ).bool()

        else:
            train_path = osp.join(
                self.train_val_test_path,
                f"train_{self.client_id}.pt",
            )
            val_path = osp.join(
                self.train_val_test_path,
                f"val_{self.client_id}.pt",
            )
            test_path = osp.join(
                self.train_val_test_path,
                f"test_{self.client_id}.pt",
            )

            glb_train_path = osp.join(
                self.train_val_test_path,
                f"glb_train_{self.client_id}.pkl",
            )
            glb_val_path = osp.join(
                self.train_val_test_path,
                f"glb_val_{self.client_id}.pkl",
            )
            glb_test_path = osp.join(
                self.train_val_test_path,
                f"glb_test_{self.client_id}.pkl",
            )

            fixed_split_indices = (
                self._load_fixed_graph_split_indices()
            )

            if fixed_split_indices is not None:
                train_idx, val_idx, test_idx = (
                    fixed_split_indices
                )
                train_mask, val_mask, test_mask = (
                    self._fixed_indices_to_masks(
                        train_idx,
                        val_idx,
                        test_idx,
                    )
                )

                print(
                    f"[fixed split] client={self.client_id}, "
                    f"dataset={self._get_fixed_split_dataset_name()}, "
                    f"train/val/test={len(train_idx)}/"
                    f"{len(val_idx)}/{len(test_idx)}, "
                    f"split_file={self.args.split_file}"
                )

            elif (
                osp.exists(train_path)
                and osp.exists(val_path)
                and osp.exists(test_path)
                and osp.exists(glb_train_path)
                and osp.exists(glb_val_path)
                and osp.exists(glb_test_path)
            ):
                train_mask = torch.load(
                    train_path,
                    map_location="cpu",
                    weights_only=False,
                ).bool()
                val_mask = torch.load(
                    val_path,
                    map_location="cpu",
                    weights_only=False,
                ).bool()
                test_mask = torch.load(
                    test_path,
                    map_location="cpu",
                    weights_only=False,
                ).bool()

                train_idx = mask_tensor_to_idx(train_mask)
                val_idx = mask_tensor_to_idx(val_mask)
                test_idx = mask_tensor_to_idx(test_mask)

            else:
                train_mask, val_mask, test_mask = (
                    self.local_graph_train_val_test_split(
                        self.data,
                        self.args.train_val_test,
                    )
                )

                train_idx = mask_tensor_to_idx(train_mask)
                val_idx = mask_tensor_to_idx(val_mask)
                test_idx = mask_tensor_to_idx(test_mask)

                os.makedirs(
                    self.train_val_test_path,
                    exist_ok=True,
                )

                torch.save(train_mask.cpu(), train_path)
                torch.save(val_mask.cpu(), val_path)
                torch.save(test_mask.cpu(), test_path)

                if len(self.args.dataset) == 1:
                    glb_train_id = [
                        self.data.global_map[int(index)]
                        for index in train_idx
                    ]
                    glb_val_id = [
                        self.data.global_map[int(index)]
                        for index in val_idx
                    ]
                    glb_test_id = [
                        self.data.global_map[int(index)]
                        for index in test_idx
                    ]

                    with open(glb_train_path, "wb") as file:
                        pickle.dump(glb_train_id, file)
                    with open(glb_val_path, "wb") as file:
                        pickle.dump(glb_val_id, file)
                    with open(glb_test_path, "wb") as file:
                        pickle.dump(glb_test_id, file)

        # Masks remain on CPU. They are tiny and are transferred only when
        # needed for metric indexing. Keeping them on CPU also keeps all
        # processing.py graph-index operations device-safe.
        self.train_mask = train_mask.detach().cpu().bool()
        self.val_mask = val_mask.detach().cpu().bool()
        self.test_mask = test_mask.detach().cpu().bool()

        # If the server branch produced only masks, derive indices here.
        train_idx = mask_tensor_to_idx(self.train_mask)
        val_idx = mask_tensor_to_idx(self.val_mask)
        test_idx = mask_tensor_to_idx(self.test_mask)

        self.train_dataloader = self._make_loader(
            train_idx,
            split_offset=1,
        )
        self.val_dataloader = self._make_loader(
            val_idx,
            split_offset=2,
        )
        self.test_dataloader = self._make_loader(
            test_idx,
            split_offset=3,
        )

        self.splitted_data = {
            "data": self.data,
            "train_dataloader": self.train_dataloader,
            "val_dataloader": self.val_dataloader,
            "test_dataloader": self.test_dataloader,
            "train_mask": self.train_mask,
            "val_mask": self.val_mask,
            "test_mask": self.test_mask,
        }

        self.processed_data = processing(
            args=self.args,
            splitted_data=self.splitted_data,
            processed_dir=self.data_dir,
            client_id=self.client_id,
        )

        # Cache after processing so random feature/topology transformations,
        # when enabled, are reflected in the reusable batches.
        self._cache_split_loaders_inplace(self.splitted_data)
        if self.processed_data is not self.splitted_data:
            self._cache_split_loaders_inplace(
                self.processed_data
            )

        self.train_dataloader = self.splitted_data[
            "train_dataloader"
        ]
        self.val_dataloader = self.splitted_data[
            "val_dataloader"
        ]
        self.test_dataloader = self.splitted_data[
            "test_dataloader"
        ]

    def local_graph_train_val_test_split(
        self,
        local_graphs,
        split,
        shuffle=True,
    ):
        num_graphs = self.num_samples

        if split == "default_split":
            train_ratio, val_ratio, test_ratio = (
                self.default_train_val_test_split
            )
        else:
            train_ratio, val_ratio, test_ratio = (
                extract_floats(split)
            )

        train_mask = idx_to_mask_tensor([], num_graphs)
        val_mask = idx_to_mask_tensor([], num_graphs)
        test_mask = idx_to_mask_tensor([], num_graphs)

        for class_i in range(local_graphs.num_global_classes):
            class_i_graph_mask = local_graphs.y == class_i
            num_class_i_graphs = int(
                class_i_graph_mask.sum().item()
            )
            class_i_graph_list = mask_tensor_to_idx(
                class_i_graph_mask
            )

            if shuffle:
                np.random.shuffle(class_i_graph_list)

            train_end = int(
                train_ratio * num_class_i_graphs
            )
            val_end = int(
                (train_ratio + val_ratio)
                * num_class_i_graphs
            )
            test_end = min(
                num_class_i_graphs,
                int(
                    (
                        train_ratio
                        + val_ratio
                        + test_ratio
                    )
                    * num_class_i_graphs
                ),
            )

            train_mask += idx_to_mask_tensor(
                class_i_graph_list[:train_end],
                num_graphs,
            )
            val_mask += idx_to_mask_tensor(
                class_i_graph_list[train_end:val_end],
                num_graphs,
            )
            test_mask += idx_to_mask_tensor(
                class_i_graph_list[val_end:test_end],
                num_graphs,
            )

        return (
            train_mask.bool(),
            val_mask.bool(),
            test_mask.bool(),
        )