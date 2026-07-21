from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import torch
from torch.utils.data import Dataset


class GraphListDataset(Dataset):
    """Minimal graph dataset wrapper compatible with OpenFGL GraphClsTask."""

    def __init__(
        self,
        graphs: Iterable,
        source_dataset=None,
        indices: Optional[Sequence[int]] = None,
    ) -> None:
        self.graphs: List = list(graphs)

        labels = []
        for graph in self.graphs:
            label = torch.as_tensor(graph.y).detach().cpu().reshape(-1)
            if label.numel() != 1:
                raise ValueError(
                    "GraphListDataset expects one scalar graph label per graph"
                )
            labels.append(label.long())

        self.y = (
            torch.cat(labels, dim=0)
            if labels
            else torch.empty(0, dtype=torch.long)
        )

        source_classes = getattr(
            source_dataset,
            "num_global_classes",
            getattr(source_dataset, "num_classes", None),
        )
        if source_classes is None:
            source_classes = (
                int(self.y.max().item()) + 1
                if self.y.numel() > 0
                else 0
            )

        self.num_global_classes = int(source_classes)
        self.num_classes = int(source_classes)

        if indices is None:
            indices = list(range(len(self.graphs)))
        self.global_map = {
            int(local_id): int(global_id)
            for local_id, global_id in enumerate(indices)
        }

        self.name = getattr(source_dataset, "name", None)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index):
        if isinstance(index, slice):
            selected = list(range(len(self.graphs)))[index]
            return GraphListDataset(
                [self.graphs[i] for i in selected],
                source_dataset=self,
                indices=selected,
            )

        if torch.is_tensor(index):
            index = index.detach().cpu()
            if index.ndim == 0:
                return self.graphs[int(index.item())]
            if index.dtype == torch.bool:
                selected = torch.nonzero(
                    index, as_tuple=False
                ).reshape(-1).tolist()
            else:
                selected = index.reshape(-1).tolist()
            return GraphListDataset(
                [self.graphs[int(i)] for i in selected],
                source_dataset=self,
                indices=[int(i) for i in selected],
            )

        if isinstance(index, (list, tuple)):
            selected = [int(i) for i in index]
            return GraphListDataset(
                [self.graphs[i] for i in selected],
                source_dataset=self,
                indices=selected,
            )

        return self.graphs[int(index)]

    def copy(
        self,
        indices: Optional[Sequence[int]] = None,
    ) -> "GraphListDataset":
        if indices is None:
            indices = list(range(len(self.graphs)))
        selected = [int(i) for i in indices]
        return GraphListDataset(
            [self.graphs[i].clone() for i in selected],
            source_dataset=self,
            indices=selected,
        )

    def to(self, device) -> "GraphListDataset":
        return GraphListDataset(
            [graph.to(device) for graph in self.graphs],
            source_dataset=self,
        )
