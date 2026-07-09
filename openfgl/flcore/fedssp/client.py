from openfgl.flcore.base import BaseClient
from openfgl.utils.result_utils import state_dict_numel

import torch
import torch.nn.functional as F


class FedSSPClient(BaseClient):
    """
    FedSSP client for OpenFGL.

    It implements:
    1. Generic spectral knowledge loading from server;
    2. Global graph modeling consensus loading from server;
    3. Local training with CE + PGPA;
    4. Momentum-based local graph mean update;
    5. Upload shared spectral parameters and local graph mean.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)

        self.local_epochs = getattr(args, "global_epochs", getattr(args, "num_epochs", 1))
        self.lr = getattr(args, "local_lr", 0.001)
        self.weight_decay = getattr(args, "weight_decay", 0.0)

        self.adapter_reg = getattr(args, "adapter_reg", 1.0)
        self.momentum = getattr(args, "fedssp_momentum", 0.5)

        self.local_graph_mean = None

    def _loss(self, logits, y):
        loss = F.cross_entropy(logits, y)

        if self.adapter_reg > 0 and hasattr(self.task.model, "adapter_regularization"):
            loss = loss + self.adapter_reg * self.task.model.adapter_regularization()

        return loss

    def execute(self):
        server_msg = self.message_pool.get("server", {})

        if server_msg.get("round", 0) > 0 and "global_state" in server_msg:
            if hasattr(self.task.model, "load_global_state_dict"):
                self.task.model.load_global_state_dict(server_msg["global_state"])
            else:
                self.task.model.load_state_dict(server_msg["global_state"], strict=False)

        if "global_consensus" in server_msg:
            enabled = bool(server_msg.get("has_global_consensus", False))

            if hasattr(self.task.model, "set_global_consensus"):
                self.task.model.set_global_consensus(
                    server_msg["global_consensus"],
                    enabled=enabled,
                )

        train_loader = self.task.processed_data["train_dataloader"]

        self.task.model.train()

        optimizer = torch.optim.AdamW(
            self.task.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.99, 0.999),
            eps=1e-8,
        )

        running_mean = None

        for _ in range(self.local_epochs):
            for batch in train_loader:
                batch = batch.to(self.device)

                optimizer.zero_grad()

                _, logits = self.task.model(batch)

                loss = self._loss(logits, batch.y)

                loss.backward()
                optimizer.step()

                if hasattr(self.task.model, "get_local_graph_mean"):
                    batch_mean = self.task.model.get_local_graph_mean()

                    if batch_mean is not None:
                        batch_mean = batch_mean.detach()

                        if running_mean is None:
                            running_mean = batch_mean
                        else:
                            running_mean = (
                                (1.0 - self.momentum) * running_mean
                                + self.momentum * batch_mean
                            )

        if running_mean is None:
            hidden_dim = getattr(self.args, "hid_dim", 64)
            running_mean = torch.zeros(hidden_dim, device=self.device)

        self.local_graph_mean = running_mean.detach()

    def send_message(self):
        if hasattr(self.task.model, "global_state_dict"):
            global_state = self.task.model.global_state_dict()
        else:
            global_state = self.task.model.state_dict()

        if self.local_graph_mean is None:
            hidden_dim = getattr(self.args, "hid_dim", 64)
            self.local_graph_mean = torch.zeros(hidden_dim, device=self.device)

        num_upload_params = state_dict_numel(global_state) + int(self.local_graph_mean.numel())

        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "global_state": global_state,
            "local_graph_mean": self.local_graph_mean.detach().cpu(),
            "num_upload_params": num_upload_params,
        }