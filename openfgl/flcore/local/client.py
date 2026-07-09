from openfgl.flcore.base import BaseClient

import torch
import torch.nn.functional as F


class LocalClient(BaseClient):
    """
    Local training baseline.

    Each client trains only on its local graph dataset.
    No model parameters are uploaded or downloaded.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)

        self.local_epochs = getattr(args, "num_epochs", getattr(args, "global_epochs", 1))
        self.lr = getattr(args, "local_lr", 0.001)
        self.weight_decay = getattr(args, "weight_decay", 0.0)

    def execute(self):
        train_loader = self.task.processed_data["train_dataloader"]

        self.task.model.train()

        optimizer = torch.optim.Adam(
            self.task.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        for _ in range(self.local_epochs):
            for batch in train_loader:
                batch = batch.to(self.device)

                optimizer.zero_grad()

                _, logits = self.task.model(batch)

                loss = F.cross_entropy(logits, batch.y)

                loss.backward()
                optimizer.step()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "num_upload_params": 0,
        }