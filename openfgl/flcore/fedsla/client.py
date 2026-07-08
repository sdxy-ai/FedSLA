from openfgl.flcore.base import BaseClient
import torch
import torch.nn.functional as F

class FedSLAClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)

        self.adapter_epochs = getattr(args, "adapter_epochs", 1)
        self.global_epochs = getattr(args, "global_epochs", 5)
        self.lr = getattr(args, "local_lr", 0.001)
        self.adapter_reg = getattr(args, "adapter_reg", 1e-4)
        self.upload_adapter = getattr(args, "upload_adapter", False)
        self.local_head = getattr(args, "local_head", False)

        self._separate_params()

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

    def _loss(self, logits, y):
        loss = F.cross_entropy(logits, y)

        if self.adapter_reg > 0 and hasattr(self.task.model, "adapter_regularization"):
            loss = loss + self.adapter_reg * self.task.model.adapter_regularization()

        return loss

    def _set_trainable(self, train_local: bool):
        for p in self.global_params:
            p.requires_grad = not train_local
        for p in self.local_params:
            p.requires_grad = train_local

    def execute(self):
        server_msg = self.message_pool.get("server", {})
        if server_msg.get("round", 0) > 0:
            self.task.model.load_global_state_dict(server_msg["global_state"])

        train_loader = self.task.processed_data["train_dataloader"]

        # 阶段 1：训练本地 Adapter / local head
        if self.adapter_epochs > 0 and len(self.local_params) > 0:
            self._set_trainable(train_local=True)
            opt_adapter = torch.optim.Adam(
                filter(lambda p: p.requires_grad, self.task.model.parameters()),
                lr=self.lr
            )

            self.task.model.train()
            for _ in range(self.adapter_epochs):
                for batch in train_loader:
                    batch = batch.to(self.device)
                    opt_adapter.zero_grad()
                    _, logits = self.task.model(batch)
                    loss = self._loss(logits, batch.y)
                    loss.backward()
                    opt_adapter.step()

        # 阶段 2：训练全局参数
        if self.global_epochs > 0:
            self._set_trainable(train_local=False)
            opt_global = torch.optim.Adam(
                filter(lambda p: p.requires_grad, self.task.model.parameters()),
                lr=self.lr
            )

            self.task.model.train()
            for _ in range(self.global_epochs):
                for batch in train_loader:
                    batch = batch.to(self.device)
                    opt_global.zero_grad()
                    _, logits = self.task.model(batch)
                    loss = self._loss(logits, batch.y)
                    loss.backward()
                    opt_global.step()

        for p in self.task.model.parameters():
            p.requires_grad = True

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
        }
