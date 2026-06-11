from openfgl.flcore.base import BaseClient
import torch
import torch.nn.functional as F
from copy import deepcopy


class FedSLAClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)
        
        # 从 args 读取 FedSLA 超参
        self.adapter_epochs = getattr(args, 'adapter_epochs', 1)
        self.global_epochs = getattr(args, 'global_epochs', 5)
        self.lr = getattr(args, 'local_lr', 0.001)
        
        self._separate_params()
        
    def _separate_params(self):
        """分离全局参数和本地 Adapter 参数"""
        self.global_params = []
        self.local_params = []
        
        for name, param in self.task.model.named_parameters():
            if name.endswith('.A') or name.endswith('.B'):
                self.local_params.append(param)
            else:
                self.global_params.append(param)
    
    def execute(self):
        """
        两阶段本地训练：
        阶段1：固定全局参数，训练 Adapter
        阶段2：固定 Adapter，训练全局参数
        """

        # ---- 安全地接收服务器全局参数 ----
        server_msg = self.message_pool.get("server", {})
        if server_msg.get("round", 0) > 0:
            self.task.model.load_global_state_dict(server_msg["global_state"])
        
        # 获取本地训练数据
        train_loader = self.task.processed_data["train_dataloader"]
        
        # ========== 阶段 1：训练本地 Adapter ==========
        for p in self.global_params:
            p.requires_grad = False
        for p in self.local_params:
            p.requires_grad = True
            
        opt_adapter = torch.optim.Adam(self.local_params, lr=self.lr)
        
        self.task.model.train()
        for _ in range(self.adapter_epochs):
            for batch in train_loader:
                batch = batch.to(self.device)
                opt_adapter.zero_grad()
                _, logits = self.task.model(batch)
                loss = F.cross_entropy(logits, batch.y)
                loss.backward()
                opt_adapter.step()
        
        # ========== 阶段 2：训练全局参数 ==========
        for p in self.global_params:
            p.requires_grad = True
        for p in self.local_params:
            p.requires_grad = False
            
        opt_global = torch.optim.Adam(self.global_params, lr=self.lr)
        
        self.task.model.train()
        for _ in range(self.global_epochs):
            for batch in train_loader:
                batch = batch.to(self.device)
                opt_global.zero_grad()
                _, logits = self.task.model(batch)
                loss = F.cross_entropy(logits, batch.y)
                loss.backward()
                opt_global.step()
        
        
    # def send_message(self):
    #     self.message_pool[f"client_{self.client_id}"] = {
    #         "num_samples": self.task.num_samples,  # 直接用只读属性
    #         "global_state": self.task.model.global_state_dict()
    #     }
    def send_message(self):
        global_state = self.task.model.global_state_dict()
        
        # === 验证点：打印上传参数名，断言不能有 A/B ===
        upload_keys = list(global_state.keys())
        has_adapter = any(k.endswith(('.A', '.B')) for k in upload_keys)
        # print(f"[Client {self.client_id}] Uploading {len(upload_keys)} params, contains Adapter: {has_adapter}")
        if has_adapter:
            raise RuntimeError(f"Adapter leaked! Keys: {upload_keys}")
        
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "global_state": global_state
    }